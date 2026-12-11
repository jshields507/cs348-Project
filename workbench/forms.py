from django import forms

from .models import Dataset, Metric, ModelType, TrainingRun

HP = "hp_"  # prefix for form fields generated from HyperparameterDef rows


class DatasetUploadForm(forms.ModelForm):
    class Meta:
        model = Dataset
        fields = ["name", "description", "file", "task_type"]
        widgets = {"description": forms.Textarea(attrs={"rows": 3})}

    def clean_file(self):
        f = self.cleaned_data["file"]
        if not f.name.lower().endswith(".csv"):
            raise forms.ValidationError("Please upload a .csv file.")
        return f


class DatasetEditForm(forms.ModelForm):
    # choices are filled in __init__ from this dataset's DatasetColumn rows
    target_column = forms.ChoiceField()

    class Meta:
        model = Dataset
        # name is the primary key, so it is not editable
        fields = ["description", "task_type", "target_column"]
        widgets = {"description": forms.Textarea(attrs={"rows": 3})}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["target_column"].choices = [
            (c.name, f"{c.name} ({c.dtype})") for c in self.instance.columns.all()
        ]


class HyperparameterFormMixin:
    """Adds one form field per HyperparameterDef row of a model type."""

    def add_hyperparameter_fields(self, model_type, current=None):
        self._hp_defs = []
        if model_type is None:
            return
        current = current or {}
        for d in model_type.hyperparameters.all():
            self.fields[HP + d.name] = self._field_for(d, current.get(d.name))
            self._hp_defs.append(d)

    @staticmethod
    def _field_for(d, current):
        initial = current if current is not None else d.default_value
        kw = {"required": False, "label": d.name, "help_text": d.help_text}
        lo = int(d.min_value) if d.min_value is not None and d.data_type == "int" else d.min_value
        hi = int(d.max_value) if d.max_value is not None and d.data_type == "int" else d.max_value
        if d.choices:
            field = forms.ChoiceField(
                choices=[("", "(default)")] + [(c, c) for c in d.choice_list()], **kw
            )
        elif d.data_type == "int":
            field = forms.IntegerField(min_value=lo, max_value=hi, **kw)
        elif d.data_type == "float":
            field = forms.FloatField(min_value=lo, max_value=hi, **kw)
        elif d.data_type == "bool":
            field = forms.BooleanField(**kw)
            initial = str(initial).lower() in ("true", "1")
        else:
            field = forms.CharField(**kw)
        field.initial = initial
        return field

    def cleaned_hyperparameters(self):
        """The settings the user filled in, e.g. {'max_depth': 5}."""
        out = {}
        for d in self._hp_defs:
            value = self.cleaned_data.get(HP + d.name)
            if value is None or value == "":
                continue
            out[d.name] = value
        return out

    @property
    def main_fields(self):
        return [f for f in self if not f.name.startswith(HP)]

    @property
    def hp_fields(self):
        return [f for f in self if f.name.startswith(HP)]


class TrainForm(HyperparameterFormMixin, forms.Form):
    name = forms.CharField(max_length=100, label="Run name")
    # dropdowns are read from the database each time the form is shown
    dataset = forms.ModelChoiceField(queryset=Dataset.objects.all())
    model_type = forms.ModelChoiceField(queryset=ModelType.objects.all())
    test_split = forms.FloatField(min_value=0.05, max_value=0.5, initial=0.2,
                                  help_text="Fraction of rows held out for testing")
    random_seed = forms.IntegerField(initial=42)
    notes = forms.CharField(required=False, widget=forms.Textarea(attrs={"rows": 2}))

    def __init__(self, *args, model_type=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_hyperparameter_fields(model_type)

    def clean(self):
        cd = super().clean()
        name, ds, mt = cd.get("name"), cd.get("dataset"), cd.get("model_type")
        if name and ds and mt and TrainingRun.objects.filter(
            name=name, dataset=ds, model_type=mt
        ).exists():
            raise forms.ValidationError(
                "A run with this name already exists for this dataset and model type. "
                "Choose a different name."
            )
        return cd

    def clean_dataset(self):
        ds = self.cleaned_data["dataset"]
        if not ds.target_column:
            raise forms.ValidationError("This dataset has no target column; edit it first.")
        return ds


class RunEditForm(HyperparameterFormMixin, forms.Form):
    name = forms.CharField(max_length=100, label="Run name")
    notes = forms.CharField(required=False, widget=forms.Textarea(attrs={"rows": 3}))

    def __init__(self, *args, run, **kwargs):
        super().__init__(*args, **kwargs)
        self.run = run
        self.add_hyperparameter_fields(run.model_type, run.hyperparameters)

    def clean_name(self):
        name = self.cleaned_data["name"]
        clash = TrainingRun.objects.filter(
            name=name, dataset=self.run.dataset, model_type=self.run.model_type
        ).exclude(pk=self.run.pk)
        if clash.exists():
            raise forms.ValidationError("Another run for this dataset and model already has that name.")
        return name


class RunFilterForm(forms.Form):
    model_type = forms.ModelChoiceField(
        queryset=ModelType.objects.all(), required=False, empty_label="Any model"
    )
    dataset = forms.ModelChoiceField(
        queryset=Dataset.objects.all(), required=False, empty_label="Any dataset"
    )
    status = forms.ChoiceField(
        choices=[("", "Any status")] + TrainingRun.STATUS_CHOICES, required=False
    )
    metric = forms.ChoiceField(required=False, label="Test metric")
    min_value = forms.FloatField(required=False, label="Metric from")
    max_value = forms.FloatField(required=False, label="Metric to")
    date_from = forms.DateField(required=False, widget=forms.DateInput(attrs={"type": "date"}))
    date_to = forms.DateField(required=False, widget=forms.DateInput(attrs={"type": "date"}))

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        names = list(
            Metric.objects.order_by().values_list("name", flat=True).distinct().order_by("name")
        )
        self.fields["metric"].choices = [(n, n) for n in names]
        self.default_metric = "accuracy" if "accuracy" in names else (names[0] if names else None)

    def clean(self):
        cd = super().clean()
        lo, hi = cd.get("min_value"), cd.get("max_value")
        if lo is not None and hi is not None and lo > hi:
            raise forms.ValidationError("'Metric from' must not exceed 'Metric to'.")
        a, b = cd.get("date_from"), cd.get("date_to")
        if a and b and a > b:
            raise forms.ValidationError("'Date from' must not be after 'Date to'.")
        return cd
