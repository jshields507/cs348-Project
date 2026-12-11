from django.core.validators import RegexValidator
from django.db import models


class ModelType(models.Model):
    """Lookup table of the kinds of models the workbench can train."""

    FAMILY_CHOICES = [
        ("tree", "Tree-based"),
        ("kernel", "Kernel"),
        ("neural", "Neural network"),
        ("graph", "Graph"),
    ]

    name = models.CharField(max_length=100, unique=True)
    slug = models.SlugField(primary_key=True)
    family = models.CharField(max_length=20, choices=FAMILY_CHOICES)
    description = models.TextField(blank=True)

    class Meta:
        ordering = ["name"]

    def __str__(self):
        return self.name


class HyperparameterDef(models.Model):
    """One tunable setting of a ModelType. The train form is built from these rows."""

    DATA_TYPES = [("int", "Integer"), ("float", "Float"), ("str", "Text"), ("bool", "Boolean")]

    model_type = models.ForeignKey(
        ModelType, on_delete=models.CASCADE, related_name="hyperparameters"
    )
    name = models.CharField(max_length=50)
    data_type = models.CharField(max_length=10, choices=DATA_TYPES)
    default_value = models.CharField(max_length=50, blank=True)
    min_value = models.FloatField(null=True, blank=True)
    max_value = models.FloatField(null=True, blank=True)
    choices = models.CharField(
        max_length=200, blank=True, help_text="Comma-separated allowed values (makes a dropdown)"
    )
    help_text = models.CharField(max_length=200, blank=True)

    class Meta:
        ordering = ["id"]
        constraints = [
            models.UniqueConstraint(fields=["model_type", "name"], name="unique_hparam_per_model")
        ]

    def choice_list(self):
        return [c.strip() for c in self.choices.split(",") if c.strip()]

    def __str__(self):
        return f"{self.model_type.name}.{self.name}"


class Dataset(models.Model):
    TASK_CHOICES = [("classification", "Classification"), ("regression", "Regression")]

    name = models.CharField(
        max_length=100, primary_key=True,
        validators=[RegexValidator(r"^[^/\\]+$", "Dataset names cannot contain / or \\.")],
    )
    description = models.TextField(blank=True)
    file = models.FileField(upload_to="datasets/")
    task_type = models.CharField(max_length=20, choices=TASK_CHOICES, default="classification")
    target_column = models.CharField(max_length=100, blank=True)
    num_rows = models.PositiveIntegerField(default=0)
    num_features = models.PositiveIntegerField(default=0)
    uploaded_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-uploaded_at"]

    def __str__(self):
        return self.name


class DatasetColumn(models.Model):
    dataset = models.ForeignKey(Dataset, on_delete=models.CASCADE, related_name="columns")
    name = models.CharField(max_length=100)
    dtype = models.CharField(max_length=30)
    is_target = models.BooleanField(default=False)

    class Meta:
        ordering = ["id"]
        constraints = [
            models.UniqueConstraint(fields=["dataset", "name"], name="unique_column_per_dataset")
        ]

    def __str__(self):
        return f"{self.dataset.name}.{self.name}"


class TrainingRun(models.Model):
    STATUS_CHOICES = [
        ("pending", "Pending"),
        ("completed", "Completed"),
        ("failed", "Failed"),
    ]

    name = models.CharField(max_length=100)
    dataset = models.ForeignKey(Dataset, on_delete=models.CASCADE, related_name="runs")
    model_type = models.ForeignKey(ModelType, on_delete=models.PROTECT, related_name="runs")
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="pending")
    test_split = models.FloatField(default=0.2)
    random_seed = models.IntegerField(default=42)
    hyperparameters = models.JSONField(default=dict, blank=True)
    notes = models.TextField(blank=True)
    error_message = models.TextField(blank=True)
    model_file_path = models.CharField(max_length=255, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    trained_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            # latest runs (home page) and Run history ordering
            models.Index(fields=["-created_at"], name="run_created_idx"),
            # Run history date-range filter
            models.Index(fields=["trained_at"], name="run_trained_idx"),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=["name", "dataset", "model_type"], name="unique_run_name_per_dataset_model"
            )
        ]

    def __str__(self):
        return self.name


class Metric(models.Model):
    SPLIT_CHOICES = [("train", "Train"), ("test", "Test")]

    training_run = models.ForeignKey(TrainingRun, on_delete=models.CASCADE, related_name="metrics")
    name = models.CharField(max_length=30)
    value = models.FloatField()
    split = models.CharField(max_length=10, choices=SPLIT_CHOICES)

    class Meta:
        ordering = ["name", "split"]
        indexes = [
            # Run history metric-range filter
            models.Index(fields=["name", "split", "value"], name="metric_name_split_value_idx"),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=["training_run", "name", "split"], name="unique_metric_per_run_split"
            )
        ]

    def __str__(self):
        return f"{self.training_run.name}: {self.name} ({self.split}) = {self.value:.4f}"
