from datetime import datetime, time, timedelta

from django.contrib import messages
from django.db import transaction
from django.http import Http404, HttpResponse
from django.db.models import Avg, Count, FloatField, Max, OuterRef, Subquery
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone

from . import ml, plots
from .forms import (
    DatasetEditForm, DatasetUploadForm, RunEditForm, RunFilterForm, TrainForm,
)
from .models import Dataset, Metric, ModelType, TrainingRun


def index(request):
    context = {
        "dataset_count": Dataset.objects.count(),
        "run_count": TrainingRun.objects.count(),
        "model_count": ModelType.objects.count(),
        "recent_runs": TrainingRun.objects.select_related("dataset", "model_type")[:5],
    }
    return render(request, "workbench/index.html", context)


def dataset_list(request):
    # No need for transaction on reading dataset list
    datasets = Dataset.objects.annotate(run_count=Count("runs"))
    return render(request, "workbench/dataset_list.html", {"datasets": datasets})


def dataset_create(request):
    """Insert a Dataset and its DatasetColumn rows in one transaction."""
    form = DatasetUploadForm(request.POST or None, request.FILES or None)
    if request.method == "POST" and form.is_valid():
        dataset = None
        try:
            # Transaction for creating dataset, avoid key issues
            with transaction.atomic():
                dataset = form.save() # ORM Write!
                ml.ingest_dataset(dataset)
        except Exception as exc:
            if dataset is not None:
                dataset.file.delete(save=False)
            form.add_error("file", f"Could not read this CSV: {exc}")
        else:
            messages.success(request, "Dataset uploaded. Confirm the target column below.")
            return redirect("workbench:dataset_edit", pk=dataset.pk)
    return render(request, "workbench/form.html", {"form": form, "title": "Upload dataset"})


def dataset_edit(request, pk):
    """Update a Dataset. The target-column dropdown is built from its DatasetColumn rows."""
    dataset = get_object_or_404(Dataset, pk=pk)
    form = DatasetEditForm(request.POST or None, instance=dataset)
    if request.method == "POST" and form.is_valid():
        # Transaction to avoid dataset from having data from two separate updates
        with transaction.atomic():
            dataset = form.save(commit=False)
            dataset.num_features = dataset.columns.count() - 1
            dataset.save()
            dataset.columns.update(is_target=False)
            dataset.columns.filter(name=dataset.target_column).update(is_target=True)
        messages.success(request, "Dataset updated.")
        return redirect("workbench:dataset_list")
    return render(
        request, "workbench/form.html", {"form": form, "title": f"Edit dataset: {dataset.name}"}
    )


def dataset_delete(request, pk):
    """Delete a Dataset. Its columns, runs and metrics are deleted by cascade."""
    dataset = get_object_or_404(Dataset, pk=pk)
    if request.method == "POST":
        # Transaction to ensure entire deletion
        with transaction.atomic():
            for run in dataset.runs.all():
                ml.remove_model_file(run)
            dataset.file.delete(save=False)
            dataset.delete()
        messages.success(request, "Dataset deleted.")
        return redirect("workbench:dataset_list")
    return render(
        request, "workbench/confirm_delete.html",
        {"object": dataset, "kind": "dataset", "cancel_url": "workbench:dataset_list",
         "extra": f"This also deletes its {dataset.runs.count()} training run(s)."},
    )


def _selected_model_type(source):
    """The model chosen in the form, or the first one, so its hyperparameters can be shown."""
    try:
        return ModelType.objects.get(pk=source.get("model_type"))
    except (ModelType.DoesNotExist, ValueError, TypeError):
        return ModelType.objects.first()


def train(request):
    """Insert a TrainingRun. The hyperparameter fields come from HyperparameterDef rows."""
    if not ModelType.objects.exists():
        messages.warning(request, "No model types yet. Run: python manage.py seed_modeltypes")
    if request.method == "POST":
        model_type = _selected_model_type(request.POST)
        form = TrainForm(request.POST, model_type=model_type)
        if form.is_valid():
            cd = form.cleaned_data
            run = TrainingRun.objects.create(
                name=cd["name"], dataset=cd["dataset"], model_type=cd["model_type"],
                test_split=cd["test_split"], random_seed=cd["random_seed"],
                notes=cd["notes"], hyperparameters=form.cleaned_hyperparameters(),
            )
            # Transaction done in train_run
            if ml.train_run(run):
                messages.success(request, "Training finished.")
            else:
                messages.error(request, "Training failed: " + run.error_message)
            return redirect("workbench:run_detail", pk=run.pk)
    else:
        model_type = _selected_model_type(request.GET)
        initial = request.GET.dict()
        if model_type:
            initial["model_type"] = model_type.pk
        form = TrainForm(initial=initial, model_type=model_type)
    return render(request, "workbench/train.html", {"form": form, "title": "Train a model"})


def _day_start(day):
    return timezone.make_aware(datetime.combine(day, time.min))


def _day_start(day):
    return timezone.make_aware(datetime.combine(day, time.min))


def run_list(request):
    """Report of training runs, filtered by model, dataset, status, dates and a metric range."""
    form = RunFilterForm(request.GET or None)
    cd = form.cleaned_data if form.is_bound and form.is_valid() else {}
    metric = cd.get("metric") or form.default_metric

    runs = TrainingRun.objects.select_related("dataset", "model_type")
    if cd.get("model_type"):
        runs = runs.filter(model_type=cd["model_type"])
    if cd.get("dataset"):
        runs = runs.filter(dataset=cd["dataset"])
    if cd.get("status"):
        runs = runs.filter(status=cd["status"])
    # Plain comparisons on trained_at (not __date) so run_trained_idx can be used.
    if cd.get("date_from"):
        runs = runs.filter(trained_at__gte=_day_start(cd["date_from"]))
    if cd.get("date_to"):
        runs = runs.filter(trained_at__lt=_day_start(cd["date_to"] + timedelta(days=1)))

    if metric:
        test_value = Metric.objects.filter(
            training_run=OuterRef("pk"), name=metric, split="test"
        ).values("value")[:1]
        runs = runs.annotate(metric_value=Subquery(test_value, output_field=FloatField()))
        # IN-subquery so metric_name_split_value_idx can answer the range.
        lo, hi = cd.get("min_value"), cd.get("max_value")
        if lo is not None or hi is not None:
            in_range = Metric.objects.filter(name=metric, split="test")
            if lo is not None:
                in_range = in_range.filter(value__gte=lo)
            if hi is not None:
                in_range = in_range.filter(value__lte=hi)
            runs = runs.filter(pk__in=in_range.values("training_run"))

    # No transaction for read-only. Stats MIGHT be different than training runs
    rows = list(runs.order_by("-created_at"))
    if metric:
        stats = runs.aggregate(count=Count("pk"), avg=Avg("metric_value"), best=Max("metric_value"))
    else:
        stats = runs.aggregate(count=Count("pk"))

    return render(
        request, "workbench/run_list.html",
        {"form": form, "runs": rows, "metric": metric, "stats": stats},
    )


def run_detail(request, pk):
    run = get_object_or_404(
        TrainingRun.objects.select_related("dataset", "model_type"), pk=pk
    )
    table = {}
    for m in run.metrics.all():
        table.setdefault(m.name, {})[m.split] = m.value
    metric_rows = [{"name": n, "train": v.get("train"), "test": v.get("test")} for n, v in table.items()]
    return render(
        request, "workbench/run_detail.html",
        {"run": run, "metric_rows": metric_rows, "plots": plots.available_plots(run)},
    )


def run_plot(request, pk, kind):
    """Return one plot of a trained run as a PNG image."""
    run = get_object_or_404(TrainingRun.objects.select_related("dataset", "model_type"), pk=pk)
    if kind not in dict(plots.available_plots(run)):
        raise Http404("No such plot for this run")
    try:
        png = plots.render_plot(run, kind)
    except Exception as exc:
        png = plots.error_png(str(exc))
    return HttpResponse(png, content_type="image/png")


def run_edit(request, pk):
    """Update a TrainingRun. Changing its hyperparameters retrains it and replaces its metrics."""
    run = get_object_or_404(TrainingRun.objects.select_related("model_type"), pk=pk)
    if request.method == "POST":
        form = RunEditForm(request.POST, run=run)
        if form.is_valid():
            new_params = form.cleaned_hyperparameters()
            changed = new_params != run.hyperparameters
            run.name = form.cleaned_data["name"]
            run.notes = form.cleaned_data["notes"]
            run.hyperparameters = new_params
            run.save()
            if changed:
                if ml.train_run(run):
                    messages.success(request, "Run updated and retrained.")
                else:
                    messages.error(request, "Retraining failed: " + run.error_message)
            else:
                messages.success(request, "Run updated.")
            return redirect("workbench:run_detail", pk=run.pk)
    else:
        form = RunEditForm(run=run, initial={"name": run.name, "notes": run.notes})
    return render(
        request, "workbench/form.html", {"form": form, "title": f"Edit run: {run.name}"}
    )


def run_delete(request, pk):
    """Delete a TrainingRun. Its metrics are deleted by cascade."""
    run = get_object_or_404(TrainingRun, pk=pk)
    if request.method == "POST":
        # Transaction to ensure model and run deleted
        with transaction.atomic():
            ml.remove_model_file(run)
            run.delete()
        messages.success(request, "Run deleted.")
        return redirect("workbench:run_list")
    return render(
        request, "workbench/confirm_delete.html",
        {"object": run, "kind": "training run", "cancel_url": "workbench:run_list",
         "extra": "Its metrics are deleted too."},
    )


