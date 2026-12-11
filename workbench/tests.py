from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from .models import Dataset, Metric, ModelType, TrainingRun


def make_run(name, accuracy):
    ModelType.objects.get_or_create(slug="svm", defaults={"name": "SVM", "family": "kernel"})
    dataset, _ = Dataset.objects.get_or_create(
        name="iris", defaults={"file": "datasets/iris.csv", "target_column": "target"}
    )
    run = TrainingRun.objects.create(
        name=name, dataset=dataset, model_type_id="svm",
        status="completed", trained_at=timezone.now(),
    )
    Metric.objects.create(training_run=run, name="accuracy", split="test", value=accuracy)
    return run


class RunHistoryTests(TestCase):
    def test_metric_range_filter(self):
        make_run("low", 0.80)
        make_run("high", 0.97)
        response = self.client.get(
            reverse("workbench:run_list"),
            {"metric": "accuracy", "min_value": "0.95", "max_value": "1"},
        )
        self.assertEqual([r.name for r in response.context["runs"]], ["high"])

    def test_date_range_includes_the_end_day(self):
        make_run("today", 0.9)
        today = timezone.localdate().isoformat()
        response = self.client.get(reverse("workbench:run_list"), {"date_from": today, "date_to": today})
        self.assertEqual(len(response.context["runs"]), 1)
