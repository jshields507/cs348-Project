from django.contrib import admin

from .models import Dataset, DatasetColumn, HyperparameterDef, Metric, ModelType, TrainingRun

for m in (ModelType, HyperparameterDef, Dataset, DatasetColumn, TrainingRun, Metric):
    admin.site.register(m)
