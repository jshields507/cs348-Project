"""Dataset loading, training and evaluation with scikit-learn."""

import os

import joblib
import numpy as np
import pandas as pd
from django.conf import settings
from django.db import transaction
from django.utils import timezone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
    precision_score, r2_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .models import DatasetColumn, Metric

# slug -> (classifier, regressor, needs scaling)
ESTIMATORS = {
    "decision-tree": (DecisionTreeClassifier, DecisionTreeRegressor, False),
    "random-forest": (RandomForestClassifier, RandomForestRegressor, False),
    "svm": (SVC, SVR, True),
    "mlp": (MLPClassifier, MLPRegressor, True),
}

MAX_CATEGORIES = 30  # text columns with more distinct values (ids, names) are dropped


def ingest_dataset(dataset):
    """Record the CSV shape and create one DatasetColumn per column."""
    df = pd.read_csv(dataset.file.path)
    if df.shape[1] < 2:
        raise ValueError("The CSV needs at least two columns (features and a target).")
    dataset.num_rows = len(df)
    dataset.target_column = str(df.columns[-1])  # default, editable later
    dataset.num_features = df.shape[1] - 1
    dataset.save()
    # Inserts all into the dataset in one query
    DatasetColumn.objects.bulk_create(
        DatasetColumn(
            dataset=dataset, name=str(name), dtype=str(dtype),
            is_target=(str(name) == dataset.target_column),
        )
        for name, dtype in df.dtypes.items()
    )


def load_xy(path, target, task_type):
    """Turn a CSV into numeric features X and a target y."""
    df = pd.read_csv(path)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' is not in the file.")
    df = df.dropna(subset=[target]).reset_index(drop=True)
    y = df[target]
    X = df.drop(columns=[target]).dropna(axis=1, how="all")

    for col in list(X.columns):
        if not pd.api.types.is_numeric_dtype(X[col]) and X[col].nunique() > MAX_CATEGORIES:
            X = X.drop(columns=[col])
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].fillna(X[col].median())
        else:
            X[col] = X[col].fillna(X[col].mode().iloc[0]).astype(str)
    X = pd.get_dummies(X, dtype=float)
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns were found.")

    if task_type == "classification":
        encoder = LabelEncoder()
        y = encoder.fit_transform(y.astype(str))
        classes = [str(c) for c in encoder.classes_]
    else:
        y = pd.to_numeric(y).astype(float).to_numpy()
        classes = []
    return X, y, classes


def build_estimator(slug, task_type, params, seed):
    clf_cls, reg_cls, scale = ESTIMATORS[slug]
    cls = clf_cls if task_type == "classification" else reg_cls
    params = dict(params)
    if isinstance(params.get("hidden_layer_sizes"), str):  # "64,32" -> (64, 32)
        try:
            params["hidden_layer_sizes"] = tuple(
                int(x) for x in params["hidden_layer_sizes"].split(",") if x.strip()
            )
        except ValueError:
            raise ValueError("hidden_layer_sizes must be comma-separated integers, e.g. 64,32")
        if not params["hidden_layer_sizes"] or min(params["hidden_layer_sizes"]) < 1:
            raise ValueError("hidden_layer_sizes needs at least one layer with 1+ neurons.")
    if "random_state" in cls().get_params():
        params.setdefault("random_state", seed)
    estimator = cls(**params)
    model = make_pipeline(StandardScaler(), estimator) if scale else estimator
    if slug == "mlp" and task_type == "regression":
        # The MLP trains poorly on large target values, so standardize the target.
        model = TransformedTargetRegressor(regressor=model, transformer=StandardScaler())
    return model


def evaluate(task_type, y_true, y_pred):
    if task_type == "classification":
        kw = {"average": "weighted", "zero_division": 0}
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, **kw),
            "recall": recall_score(y_true, y_pred, **kw),
            "f1": f1_score(y_true, y_pred, **kw),
        }
    return {
        "r2": r2_score(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": mean_absolute_error(y_true, y_pred),
    }


def split_data(task_type, X, y, seed, test_split):
    """Train/test split shared by training and the plots, so both use the same rows."""
    stratify = None
    if task_type == "classification" and pd.Series(y).value_counts().min() >= 2:
        stratify = y
    return train_test_split(X, y, test_size=test_split, random_state=seed, stratify=stratify)


def fit_and_score(slug, task_type, params, seed, test_split, X, y):
    X_tr, X_te, y_tr, y_te = split_data(task_type, X, y, seed, test_split)
    model = build_estimator(slug, task_type, params, seed)
    model.fit(X_tr, y_tr)
    scores = {
        "train": evaluate(task_type, y_tr, model.predict(X_tr)),
        "test": evaluate(task_type, y_te, model.predict(X_te)),
    }
    return model, scores


def remove_model_file(run):
    if run.model_file_path:
        path = os.path.join(settings.MEDIA_ROOT, run.model_file_path)
        if os.path.exists(path):
            os.remove(path)


def train_run(run):
    """Train a run, replace its metrics and save the model. Returns True on success."""
    ds = run.dataset
    try:
        X, y, classes = load_xy(ds.file.path, ds.target_column, ds.task_type)
        model, scores = fit_and_score(
            run.model_type.slug, ds.task_type, run.hyperparameters,
            run.random_seed, run.test_split, X, y,
        )
        rel_path = os.path.join("models", f"run_{run.pk}.joblib")
        abs_path = os.path.join(settings.MEDIA_ROOT, rel_path)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        joblib.dump({"model": model, "features": list(X.columns), "classes": classes}, abs_path)
    except Exception as exc:  # show the message on the run page instead of a 500 error
        run.metrics.all().delete()
        run.status, run.error_message = "failed", str(exc)
        run.save()
        return False

    with transaction.atomic():  # old metrics are replaced by the new ones, or not at all
        run.metrics.all().delete()
        # Creates all metrics in one SQL query
        Metric.objects.bulk_create(
            Metric(training_run=run, name=name, value=float(value), split=split)
            for split, values in scores.items()
            for name, value in values.items()
        )
        run.status, run.error_message = "completed", ""
        run.model_file_path = rel_path
        run.trained_at = timezone.now()
        run.save()
    return True
