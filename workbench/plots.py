"""Plots of trained models, drawn with matplotlib and returned as PNG bytes."""

import io
import os

import joblib
import numpy as np
from django.conf import settings
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
from sklearn.model_selection import learning_curve
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import plot_tree

from . import ml

PLOTS = {
    "confusion": "Confusion matrix (test set)",
    "importance": "Feature importance",
    "tree": "Decision tree (top levels)",
    "boundary": "Decision boundary (2-D projection)",
    "loss": "Training loss curve",
    "learning": "Learning curve (cross-validation)",
}


def _model_path(run):
    return os.path.join(settings.MEDIA_ROOT, run.model_file_path) if run.model_file_path else None


def available_plots(run):
    """The (key, label) pairs of plots that apply to this run."""
    path = _model_path(run)
    if run.status != "completed" or not path or not os.path.exists(path):
        return []
    task, slug = run.dataset.task_type, run.model_type.slug
    keys = []
    if task == "classification":
        keys.append("confusion")
    if slug in ("decision-tree", "random-forest") or (
        slug == "svm" and run.hyperparameters.get("kernel") == "linear"
    ):
        keys.append("importance")
    if slug == "decision-tree":
        keys.append("tree")
    if task == "classification":
        keys.append("boundary")
    if slug == "mlp":
        keys.insert(0, "loss")
    keys.append("learning")
    return [(k, PLOTS[k]) for k in keys]


def _fig(figsize):
    """A Figure with an Agg canvas attached (plot_tree needs one)."""
    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    return fig


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    return buf.getvalue()


def error_png(message):
    fig = _fig((6, 2))
    fig.text(0.5, 0.5, "Could not draw this plot:\n" + message[:200], ha="center", va="center", wrap=True)
    return _png(fig)


def _load(run):
    """The saved model and the same train/test split used when training."""
    task = run.dataset.task_type
    bundle = joblib.load(_model_path(run))
    X, y, classes = ml.load_xy(run.dataset.file.path, run.dataset.target_column, task)
    if list(X.columns) != bundle["features"]:
        raise ValueError("The dataset changed since this run was trained. Retrain the run.")
    X_tr, X_te, y_tr, y_te = ml.split_data(task, X, y, run.random_seed, run.test_split)
    return bundle, X_tr, X_te, y_tr, y_te


def _final_estimator(model):
    if hasattr(model, "regressor_"):  # MLP regression is wrapped
        model = model.regressor_
    return model[-1] if hasattr(model, "steps") else model


def _confusion(run, bundle, X_tr, X_te, y_tr, y_te):
    classes = bundle["classes"]
    pred = bundle["model"].predict(X_te)
    fig = _fig((6, 5))
    ax = fig.subplots()
    ConfusionMatrixDisplay.from_predictions(
        y_te, pred, labels=list(range(len(classes))), display_labels=classes,
        ax=ax, cmap="Blues", colorbar=False,
    )
    ax.tick_params(axis="x", rotation=45)
    ax.set_title(f"Test-set confusion matrix (accuracy {accuracy_score(y_te, pred):.3f})")
    return fig


def _importance(run, bundle, X_tr, X_te, y_tr, y_te):
    final = _final_estimator(bundle["model"])
    if hasattr(final, "feature_importances_"):
        values, xlabel = final.feature_importances_, "Importance"
    else:  # linear SVM: mean |coefficient|
        values, xlabel = np.abs(final.coef_).mean(axis=0), "Mean |coefficient| (standardized features)"
    names = np.array(bundle["features"])
    top = np.argsort(values)[::-1][:15][::-1]
    fig = _fig((7, max(3, 0.35 * len(top) + 1)))
    ax = fig.subplots()
    ax.barh(names[top], values[top], color="#0d6b6b")
    ax.set_xlabel(xlabel)
    ax.set_title(f"Top {len(top)} features")
    return fig


def _tree(run, bundle, X_tr, X_te, y_tr, y_te):
    model = _final_estimator(bundle["model"])
    fig = _fig((14, 7))
    ax = fig.subplots()
    plot_tree(
        model, feature_names=bundle["features"], class_names=bundle["classes"] or None,
        filled=True, impurity=False, max_depth=3, fontsize=8, ax=ax,
    )
    ax.set_title(f"First 3 levels of a tree with depth {model.get_depth()}")
    return fig


def _boundary(run, bundle, X_tr, X_te, y_tr, y_te):
    if X_tr.shape[1] < 2:
        raise ValueError("Needs at least two feature columns.")
    classes = bundle["classes"]
    scaler = StandardScaler().fit(X_tr)
    pca = PCA(n_components=2, random_state=run.random_seed).fit(scaler.transform(X_tr))
    Z_tr, Z_te = (pca.transform(scaler.transform(a)) for a in (X_tr, X_te))
    # A boundary can only be drawn in 2-D, so refit the same model on two PCA components.
    est = ml.build_estimator(run.model_type.slug, run.dataset.task_type, run.hyperparameters, run.random_seed)
    est.fit(Z_tr, y_tr)

    allz = np.vstack([Z_tr, Z_te])
    pad = 0.1 * (allz.max(axis=0) - allz.min(axis=0))
    (x0, y0), (x1, y1) = allz.min(axis=0) - pad, allz.max(axis=0) + pad
    xx, yy = np.meshgrid(np.linspace(x0, x1, 200), np.linspace(y0, y1, 200))
    zz = est.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    base = colormaps["tab10"]
    colors = [base(i % 10) for i in range(len(classes))]
    fig = _fig((7, 6))
    ax = fig.subplots()
    ax.contourf(xx, yy, zz, levels=np.arange(len(classes) + 1) - 0.5, colors=colors, alpha=0.25)
    ax.scatter(*Z_tr.T, c=[colors[i] for i in y_tr], s=14, alpha=0.5)
    ax.scatter(*Z_te.T, c=[colors[i] for i in y_te], s=40, edgecolors="black", linewidths=0.8)
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    acc = accuracy_score(y_te, est.predict(Z_te))
    ax.set_title(
        f"2-D refit: test accuracy {acc:.3f}, {pca.explained_variance_ratio_.sum():.0%} of variance kept",
        fontsize=10,
    )
    ax.legend(
        handles=[Patch(color=colors[i], label=c) for i, c in enumerate(classes)][:12],
        fontsize=8, loc="best",
    )
    return fig


def _loss(run, bundle, X_tr, X_te, y_tr, y_te):
    """MLP loss per epoch, plus the validation score if early stopping was on."""
    net = _final_estimator(bundle["model"])
    loss = net.loss_curve_
    epochs = np.arange(1, len(loss) + 1)
    fig = _fig((7, 4.5))
    ax = fig.subplots()
    lines = ax.plot(epochs, loss, color="#0d6b6b", label="Training loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss")
    ax.set_yscale("log" if min(loss) > 0 and max(loss) / min(loss) > 50 else "linear")
    val = getattr(net, "validation_scores_", None)
    if val:
        ax2 = ax.twinx()
        metric = "accuracy" if run.dataset.task_type == "classification" else "R\u00b2"
        lines += ax2.plot(epochs, val, color="#c2571a", linestyle="--", label=f"Validation {metric}")
        ax2.set_ylabel(f"Validation {metric}")
    ax.legend(lines, [l.get_label() for l in lines], loc="center right")
    title = f"Final training loss {loss[-1]:.4f} after {len(loss)} epochs"
    if net.n_iter_ >= net.max_iter:
        title += " (hit max_iter before converging)"
    ax.set_title(title, fontsize=10)
    return fig


def _learning(run, bundle, X_tr, X_te, y_tr, y_te):
    """Training vs cross-validation score as the training set grows."""
    task = run.dataset.task_type
    cv = 5
    if task == "classification":
        cv = min(5, int(np.bincount(y_tr).min()))
    if cv < 2:
        raise ValueError("Not enough rows in the smallest class for cross-validation.")
    est = ml.build_estimator(run.model_type.slug, task, run.hyperparameters, run.random_seed)
    sizes, train_scores, val_scores = learning_curve(
        est, X_tr, y_tr, cv=cv, train_sizes=np.linspace(0.2, 1.0, 5),
        shuffle=True, random_state=run.random_seed,
    )
    label = "Accuracy" if task == "classification" else "R\u00b2"
    fig = _fig((7, 4.5))
    ax = fig.subplots()
    for scores, name, color in ((train_scores, "Training score", "#0d6b6b"),
                                (val_scores, "Cross-validation score", "#c2571a")):
        mean, std = scores.mean(axis=1), scores.std(axis=1)
        ax.plot(sizes, mean, marker="o", color=color, label=name)
        ax.fill_between(sizes, mean - std, mean + std, color=color, alpha=0.15)
    ax.set_xlabel("Training examples")
    ax.set_ylabel(label)
    ax.legend(loc="best")
    ax.set_title(f"{cv}-fold cross-validation on the training split", fontsize=10)
    return fig


_DRAWERS = {"confusion": _confusion, "importance": _importance, "tree": _tree, "boundary": _boundary,
            "loss": _loss, "learning": _learning}


def render_plot(run, kind):
    """PNG bytes of one plot."""
    return _png(_DRAWERS[kind](run, *_load(run)))
