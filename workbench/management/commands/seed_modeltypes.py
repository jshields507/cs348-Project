from django.core.management.base import BaseCommand

from workbench.models import HyperparameterDef, ModelType

# (name, slug, family, description, [(hparam, type, default, min, max, choices, help)])
SEED = [
    (
        "Decision Tree", "decision-tree", "tree",
        "A single tree that splits the data on feature thresholds.",
        [
            ("max_depth", "int", "", 1, 50, "", "Maximum tree depth (blank = unlimited)"),
            ("min_samples_split", "int", "2", 2, 100, "", "Samples needed to split a node"),
            ("min_samples_leaf", "int", "1", 1, 100, "", "Samples needed in a leaf"),
        ],
    ),
    (
        "Random Forest", "random-forest", "tree",
        "An ensemble of decision trees trained on random subsets.",
        [
            ("n_estimators", "int", "100", 10, 500, "", "Number of trees"),
            ("max_depth", "int", "", 1, 50, "", "Maximum tree depth (blank = unlimited)"),
            ("min_samples_split", "int", "2", 2, 100, "", "Samples needed to split a node"),
            ("max_features", "str", "sqrt", None, None, "sqrt,log2", "Features considered per split"),
        ],
    ),
    (
        "Support Vector Machine", "svm", "kernel",
        "Finds a maximum-margin boundary, optionally in a kernel feature space.",
        [
            ("C", "float", "1.0", 0.001, 1000, "", "Regularization strength (higher = less regularization)"),
            ("kernel", "str", "rbf", None, None, "rbf,linear,poly,sigmoid", "Kernel function"),
            ("gamma", "str", "scale", None, None, "scale,auto", "Kernel coefficient"),
            ("degree", "int", "3", 1, 6, "", "Polynomial degree (poly kernel only)"),
        ],
    ),
    (
        "Neural Network (MLP)", "mlp", "neural",
        "A multi-layer perceptron trained by gradient descent; records its loss every epoch.",
        [
            ("hidden_layer_sizes", "str", "64,32", None, None, "", "Neurons per hidden layer, comma-separated (e.g. 64,32)"),
            ("activation", "str", "relu", None, None, "relu,tanh,logistic", "Activation function"),
            ("learning_rate_init", "float", "0.001", 0.00001, 1, "", "Initial learning rate"),
            ("alpha", "float", "0.0001", 0, 10, "", "L2 regularization strength"),
            ("max_iter", "int", "200", 10, 2000, "", "Maximum training epochs"),
            ("early_stopping", "bool", "false", None, None, "", "Hold out 10% of training data and track a validation score"),
        ],
    ),
]


class Command(BaseCommand):
    help = "Insert (or refresh) the ModelType and HyperparameterDef lookup rows."

    def handle(self, *args, **options):
        for name, slug, family, desc, hparams in SEED:
            mt, _ = ModelType.objects.update_or_create(
                slug=slug, defaults={"name": name, "family": family, "description": desc}
            )
            for hp_name, dtype, default, lo, hi, choices, help_text in hparams:
                HyperparameterDef.objects.update_or_create(
                    model_type=mt,
                    name=hp_name,
                    defaults={
                        "data_type": dtype, "default_value": default,
                        "min_value": lo, "max_value": hi,
                        "choices": choices, "help_text": help_text,
                    },
                )
        self.stdout.write(self.style.SUCCESS("Seeded %d model types." % len(SEED)))
