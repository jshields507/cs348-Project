# ML Workbench (CS348)

Upload a CSV, train a model on it (decision tree, random forest, SVM or neural network), and compare runs in a filterable report. Django + SQLite + scikit-learn.

## Run locally
```bash
pip install -r requirements.txt
python manage.py makemigrations workbench
python manage.py migrate
python manage.py seed_modeltypes
python manage.py runserver
```
Open http://127.0.0.1:8000/. Sample CSVs are in `sample_data/` (iris and wine for classification, diabetes for regression). To use the admin pages, run `python manage.py createsuperuser`.

## Where things are
| Topic | File |
|---|---|
| Tables, keys, indexes | `workbench/models.py` |
| Add / edit / delete a run | `workbench/views.py`: `train`, `run_edit`, `run_delete` |
| Filtered report | `workbench/views.py`: `run_list`, `workbench/forms.py`: `RunFilterForm` |
| Dropdowns built from the database | `workbench/forms.py` |
| Training and plots | `workbench/ml.py`, `workbench/plots.py` |

## Tests and deployment
`python manage.py test` runs the report filter tests. `DEPLOY_OCI.md` explains how to host the app on an Oracle Cloud instance.
