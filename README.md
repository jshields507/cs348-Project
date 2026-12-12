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

## AI Usage
Used: Claude
What I created:
- Project planning (ML Models, dataset uploading/management)
- Database Design 
  - Models, Databases, and Training Runs. 
  - Claude helped with how to store metadata. e.g. hyperparameter_def & dataset_columns
- Index decisions 
  - Many are made default in Django, primary keys
  - Choices were all informed by the reports, e.g. index on trained_at for training runs range query & metric values for range query
- Transactions
 - Ensured transactions were used throughout
 - Django provides an easy way (with transaction.atomic())
- Isolation Level
 - SQLLite is Serializable only
 - Why this is okay:
  - Usage of transactions
   - Locking a dataset & training run while training is correct
   - NO transactions for read-only, including listing datasets & making the list of runs
   - Technically serialized, effectively read uncommitted
- Views
 - Help from Claude w/ handling http
  - Request messages, redirecting
  - Validated against django http docs & shortcuts
 - Holds most CRUD operations
  - Transactions to Create, Edit, & Delete datasets
  - Call to create/edit/delete training run
  - Reading details & plots


What Claude created:
- Forms
 - Connecting front-end w/ backend
 - I Validated by checking against the database model designs
 - Additionally, checked django documentation on forms (e.g. fields, text areas, composition of model, fields & widgets)
 - I Checked that each form enforces correct input (types, no NULL values)
 - Validity also enforced by backend (unique constraints)
- ML & Plots
 - Project specific logic
 - Helped w/ implementation of injesting and training models
 - Verified w/ test case for training a model and added transactions
 - Additionally verified correctness against my knowledge/projects training models in CS373
- UI
  - See 'templates'
  - Review via parsing over each file, checking coherence
  - Checked connections with backend (how forms, datasets, hyperparameters, trainingruns, etc are processed)
  - Tested in the app interface.
- Bug fixing & Tests (only two)
  - Simple runs for checking that the ML route was valid. Datasets could be uploaded successfully and models trained on them correctly.
  - Ran the tests and traced calls
- Help with deployment to Cloud
 - See DEPLOY_OCI doc. Manging ports/vm settings.
 - Verification required me to execute & fix issues w/ packages