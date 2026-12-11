from django.urls import path

from . import views

app_name = "workbench"

urlpatterns = [
    path("", views.index, name="index"),
    path("datasets/", views.dataset_list, name="dataset_list"),
    path("datasets/new/", views.dataset_create, name="dataset_create"),
    path("datasets/<str:pk>/edit/", views.dataset_edit, name="dataset_edit"),
    path("datasets/<str:pk>/delete/", views.dataset_delete, name="dataset_delete"),
    path("train/", views.train, name="train"),
    path("runs/", views.run_list, name="run_list"),
    path("runs/<int:pk>/", views.run_detail, name="run_detail"),
    path("runs/<int:pk>/plot/<slug:kind>.png", views.run_plot, name="run_plot"),
    path("runs/<int:pk>/edit/", views.run_edit, name="run_edit"),
    path("runs/<int:pk>/delete/", views.run_delete, name="run_delete"),
]
