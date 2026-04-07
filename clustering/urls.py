from django.urls import path
from . import views
# from .views import show_aggregate, show_normalized, show_embeddings
from django.shortcuts import render


urlpatterns = [
    path('', views.index, name='index'),
    path('dashboard/', views.index, name='dashboard'),
    path('detail/<str:method_name>/', views.detail_method, name='detail_method'),
    path('export/<str:method_name>/', views.export_results, name='export_results'),
    path('evaluation/', views.evaluation, name='evaluation'),
    path('api/cluster-detail/', views.api_cluster_detail),
    # path("preview/", lambda req: render(req, "clustering/data_preview.html")),
    # path("show_aggregate/", show_aggregate),
    # path("show_normalized/", show_normalized),
    # path("show_embeddings/", show_embeddings),
    # path('clusters/', views.show_clusters, name='show_clusters'),
    # path('optimal-k/', views.synthetic_optimal_k_analysis, name='optimal_k'),
    # path('evaluation/', views.synthetic_evaluation, name='evaluation'),
    # path('compare/', views.synthetic_compare, name='compare'),
]