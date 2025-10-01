from django.urls import path
from . import views

urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("detail/<str:method>/", views.detail_method, name="detail_method"),
    path("clusters/", views.show_clusters, name="clusters"),
    path('synthetic_optimal_k/', views.synthetic_optimal_k_analysis, name='optimal_k'),
    path('synthetic_evaluation/', views.synthetic_evaluation, name='evaluation'),
    path('synthetic_compare/', views.synthetic_compare, name='compare'),
    path('index/', views.index, name='index'),
    path("landing/", views.landing_page, name="landing"),
]