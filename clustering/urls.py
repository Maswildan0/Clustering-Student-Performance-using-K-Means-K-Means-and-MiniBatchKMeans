from django.urls import path
from . import views

urlpatterns = [
    # Landing page
    path('', views.landing_page, name='landing'),
    
    # Dashboard utama - tampilkan 3 metode dengan highlight "Best"
    path('dashboard/', views.dashboard, name='dashboard'),
    
    # Detail untuk setiap metode clustering
    path('detail/<str:method>/', views.detail_method, name='detail_method'),
    
    # Halaman lainnya (existing)
    path('clusters/', views.show_clusters, name='show_clusters'),
    path('optimal-k/', views.synthetic_optimal_k_analysis, name='optimal_k'),
    path('evaluation/', views.synthetic_evaluation, name='evaluation'),
    path('compare/', views.synthetic_compare, name='compare'),
]
