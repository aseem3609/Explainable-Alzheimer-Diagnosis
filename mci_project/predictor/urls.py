"""
URL configuration for predictor app.
"""
from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('results/', views.results, name='results'),
    path('api/experiments/', views.get_experiments, name='get_experiments'),
    path('api/predict/', views.predict, name='predict'),
    path('api/chat/', views.chat, name='chat'),
    path('api/health/', views.health_check, name='health_check'),
]
