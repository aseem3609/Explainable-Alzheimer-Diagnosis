"""
Django settings for MCI Predictor project.
"""
import os
from pathlib import Path

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = 'django-insecure-change-this-in-production-mci-predictor-2024'

DEBUG = True

ALLOWED_HOSTS = ['localhost', '127.0.0.1']

INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'predictor',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'mci_project.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

WSGI_APPLICATION = 'mci_project.wsgi.application'

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db.sqlite3',
    }
}

AUTH_PASSWORD_VALIDATORS = [
    {'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},
    {'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator'},
    {'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator'},
    {'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator'},
]

LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'UTC'
USE_I18N = True
USE_TZ = True

STATIC_URL = 'static/'
STATICFILES_DIRS = []

MEDIA_URL = '/media/'
MEDIA_ROOT = BASE_DIR / 'media'

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# Model checkpoints directory
CHECKPOINTS_DIR = BASE_DIR.parent / 'checkpoints'

# Groq API Configuration for LLM-powered features
GROQ_API_KEY = os.environ.get('GROQ_API_KEY', '')
GROQ_MODEL = 'llama-3.3-70b-versatile'  # Most capable model

# Experiment configurations
EXPERIMENTS = {
    'dual': {
        'name': 'Early Fusion 3D CNN',
        'description': 'Uses T0 and T12 scans with a 3D CNN early fusion architecture',
        'required_files': ['t0', 't12'],
        'input_shape': (96, 96, 96),
        'num_folds': 3,
        'model_prefix': 'mci_fold',
    },
    'siamese': {
        'name': 'Siamese Network 3D CNN',
        'description': 'Uses T0 and T12 scans with a Siamese temporal network',
        'required_files': ['t0', 't12'],
        'input_shape': (128, 128, 128),
        'num_folds': 3,
        'model_prefix': 'phase2_fold',
    }
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    ,
    # 'resnet18': {
    #     'name': 'ResNet18 (3 Timepoints)',
    #     'description': 'Uses T0, T1, T2 coronal slices with 2D ResNet18',
    #     'required_files': ['t0', 't1', 't2'],
    #     'input_shape': (40, 224, 224),
    #     'num_folds': 2,
    #     'model_prefix': 'best_model_fold_',
    # },
}
