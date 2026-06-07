"""
Model architecture definitions for MCI prediction.
"""
from .compact3d import Compact3DNet
from .siamese import Siamese3DCNN
from .resnet18 import Coronal_CNN_Only_AD

__all__ = ['Compact3DNet', 'Siamese3DCNN', 'Coronal_CNN_Only_AD']
