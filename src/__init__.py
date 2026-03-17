"""Industrial IoT Fault Detection - Edge AI System."""

__version__ = "1.0.0"
__author__ = "Edge AI Research Team"
__description__ = "Edge AI Industrial IoT Fault Detection System"

from . import models
from . import data
from . import compression
from . import deployment
from . import evaluation
from . import utils

__all__ = [
    "models",
    "data", 
    "compression",
    "deployment",
    "evaluation",
    "utils",
]
