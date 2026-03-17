"""Utility functions for Industrial IoT Fault Detection system."""

import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import tensorflow as tf
from omegaconf import DictConfig, OmegaConf


def setup_logging(
    level: str = "INFO",
    log_file: Optional[Union[str, Path]] = None,
    format_string: Optional[str] = None,
) -> logging.Logger:
    """Set up logging configuration.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional log file path
        format_string: Custom format string for log messages
        
    Returns:
        Configured logger instance
    """
    if format_string is None:
        format_string = (
            "%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s"
        )
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=format_string,
        handlers=[
            logging.StreamHandler(),
            *([logging.FileHandler(log_file)] if log_file else []),
        ],
    )
    
    return logging.getLogger(__name__)


def set_deterministic_seed(seed: int = 42) -> None:
    """Set deterministic seeds for all random number generators.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tf.random.set_seed(seed)
    
    # Ensure deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set environment variables for TensorFlow
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    os.environ["TF_CUDNN_DETERMINISTIC"] = "1"


def get_device(device: Optional[str] = None) -> str:
    """Get the best available device for computation.
    
    Args:
        device: Preferred device ('cpu', 'cuda', 'mps', 'auto')
        
    Returns:
        Available device string
    """
    if device is None or device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    
    if device == "cuda" and not torch.cuda.is_available():
        logging.warning("CUDA not available, falling back to CPU")
        return "cpu"
    
    if device == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        logging.warning("MPS not available, falling back to CPU")
        return "cpu"
    
    return device


def load_config(config_path: Union[str, Path]) -> DictConfig:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        OmegaConf configuration object
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    return OmegaConf.load(config_path)


def save_config(config: DictConfig, save_path: Union[str, Path]) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: Configuration object to save
        save_path: Path where to save the configuration
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, save_path)


def ensure_dir(path: Union[str, Path]) -> Path:
    """Ensure directory exists, create if it doesn't.
    
    Args:
        path: Directory path
        
    Returns:
        Path object of the directory
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_model_size(model: Union[torch.nn.Module, tf.keras.Model]) -> float:
    """Calculate model size in MB.
    
    Args:
        model: PyTorch or TensorFlow model
        
    Returns:
        Model size in megabytes
    """
    if isinstance(model, torch.nn.Module):
        param_size = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
        total_size = param_size + buffer_size
    elif isinstance(model, tf.keras.Model):
        # For TensorFlow models, we need to save and check file size
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".h5") as tmp:
            model.save(tmp.name)
            total_size = os.path.getsize(tmp.name)
    else:
        raise ValueError(f"Unsupported model type: {type(model)}")
    
    return total_size / (1024 * 1024)  # Convert to MB


def format_time(seconds: float) -> str:
    """Format time duration in human-readable format.
    
    Args:
        seconds: Time duration in seconds
        
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {minutes}m {secs:.1f}s"


def validate_config(config: DictConfig, required_keys: list) -> None:
    """Validate configuration has required keys.
    
    Args:
        config: Configuration object
        required_keys: List of required configuration keys
        
    Raises:
        ValueError: If required keys are missing
    """
    missing_keys = []
    for key in required_keys:
        if key not in config:
            missing_keys.append(key)
    
    if missing_keys:
        raise ValueError(f"Missing required configuration keys: {missing_keys}")


def mask_sensitive_data(data: Dict[str, Any], sensitive_keys: list) -> Dict[str, Any]:
    """Mask sensitive data in dictionary for logging.
    
    Args:
        data: Dictionary containing potentially sensitive data
        sensitive_keys: List of keys to mask
        
    Returns:
        Dictionary with sensitive values masked
    """
    masked_data = data.copy()
    for key in sensitive_keys:
        if key in masked_data:
            masked_data[key] = "***MASKED***"
    return masked_data


class PerformanceTimer:
    """Context manager for timing operations."""
    
    def __init__(self, operation_name: str = "Operation"):
        """Initialize timer.
        
        Args:
            operation_name: Name of the operation being timed
        """
        self.operation_name = operation_name
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        """Start timing."""
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Stop timing and log result."""
        self.end_time = time.time()
        duration = self.end_time - self.start_time
        logging.info(f"{self.operation_name} completed in {format_time(duration)}")


# Import time module for PerformanceTimer
import time
