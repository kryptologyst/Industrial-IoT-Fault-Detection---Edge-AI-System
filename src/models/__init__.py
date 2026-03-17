"""Model architectures for Industrial IoT Fault Detection."""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from ..utils import setup_logging


logger = setup_logging(__name__)


class PyTorchFaultDetector(nn.Module):
    """PyTorch-based fault detection model."""
    
    def __init__(
        self,
        input_dim: int = 4,
        hidden_dims: List[int] = [32, 16],
        dropout_rate: float = 0.2,
        activation: str = "relu",
    ):
        """Initialize PyTorch fault detector.
        
        Args:
            input_dim: Number of input features
            hidden_dims: List of hidden layer dimensions
            dropout_rate: Dropout rate for regularization
            activation: Activation function name
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        
        # Build network layers
        layers_list = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers_list.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU() if activation == "relu" else nn.GELU(),
                nn.Dropout(dropout_rate),
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers_list.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers_list)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize network weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Output tensor of shape (batch_size, 1)
        """
        return torch.sigmoid(self.network(x))
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Predict fault probabilities.
        
        Args:
            x: Input tensor
            
        Returns:
            Probability tensor
        """
        self.eval()
        with torch.no_grad():
            return self.forward(x)
    
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Predict fault labels.
        
        Args:
            x: Input tensor
            threshold: Classification threshold
            
        Returns:
            Binary prediction tensor
        """
        proba = self.predict_proba(x)
        return (proba > threshold).float()


class TensorFlowFaultDetector(keras.Model):
    """TensorFlow-based fault detection model."""
    
    def __init__(
        self,
        input_dim: int = 4,
        hidden_dims: List[int] = [32, 16],
        dropout_rate: float = 0.2,
        activation: str = "relu",
        **kwargs,
    ):
        """Initialize TensorFlow fault detector.
        
        Args:
            input_dim: Number of input features
            hidden_dims: List of hidden layer dimensions
            dropout_rate: Dropout rate for regularization
            activation: Activation function name
            **kwargs: Additional arguments for keras.Model
        """
        super().__init__(**kwargs)
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        
        # Input layer
        self.input_layer = layers.Input(shape=(input_dim,))
        
        # Hidden layers
        self.hidden_layers = []
        for hidden_dim in hidden_dims:
            self.hidden_layers.extend([
                layers.Dense(hidden_dim, activation=activation),
                layers.Dropout(dropout_rate),
            ])
        
        # Output layer
        self.output_layer = layers.Dense(1, activation="sigmoid")
        
        # Build model
        self._build_model()
    
    def _build_model(self):
        """Build the model architecture."""
        x = self.input_layer
        
        for layer in self.hidden_layers:
            x = layer(x)
        
        output = self.output_layer(x)
        
        self.model = keras.Model(inputs=self.input_layer, outputs=output)
    
    def call(self, inputs, training=None):
        """Forward pass.
        
        Args:
            inputs: Input tensor
            training: Training mode flag
            
        Returns:
            Output tensor
        """
        return self.model(inputs, training=training)
    
    def get_config(self):
        """Get model configuration."""
        config = super().get_config()
        config.update({
            "input_dim": self.input_dim,
            "hidden_dims": self.hidden_dims,
            "dropout_rate": self.dropout_rate,
        })
        return config


class QuantizedFaultDetector(nn.Module):
    """Quantized fault detection model for edge deployment."""
    
    def __init__(
        self,
        base_model: PyTorchFaultDetector,
        quantization_bits: int = 8,
    ):
        """Initialize quantized fault detector.
        
        Args:
            base_model: Base PyTorch model to quantize
            quantization_bits: Number of bits for quantization
        """
        super().__init__()
        
        self.base_model = base_model
        self.quantization_bits = quantization_bits
        
        # Quantization parameters
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.zero_point = nn.Parameter(torch.tensor(0.0))
        
        # Quantization range
        self.qmin = 0
        self.qmax = 2 ** quantization_bits - 1
    
    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize input tensor.
        
        Args:
            x: Input tensor
            
        Returns:
            Quantized tensor
        """
        # Clamp to quantization range
        x_clamped = torch.clamp(x, self.qmin, self.qmax)
        
        # Quantize
        x_quantized = torch.round(x_clamped / self.scale + self.zero_point)
        
        # Dequantize
        x_dequantized = (x_quantized - self.zero_point) * self.scale
        
        return x_dequantized
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with quantization.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor
        """
        # Quantize input
        x_quantized = self.quantize(x)
        
        # Forward through base model
        output = self.base_model(x_quantized)
        
        return output


class PrunedFaultDetector(nn.Module):
    """Pruned fault detection model for edge deployment."""
    
    def __init__(
        self,
        base_model: PyTorchFaultDetector,
        pruning_ratio: float = 0.3,
    ):
        """Initialize pruned fault detector.
        
        Args:
            base_model: Base PyTorch model to prune
            pruning_ratio: Fraction of weights to prune
        """
        super().__init__()
        
        self.base_model = base_model
        self.pruning_ratio = pruning_ratio
        
        # Apply pruning
        self._apply_pruning()
    
    def _apply_pruning(self):
        """Apply structured pruning to the model."""
        for module in self.base_model.modules():
            if isinstance(module, nn.Linear):
                # Calculate pruning threshold
                weights = module.weight.data
                threshold = torch.quantile(torch.abs(weights), self.pruning_ratio)
                
                # Create pruning mask
                mask = torch.abs(weights) > threshold
                
                # Apply mask
                module.weight.data *= mask.float()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor
        """
        return self.base_model(x)


class DistilledFaultDetector(nn.Module):
    """Distilled fault detection model (student model)."""
    
    def __init__(
        self,
        input_dim: int = 4,
        hidden_dims: List[int] = [16, 8],  # Smaller than teacher
        dropout_rate: float = 0.1,
        temperature: float = 3.0,
    ):
        """Initialize distilled fault detector.
        
        Args:
            input_dim: Number of input features
            hidden_dims: List of hidden layer dimensions (smaller than teacher)
            dropout_rate: Dropout rate for regularization
            temperature: Temperature for knowledge distillation
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        self.temperature = temperature
        
        # Build smaller network
        layers_list = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers_list.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers_list.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers_list)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize network weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor
        """
        return torch.sigmoid(self.network(x))
    
    def distillation_loss(
        self,
        student_output: torch.Tensor,
        teacher_output: torch.Tensor,
        true_labels: torch.Tensor,
        alpha: float = 0.7,
    ) -> torch.Tensor:
        """Compute knowledge distillation loss.
        
        Args:
            student_output: Student model output
            teacher_output: Teacher model output
            true_labels: Ground truth labels
            alpha: Weight between distillation and task loss
            
        Returns:
            Combined loss
        """
        # Task loss (binary cross-entropy)
        task_loss = F.binary_cross_entropy(student_output, true_labels)
        
        # Distillation loss (KL divergence)
        student_logits = torch.log(student_output / (1 - student_output))
        teacher_logits = torch.log(teacher_output / (1 - teacher_output))
        
        distillation_loss = F.kl_div(
            F.log_softmax(student_logits / self.temperature, dim=1),
            F.softmax(teacher_logits / self.temperature, dim=1),
            reduction="batchmean",
        ) * (self.temperature ** 2)
        
        # Combined loss
        total_loss = alpha * distillation_loss + (1 - alpha) * task_loss
        
        return total_loss


class ModelFactory:
    """Factory for creating different model types."""
    
    @staticmethod
    def create_model(
        model_type: str,
        input_dim: int = 4,
        hidden_dims: List[int] = [32, 16],
        dropout_rate: float = 0.2,
        **kwargs,
    ) -> Union[PyTorchFaultDetector, TensorFlowFaultDetector]:
        """Create a model instance.
        
        Args:
            model_type: Type of model to create ('pytorch' or 'tensorflow')
            input_dim: Number of input features
            hidden_dims: List of hidden layer dimensions
            dropout_rate: Dropout rate for regularization
            **kwargs: Additional model-specific arguments
            
        Returns:
            Model instance
        """
        if model_type.lower() == "pytorch":
            return PyTorchFaultDetector(
                input_dim=input_dim,
                hidden_dims=hidden_dims,
                dropout_rate=dropout_rate,
                **kwargs,
            )
        elif model_type.lower() == "tensorflow":
            return TensorFlowFaultDetector(
                input_dim=input_dim,
                hidden_dims=hidden_dims,
                dropout_rate=dropout_rate,
                **kwargs,
            )
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    
    @staticmethod
    def create_compressed_model(
        base_model: PyTorchFaultDetector,
        compression_type: str,
        **kwargs,
    ) -> Union[QuantizedFaultDetector, PrunedFaultDetector]:
        """Create a compressed model.
        
        Args:
            base_model: Base model to compress
            compression_type: Type of compression ('quantized' or 'pruned')
            **kwargs: Additional compression-specific arguments
            
        Returns:
            Compressed model instance
        """
        if compression_type.lower() == "quantized":
            return QuantizedFaultDetector(base_model, **kwargs)
        elif compression_type.lower() == "pruned":
            return PrunedFaultDetector(base_model, **kwargs)
        else:
            raise ValueError(f"Unsupported compression type: {compression_type}")


def count_parameters(model: nn.Module) -> int:
    """Count the number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model: nn.Module) -> float:
    """Get model size in megabytes.
    
    Args:
        model: PyTorch model
        
    Returns:
        Model size in MB
    """
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    total_size = param_size + buffer_size
    return total_size / (1024 * 1024)
