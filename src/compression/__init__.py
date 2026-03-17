"""Model compression techniques for Industrial IoT Fault Detection."""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from sklearn.metrics import accuracy_score
from omegaconf import DictConfig

from ..utils import setup_logging, get_model_size


logger = setup_logging(__name__)


class QuantizationManager:
    """Manage model quantization for edge deployment."""
    
    def __init__(self, config: DictConfig):
        """Initialize quantization manager.
        
        Args:
            config: Quantization configuration
        """
        self.config = config
        self.quantization_bits = config.compression.quantization_bits
        self.calibration_method = config.compression.calibration_method
        self.symmetric = config.compression.symmetric
        self.per_channel = config.compression.per_channel
    
    def quantize_model(
        self,
        model: nn.Module,
        calibration_data: np.ndarray,
        device: str = "cpu",
    ) -> nn.Module:
        """Quantize model using calibration data.
        
        Args:
            model: PyTorch model to quantize
            calibration_data: Data for calibration
            device: Device to use for quantization
            
        Returns:
            Quantized model
        """
        logger.info(f"Quantizing model with {self.quantization_bits}-bit quantization")
        
        model.eval()
        model = model.to(device)
        
        # Prepare calibration data
        calibration_tensor = torch.FloatTensor(calibration_data).to(device)
        
        # Quantize model
        if self.quantization_bits == 8:
            quantized_model = self._quantize_int8(model, calibration_tensor)
        elif self.quantization_bits == 4:
            quantized_model = self._quantize_int4(model, calibration_tensor)
        else:
            raise ValueError(f"Unsupported quantization bits: {self.quantization_bits}")
        
        logger.info("Model quantization completed")
        return quantized_model
    
    def _quantize_int8(self, model: nn.Module, calibration_data: torch.Tensor) -> nn.Module:
        """Quantize model to INT8.
        
        Args:
            model: Model to quantize
            calibration_data: Calibration data
            
        Returns:
            Quantized model
        """
        # Use PyTorch's built-in quantization
        model.eval()
        
        # Fuse modules for quantization
        model_fused = torch.quantization.fuse_modules(model, [])
        
        # Set quantization configuration
        model_fused.qconfig = torch.quantization.get_default_qconfig('fbgemm')
        
        # Prepare model for quantization
        model_prepared = torch.quantization.prepare(model_fused)
        
        # Calibrate model
        with torch.no_grad():
            for i in range(0, len(calibration_data), 32):
                batch = calibration_data[i:i+32]
                model_prepared(batch)
        
        # Convert to quantized model
        quantized_model = torch.quantization.convert(model_prepared)
        
        return quantized_model
    
    def _quantize_int4(self, model: nn.Module, calibration_data: torch.Tensor) -> nn.Module:
        """Quantize model to INT4 (simplified implementation).
        
        Args:
            model: Model to quantize
            calibration_data: Calibration data
            
        Returns:
            Quantized model
        """
        # For INT4, we'll use a simplified approach
        # In practice, you might want to use specialized libraries like QAT
        
        logger.warning("INT4 quantization using simplified approach")
        
        # Create a custom quantized model
        quantized_model = QuantizedModel(model, bits=4)
        
        # Calibrate quantization parameters
        quantized_model.calibrate(calibration_data)
        
        return quantized_model
    
    def evaluate_quantization_impact(
        self,
        original_model: nn.Module,
        quantized_model: nn.Module,
        test_data: np.ndarray,
        test_labels: np.ndarray,
    ) -> Dict[str, float]:
        """Evaluate the impact of quantization on model performance.
        
        Args:
            original_model: Original model
            quantized_model: Quantized model
            test_data: Test data
            test_labels: Test labels
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info("Evaluating quantization impact")
        
        # Get predictions from both models
        original_model.eval()
        quantized_model.eval()
        
        with torch.no_grad():
            test_tensor = torch.FloatTensor(test_data)
            
            # Original model predictions
            original_preds = original_model(test_tensor).numpy().flatten()
            original_preds_binary = (original_preds > 0.5).astype(int)
            
            # Quantized model predictions
            quantized_preds = quantized_model(test_tensor).numpy().flatten()
            quantized_preds_binary = (quantized_preds > 0.5).astype(int)
        
        # Calculate metrics
        original_accuracy = accuracy_score(test_labels, original_preds_binary)
        quantized_accuracy = accuracy_score(test_labels, quantized_preds_binary)
        
        # Calculate model sizes
        original_size = get_model_size(original_model)
        quantized_size = get_model_size(quantized_model)
        
        metrics = {
            'original_accuracy': original_accuracy,
            'quantized_accuracy': quantized_accuracy,
            'accuracy_drop': original_accuracy - quantized_accuracy,
            'original_size_mb': original_size,
            'quantized_size_mb': quantized_size,
            'compression_ratio': original_size / quantized_size,
            'size_reduction_percent': (1 - quantized_size / original_size) * 100,
        }
        
        logger.info(f"Quantization evaluation completed")
        logger.info(f"Accuracy drop: {metrics['accuracy_drop']:.4f}")
        logger.info(f"Compression ratio: {metrics['compression_ratio']:.2f}x")
        
        return metrics


class PruningManager:
    """Manage model pruning for edge deployment."""
    
    def __init__(self, config: DictConfig):
        """Initialize pruning manager.
        
        Args:
            config: Pruning configuration
        """
        self.config = config
        self.pruning_ratio = config.compression.pruning_ratio
        self.pruning_method = config.compression.pruning_method
        self.structured = config.compression.structured
    
    def prune_model(
        self,
        model: nn.Module,
        pruning_ratio: Optional[float] = None,
    ) -> nn.Module:
        """Prune model to reduce size and improve efficiency.
        
        Args:
            model: PyTorch model to prune
            pruning_ratio: Fraction of weights to prune
            
        Returns:
            Pruned model
        """
        if pruning_ratio is None:
            pruning_ratio = self.pruning_ratio
        
        logger.info(f"Pruning model with ratio: {pruning_ratio}")
        
        model.eval()
        
        if self.structured:
            pruned_model = self._structured_pruning(model, pruning_ratio)
        else:
            pruned_model = self._unstructured_pruning(model, pruning_ratio)
        
        logger.info("Model pruning completed")
        return pruned_model
    
    def _structured_pruning(self, model: nn.Module, pruning_ratio: float) -> nn.Module:
        """Apply structured pruning to model.
        
        Args:
            model: Model to prune
            pruning_ratio: Fraction of weights to prune
            
        Returns:
            Pruned model
        """
        # Create a copy of the model
        pruned_model = model
        
        # Apply structured pruning to linear layers
        for name, module in pruned_model.named_modules():
            if isinstance(module, nn.Linear):
                # Calculate number of channels to prune
                num_channels = module.out_features
                num_channels_to_prune = int(num_channels * pruning_ratio)
                
                if num_channels_to_prune > 0:
                    # Prune channels with smallest L2 norms
                    channel_norms = torch.norm(module.weight, dim=1)
                    _, indices_to_prune = torch.topk(channel_norms, num_channels_to_prune, largest=False)
                    
                    # Create mask for pruning
                    mask = torch.ones(num_channels, dtype=torch.bool)
                    mask[indices_to_prune] = False
                    
                    # Apply pruning
                    prune.custom_from_mask(module, name='weight', mask=mask)
        
        return pruned_model
    
    def _unstructured_pruning(self, model: nn.Module, pruning_ratio: float) -> nn.Module:
        """Apply unstructured pruning to model.
        
        Args:
            model: Model to prune
            pruning_ratio: Fraction of weights to prune
            
        Returns:
            Pruned model
        """
        # Create a copy of the model
        pruned_model = model
        
        # Apply unstructured pruning to all linear layers
        for name, module in pruned_model.named_modules():
            if isinstance(module, nn.Linear):
                prune.l1_unstructured(module, name='weight', amount=pruning_ratio)
        
        return pruned_model
    
    def evaluate_pruning_impact(
        self,
        original_model: nn.Module,
        pruned_model: nn.Module,
        test_data: np.ndarray,
        test_labels: np.ndarray,
    ) -> Dict[str, float]:
        """Evaluate the impact of pruning on model performance.
        
        Args:
            original_model: Original model
            pruned_model: Pruned model
            test_data: Test data
            test_labels: Test labels
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info("Evaluating pruning impact")
        
        # Get predictions from both models
        original_model.eval()
        pruned_model.eval()
        
        with torch.no_grad():
            test_tensor = torch.FloatTensor(test_data)
            
            # Original model predictions
            original_preds = original_model(test_tensor).numpy().flatten()
            original_preds_binary = (original_preds > 0.5).astype(int)
            
            # Pruned model predictions
            pruned_preds = pruned_model(test_tensor).numpy().flatten()
            pruned_preds_binary = (pruned_preds > 0.5).astype(int)
        
        # Calculate metrics
        original_accuracy = accuracy_score(test_labels, original_preds_binary)
        pruned_accuracy = accuracy_score(test_labels, pruned_preds_binary)
        
        # Calculate model sizes
        original_size = get_model_size(original_model)
        pruned_size = get_model_size(pruned_model)
        
        # Calculate sparsity
        original_sparsity = self._calculate_sparsity(original_model)
        pruned_sparsity = self._calculate_sparsity(pruned_model)
        
        metrics = {
            'original_accuracy': original_accuracy,
            'pruned_accuracy': pruned_accuracy,
            'accuracy_drop': original_accuracy - pruned_accuracy,
            'original_size_mb': original_size,
            'pruned_size_mb': pruned_size,
            'compression_ratio': original_size / pruned_size,
            'size_reduction_percent': (1 - pruned_size / original_size) * 100,
            'original_sparsity': original_sparsity,
            'pruned_sparsity': pruned_sparsity,
            'sparsity_increase': pruned_sparsity - original_sparsity,
        }
        
        logger.info(f"Pruning evaluation completed")
        logger.info(f"Accuracy drop: {metrics['accuracy_drop']:.4f}")
        logger.info(f"Compression ratio: {metrics['compression_ratio']:.2f}x")
        logger.info(f"Sparsity increase: {metrics['sparsity_increase']:.4f}")
        
        return metrics
    
    def _calculate_sparsity(self, model: nn.Module) -> float:
        """Calculate model sparsity.
        
        Args:
            model: Model to analyze
            
        Returns:
            Sparsity ratio
        """
        total_params = 0
        zero_params = 0
        
        for module in model.modules():
            if isinstance(module, nn.Linear):
                total_params += module.weight.numel()
                zero_params += (module.weight == 0).sum().item()
        
        return zero_params / total_params if total_params > 0 else 0


class DistillationManager:
    """Manage knowledge distillation for model compression."""
    
    def __init__(self, config: DictConfig):
        """Initialize distillation manager.
        
        Args:
            config: Distillation configuration
        """
        self.config = config
        self.temperature = config.compression.temperature
        self.alpha = config.compression.alpha
        self.student_hidden_dims = config.compression.student_hidden_dims
    
    def create_student_model(self, input_dim: int) -> nn.Module:
        """Create student model for distillation.
        
        Args:
            input_dim: Input dimension
            
        Returns:
            Student model
        """
        logger.info("Creating student model for distillation")
        
        # Create smaller student model
        student_model = nn.Sequential(
            nn.Linear(input_dim, self.student_hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.student_hidden_dims[0], self.student_hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.student_hidden_dims[1], 1),
            nn.Sigmoid(),
        )
        
        logger.info(f"Student model created with {sum(p.numel() for p in student_model.parameters())} parameters")
        return student_model
    
    def distill_model(
        self,
        teacher_model: nn.Module,
        student_model: nn.Module,
        train_data: np.ndarray,
        train_labels: np.ndarray,
        val_data: np.ndarray,
        val_labels: np.ndarray,
        epochs: int = 50,
        learning_rate: float = 0.001,
    ) -> nn.Module:
        """Distill knowledge from teacher to student model.
        
        Args:
            teacher_model: Teacher model
            student_model: Student model
            train_data: Training data
            train_labels: Training labels
            val_data: Validation data
            val_labels: Validation labels
            epochs: Number of training epochs
            learning_rate: Learning rate
            
        Returns:
            Trained student model
        """
        logger.info("Starting knowledge distillation")
        
        teacher_model.eval()
        student_model.train()
        
        # Setup optimizer
        optimizer = torch.optim.Adam(student_model.parameters(), lr=learning_rate)
        criterion = nn.BCELoss()
        
        # Convert data to tensors
        train_tensor = torch.FloatTensor(train_data)
        train_labels_tensor = torch.FloatTensor(train_labels.reshape(-1, 1))
        val_tensor = torch.FloatTensor(val_data)
        val_labels_tensor = torch.FloatTensor(val_labels.reshape(-1, 1))
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training phase
            student_model.train()
            train_loss = 0.0
            
            # Get teacher predictions
            with torch.no_grad():
                teacher_preds = teacher_model(train_tensor)
            
            # Student forward pass
            student_preds = student_model(train_tensor)
            
            # Calculate distillation loss
            distillation_loss = self._distillation_loss(
                student_preds, teacher_preds, train_labels_tensor
            )
            
            # Backward pass
            optimizer.zero_grad()
            distillation_loss.backward()
            optimizer.step()
            
            train_loss = distillation_loss.item()
            
            # Validation phase
            student_model.eval()
            with torch.no_grad():
                val_student_preds = student_model(val_tensor)
                val_teacher_preds = teacher_model(val_tensor)
                
                val_loss = self._distillation_loss(
                    val_student_preds, val_teacher_preds, val_labels_tensor
                ).item()
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= 10:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
        
        logger.info("Knowledge distillation completed")
        return student_model
    
    def _distillation_loss(
        self,
        student_outputs: torch.Tensor,
        teacher_outputs: torch.Tensor,
        true_labels: torch.Tensor,
    ) -> torch.Tensor:
        """Calculate knowledge distillation loss.
        
        Args:
            student_outputs: Student model outputs
            teacher_outputs: Teacher model outputs
            true_labels: True labels
            
        Returns:
            Distillation loss
        """
        # Task loss (binary cross-entropy)
        task_loss = nn.BCELoss()(student_outputs, true_labels)
        
        # Distillation loss (KL divergence)
        student_logits = torch.log(student_outputs / (1 - student_outputs + 1e-8))
        teacher_logits = torch.log(teacher_outputs / (1 - teacher_outputs + 1e-8))
        
        distillation_loss = nn.KLDivLoss(reduction='batchmean')(
            torch.log_softmax(student_logits / self.temperature, dim=1),
            torch.softmax(teacher_logits / self.temperature, dim=1)
        ) * (self.temperature ** 2)
        
        # Combined loss
        total_loss = self.alpha * distillation_loss + (1 - self.alpha) * task_loss
        
        return total_loss
    
    def evaluate_distillation_impact(
        self,
        teacher_model: nn.Module,
        student_model: nn.Module,
        test_data: np.ndarray,
        test_labels: np.ndarray,
    ) -> Dict[str, float]:
        """Evaluate the impact of distillation on model performance.
        
        Args:
            teacher_model: Teacher model
            student_model: Student model
            test_data: Test data
            test_labels: Test labels
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info("Evaluating distillation impact")
        
        # Get predictions from both models
        teacher_model.eval()
        student_model.eval()
        
        with torch.no_grad():
            test_tensor = torch.FloatTensor(test_data)
            
            # Teacher model predictions
            teacher_preds = teacher_model(test_tensor).numpy().flatten()
            teacher_preds_binary = (teacher_preds > 0.5).astype(int)
            
            # Student model predictions
            student_preds = student_model(test_tensor).numpy().flatten()
            student_preds_binary = (student_preds > 0.5).astype(int)
        
        # Calculate metrics
        teacher_accuracy = accuracy_score(test_labels, teacher_preds_binary)
        student_accuracy = accuracy_score(test_labels, student_preds_binary)
        
        # Calculate model sizes
        teacher_size = get_model_size(teacher_model)
        student_size = get_model_size(student_model)
        
        # Calculate parameter counts
        teacher_params = sum(p.numel() for p in teacher_model.parameters())
        student_params = sum(p.numel() for p in student_model.parameters())
        
        metrics = {
            'teacher_accuracy': teacher_accuracy,
            'student_accuracy': student_accuracy,
            'accuracy_drop': teacher_accuracy - student_accuracy,
            'teacher_size_mb': teacher_size,
            'student_size_mb': student_size,
            'compression_ratio': teacher_size / student_size,
            'size_reduction_percent': (1 - student_size / teacher_size) * 100,
            'teacher_params': teacher_params,
            'student_params': student_params,
            'param_reduction_percent': (1 - student_params / teacher_params) * 100,
        }
        
        logger.info(f"Distillation evaluation completed")
        logger.info(f"Accuracy drop: {metrics['accuracy_drop']:.4f}")
        logger.info(f"Compression ratio: {metrics['compression_ratio']:.2f}x")
        logger.info(f"Parameter reduction: {metrics['param_reduction_percent']:.1f}%")
        
        return metrics


class QuantizedModel(nn.Module):
    """Custom quantized model implementation."""
    
    def __init__(self, base_model: nn.Module, bits: int = 8):
        """Initialize quantized model.
        
        Args:
            base_model: Base model to quantize
            bits: Number of bits for quantization
        """
        super().__init__()
        self.base_model = base_model
        self.bits = bits
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.zero_point = nn.Parameter(torch.tensor(0.0))
        
        # Quantization range
        self.qmin = 0
        self.qmax = 2 ** bits - 1
    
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
    
    def calibrate(self, calibration_data: torch.Tensor):
        """Calibrate quantization parameters.
        
        Args:
            calibration_data: Data for calibration
        """
        with torch.no_grad():
            # Forward pass to collect statistics
            outputs = self.base_model(calibration_data)
            
            # Calculate scale and zero point
            min_val = outputs.min().item()
            max_val = outputs.max().item()
            
            scale = (max_val - min_val) / (2 ** self.bits - 1)
            zero_point = -min_val / scale
            
            self.scale.data = torch.tensor(scale)
            self.zero_point.data = torch.tensor(zero_point)
