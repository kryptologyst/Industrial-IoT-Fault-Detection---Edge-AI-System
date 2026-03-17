#!/usr/bin/env python3
"""Model compression script for Industrial IoT Fault Detection."""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score
from omegaconf import DictConfig, OmegaConf

from src.models import (
    ModelFactory,
    PyTorchFaultDetector,
    QuantizedFaultDetector,
    PrunedFaultDetector,
    DistilledFaultDetector,
)
from src.data import SensorDataSimulator, DataPreprocessor
from src.utils import (
    setup_logging,
    set_deterministic_seed,
    get_device,
    load_config,
    ensure_dir,
    PerformanceTimer,
    get_model_size,
)


def setup_argparse() -> argparse.ArgumentParser:
    """Set up command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Compress Industrial IoT Fault Detection model"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/quantization.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        required=True,
        help="Path to base model file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/compressed/",
        help="Output directory for compressed models",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device to use for compression",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    return parser


def load_base_model(model_path: str, config: DictConfig, device: str) -> PyTorchFaultDetector:
    """Load base model for compression.
    
    Args:
        model_path: Path to base model file
        config: Configuration object
        device: Device to load model on
        
    Returns:
        Loaded base model
    """
    logger = logging.getLogger(__name__)
    
    # Create base model
    base_model = ModelFactory.create_model(
        model_type=config.model.type,
        input_dim=config.model.input_dim,
        hidden_dims=config.model.hidden_dims,
        dropout_rate=config.model.dropout_rate,
        activation=config.model.activation,
    )
    
    # Load weights
    if model_path.endswith('.pth'):
        state_dict = torch.load(model_path, map_location=device)
        base_model.load_state_dict(state_dict)
    else:
        raise ValueError(f"Unsupported model format: {model_path}")
    
    base_model = base_model.to(device)
    base_model.eval()
    
    logger.info(f"Loaded base model from {model_path}")
    logger.info(f"Base model size: {get_model_size(base_model):.2f} MB")
    
    return base_model


def apply_quantization(
    base_model: PyTorchFaultDetector,
    X_calibration: np.ndarray,
    config: DictConfig,
    device: str,
) -> QuantizedFaultDetector:
    """Apply quantization to model.
    
    Args:
        base_model: Base model to quantize
        X_calibration: Calibration data for quantization
        config: Configuration object
        device: Device to use
        
    Returns:
        Quantized model
    """
    logger = logging.getLogger(__name__)
    
    # Create quantized model
    quantized_model = QuantizedFaultDetector(
        base_model=base_model,
        quantization_bits=config.compression.quantization_bits,
    )
    
    # Calibrate quantization parameters
    logger.info("Calibrating quantization parameters...")
    
    with torch.no_grad():
        X_calibration_tensor = torch.FloatTensor(X_calibration).to(device)
        
        # Forward pass to collect statistics
        outputs = base_model(X_calibration_tensor)
        
        # Calculate scale and zero point
        min_val = outputs.min().item()
        max_val = outputs.max().item()
        
        scale = (max_val - min_val) / (2 ** config.compression.quantization_bits - 1)
        zero_point = -min_val / scale
        
        quantized_model.scale.data = torch.tensor(scale)
        quantized_model.zero_point.data = torch.tensor(zero_point)
    
    logger.info(f"Quantization calibrated: scale={scale:.4f}, zero_point={zero_point:.4f}")
    
    return quantized_model


def apply_pruning(
    base_model: PyTorchFaultDetector,
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: DictConfig,
    device: str,
) -> PrunedFaultDetector:
    """Apply pruning to model.
    
    Args:
        base_model: Base model to prune
        X_train: Training data
        y_train: Training labels
        config: Configuration object
        device: Device to use
        
    Returns:
        Pruned model
    """
    logger = logging.getLogger(__name__)
    
    # Create pruned model
    pruned_model = PrunedFaultDetector(
        base_model=base_model,
        pruning_ratio=config.compression.pruning_ratio,
    )
    
    # Fine-tune pruned model
    logger.info("Fine-tuning pruned model...")
    
    # Create data loader
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.FloatTensor(y_train.reshape(-1, 1))
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
    )
    
    # Setup optimizer and loss
    optimizer = optim.Adam(pruned_model.parameters(), lr=config.training.learning_rate)
    criterion = nn.BCELoss()
    
    # Fine-tuning loop
    for epoch in range(config.training.epochs):
        pruned_model.train()
        train_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = pruned_model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        if (epoch + 1) % 10 == 0:
            logger.info(f"Fine-tuning epoch {epoch+1}: Loss = {train_loss:.4f}")
    
    return pruned_model


def apply_distillation(
    base_model: PyTorchFaultDetector,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: DictConfig,
    device: str,
) -> DistilledFaultDetector:
    """Apply knowledge distillation to model.
    
    Args:
        base_model: Teacher model
        X_train: Training data
        y_train: Training labels
        X_val: Validation data
        y_val: Validation labels
        config: Configuration object
        device: Device to use
        
    Returns:
        Distilled student model
    """
    logger = logging.getLogger(__name__)
    
    # Create student model
    student_model = DistilledFaultDetector(
        input_dim=config.model.input_dim,
        hidden_dims=config.model.hidden_dims,  # Smaller than teacher
        dropout_rate=config.model.dropout_rate,
        temperature=config.compression.temperature,
    )
    
    student_model = student_model.to(device)
    
    # Create data loaders
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.FloatTensor(y_train.reshape(-1, 1))
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val),
        torch.FloatTensor(y_val.reshape(-1, 1))
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
    )
    
    # Setup optimizer
    optimizer = optim.Adam(student_model.parameters(), lr=config.training.learning_rate)
    
    # Distillation training loop
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(config.training.epochs):
        # Training phase
        student_model.train()
        base_model.eval()
        train_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            # Get teacher predictions
            with torch.no_grad():
                teacher_outputs = base_model(batch_X)
            
            # Get student predictions
            student_outputs = student_model(batch_X)
            
            # Calculate distillation loss
            loss = student_model.distillation_loss(
                student_outputs, teacher_outputs, batch_y,
                alpha=config.compression.alpha
            )
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation phase
        student_model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                
                teacher_outputs = base_model(batch_X)
                student_outputs = student_model(batch_X)
                
                loss = student_model.distillation_loss(
                    student_outputs, teacher_outputs, batch_y,
                    alpha=config.compression.alpha
                )
                val_loss += loss.item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        logger.info(
            f"Distillation epoch {epoch+1}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}"
        )
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= config.training.early_stopping.patience:
            logger.info(f"Early stopping at epoch {epoch+1}")
            break
    
    return student_model


def evaluate_compressed_model(
    model: Union[QuantizedFaultDetector, PrunedFaultDetector, DistilledFaultDetector],
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: DictConfig,
    device: str,
) -> Dict[str, float]:
    """Evaluate compressed model performance.
    
    Args:
        model: Compressed model
        X_test: Test features
        y_test: Test labels
        config: Configuration object
        device: Device to use
        
    Returns:
        Dictionary of evaluation metrics
    """
    logger = logging.getLogger(__name__)
    
    # Get predictions
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.FloatTensor(X_test).to(device)
        y_pred_proba = model.predict_proba(X_test_tensor).cpu().numpy().flatten()
    
    y_pred = (y_pred_proba > config.evaluation.threshold).astype(int)
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred, zero_division=0),
    }
    
    # Calculate compression ratio
    original_size = get_model_size(model.base_model if hasattr(model, 'base_model') else model)
    compressed_size = get_model_size(model)
    compression_ratio = original_size / compressed_size
    
    metrics['compression_ratio'] = compression_ratio
    metrics['model_size_mb'] = compressed_size
    
    # Log metrics
    for metric, value in metrics.items():
        logger.info(f"{metric.capitalize()}: {value:.4f}")
    
    return metrics


def save_compressed_model(
    model: Union[QuantizedFaultDetector, PrunedFaultDetector, DistilledFaultDetector],
    metrics: Dict[str, float],
    config: DictConfig,
    output_dir: Path,
) -> None:
    """Save compressed model and results.
    
    Args:
        model: Compressed model
        metrics: Evaluation metrics
        config: Configuration object
        output_dir: Output directory
    """
    logger = logging.getLogger(__name__)
    
    # Ensure output directory exists
    ensure_dir(output_dir)
    
    # Save model
    model_file = output_dir / "compressed_model.pth"
    torch.save(model.state_dict(), model_file)
    
    # Save metrics
    metrics_file = output_dir / "compression_metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Save configuration
    config_file = output_dir / "compression_config.yaml"
    OmegaConf.save(config, config_file)
    
    logger.info(f"Compressed model saved to {output_dir}")
    logger.info(f"Compressed model size: {metrics['model_size_mb']:.2f} MB")
    logger.info(f"Compression ratio: {metrics['compression_ratio']:.2f}x")


def main():
    """Main compression function."""
    # Parse arguments
    parser = setup_argparse()
    args = parser.parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    logger = setup_logging(log_level)
    
    # Load configuration
    config = load_config(args.config)
    
    # Set random seeds
    set_deterministic_seed(config.data.random_seed)
    
    # Get device
    device = get_device(args.device)
    logger.info(f"Using device: {device}")
    
    # Load base model
    base_model = load_base_model(args.base_model, config, device)
    
    # Prepare data
    with PerformanceTimer("Data preparation"):
        simulator = SensorDataSimulator(
            n_samples=config.data.n_samples,
            fault_rate=config.data.fault_rate,
            noise_level=config.data.noise_level,
            seed=config.data.random_seed,
        )
        X, y = simulator.generate_sensor_data()
        
        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=config.data.test_size,
            random_state=config.data.random_seed,
            stratify=y,
        )
        
        # Preprocess data
        if config.data.preprocessing.normalize:
            preprocessor = DataPreprocessor()
            X_train = preprocessor.fit_transform(X_train)
            X_test = preprocessor.transform(X_test)
        
        # Split training data for validation
        X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
            X_train, y_train,
            test_size=config.training.validation_split,
            random_state=config.data.random_seed,
            stratify=y_train,
        )
    
    # Apply compression
    compression_type = config.compression.type.lower()
    
    with PerformanceTimer(f"Model compression ({compression_type})"):
        if compression_type == "quantization":
            # Use subset of training data for calibration
            n_calibration = min(config.compression.calibration_samples, len(X_train_split))
            X_calibration = X_train_split[:n_calibration]
            
            compressed_model = apply_quantization(
                base_model, X_calibration, config, device
            )
            
        elif compression_type == "pruning":
            compressed_model = apply_pruning(
                base_model, X_train_split, y_train_split, config, device
            )
            
        elif compression_type == "distillation":
            compressed_model = apply_distillation(
                base_model, X_train_split, y_train_split, X_val_split, y_val_split, config, device
            )
            
        else:
            raise ValueError(f"Unsupported compression type: {compression_type}")
    
    # Evaluate compressed model
    with PerformanceTimer("Compressed model evaluation"):
        metrics = evaluate_compressed_model(
            compressed_model, X_test, y_test, config, device
        )
    
    # Save results
    output_dir = Path(args.output_dir)
    save_compressed_model(compressed_model, metrics, config, output_dir)
    
    logger.info("Model compression completed successfully!")


if __name__ == "__main__":
    main()
