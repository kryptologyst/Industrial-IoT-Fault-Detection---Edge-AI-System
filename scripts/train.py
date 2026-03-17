#!/usr/bin/env python3
"""Training script for Industrial IoT Fault Detection models."""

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
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
import matplotlib.pyplot as plt
import seaborn as sns
from omegaconf import DictConfig, OmegaConf

from src.models import ModelFactory, PyTorchFaultDetector, TensorFlowFaultDetector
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
        description="Train Industrial IoT Fault Detection model"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/baseline.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/",
        help="Output directory for models and results",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device to use for training",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    return parser


def prepare_data(config: DictConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare training and test data.
    
    Args:
        config: Configuration object
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    logger = logging.getLogger(__name__)
    
    # Generate synthetic sensor data
    simulator = SensorDataSimulator(
        n_samples=config.data.n_samples,
        fault_rate=config.data.fault_rate,
        noise_level=config.data.noise_level,
        seed=config.data.random_seed,
    )
    
    X, y = simulator.generate_sensor_data()
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.data.test_size,
        random_state=config.data.random_seed,
        stratify=y,
    )
    
    logger.info(f"Training samples: {len(X_train)}")
    logger.info(f"Test samples: {len(X_test)}")
    logger.info(f"Fault rate in training: {y_train.mean():.3f}")
    logger.info(f"Fault rate in test: {y_test.mean():.3f}")
    
    return X_train, X_test, y_train, y_test


def train_pytorch_model(
    model: PyTorchFaultDetector,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: DictConfig,
    device: str,
) -> PyTorchFaultDetector:
    """Train PyTorch model.
    
    Args:
        model: PyTorch model to train
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        config: Configuration object
        device: Device to use for training
        
    Returns:
        Trained model
    """
    logger = logging.getLogger(__name__)
    
    # Move model to device
    model = model.to(device)
    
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
    
    # Setup optimizer and loss
    optimizer = optim.Adam(model.parameters(), lr=config.training.learning_rate)
    criterion = nn.BCELoss()
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(config.training.epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        logger.info(
            f"Epoch {epoch+1}/{config.training.epochs}: "
            f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}"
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
    
    return model


def train_tensorflow_model(
    model: TensorFlowFaultDetector,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: DictConfig,
) -> TensorFlowFaultDetector:
    """Train TensorFlow model.
    
    Args:
        model: TensorFlow model to train
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        config: Configuration object
        
    Returns:
        Trained model
    """
    logger = logging.getLogger(__name__)
    
    # Compile model
    model.compile(
        optimizer=config.training.optimizer,
        loss=config.training.loss_function,
        metrics=['accuracy'],
    )
    
    # Setup callbacks
    callbacks = []
    
    if config.training.early_stopping.enabled:
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor=config.training.early_stopping.monitor,
            patience=config.training.early_stopping.patience,
            restore_best_weights=config.training.early_stopping.restore_best_weights,
        )
        callbacks.append(early_stopping)
    
    # Train model
    history = model.fit(
        X_train, y_train,
        epochs=config.training.epochs,
        batch_size=config.training.batch_size,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1,
    )
    
    return model


def evaluate_model(
    model: Union[PyTorchFaultDetector, TensorFlowFaultDetector],
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: DictConfig,
    device: Optional[str] = None,
) -> Dict[str, float]:
    """Evaluate model performance.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        config: Configuration object
        device: Device to use for evaluation (PyTorch only)
        
    Returns:
        Dictionary of evaluation metrics
    """
    logger = logging.getLogger(__name__)
    
    # Get predictions
    if isinstance(model, PyTorchFaultDetector):
        model.eval()
        with torch.no_grad():
            X_test_tensor = torch.FloatTensor(X_test).to(device)
            y_pred_proba = model.predict_proba(X_test_tensor).cpu().numpy().flatten()
    else:
        y_pred_proba = model.predict(X_test).flatten()
    
    y_pred = (y_pred_proba > config.evaluation.threshold).astype(int)
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'auc': roc_auc_score(y_test, y_pred_proba),
    }
    
    # Log metrics
    for metric, value in metrics.items():
        logger.info(f"{metric.capitalize()}: {value:.4f}")
    
    return metrics


def save_results(
    metrics: Dict[str, float],
    model: Union[PyTorchFaultDetector, TensorFlowFaultDetector],
    config: DictConfig,
    output_dir: Path,
) -> None:
    """Save training results and model.
    
    Args:
        metrics: Evaluation metrics
        model: Trained model
        config: Configuration object
        output_dir: Output directory
    """
    logger = logging.getLogger(__name__)
    
    # Ensure output directory exists
    ensure_dir(output_dir)
    
    # Save metrics
    metrics_file = output_dir / "metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Save model
    model_file = output_dir / "model.pth" if isinstance(model, PyTorchFaultDetector) else output_dir / "model.h5"
    
    if isinstance(model, PyTorchFaultDetector):
        torch.save(model.state_dict(), model_file)
    else:
        model.save(model_file)
    
    # Save configuration
    config_file = output_dir / "config.yaml"
    OmegaConf.save(config, config_file)
    
    logger.info(f"Results saved to {output_dir}")
    logger.info(f"Model size: {get_model_size(model):.2f} MB")


def main():
    """Main training function."""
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
    
    # Prepare data
    with PerformanceTimer("Data preparation"):
        X_train, X_test, y_train, y_test = prepare_data(config)
    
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
    
    # Create model
    model = ModelFactory.create_model(
        model_type=config.model.type,
        input_dim=config.model.input_dim,
        hidden_dims=config.model.hidden_dims,
        dropout_rate=config.model.dropout_rate,
        activation=config.model.activation,
    )
    
    logger.info(f"Created {config.model.type} model")
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    
    # Train model
    with PerformanceTimer("Model training"):
        if isinstance(model, PyTorchFaultDetector):
            model = train_pytorch_model(
                model, X_train_split, y_train_split, X_val_split, y_val_split, config, device
            )
        else:
            model = train_tensorflow_model(
                model, X_train_split, y_train_split, X_val_split, y_val_split, config
            )
    
    # Evaluate model
    with PerformanceTimer("Model evaluation"):
        metrics = evaluate_model(model, X_test, y_test, config, device)
    
    # Save results
    output_dir = Path(args.output_dir)
    save_results(metrics, model, config, output_dir)
    
    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main()
