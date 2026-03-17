"""Evaluation metrics and performance analysis for Industrial IoT Fault Detection."""

import logging
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import cross_val_score
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..utils import setup_logging, get_model_size


logger = setup_logging(__name__)


class ModelEvaluator:
    """Comprehensive model evaluation for fault detection."""
    
    def __init__(self, threshold: float = 0.5):
        """Initialize model evaluator.
        
        Args:
            threshold: Classification threshold for binary predictions
        """
        self.threshold = threshold
        self.metrics_history = []
    
    def evaluate_model(
        self,
        model: Union[torch.nn.Module, Any],
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_name: str = "Model",
        device: Optional[str] = None,
    ) -> Dict[str, float]:
        """Evaluate model performance.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            model_name: Name of the model for logging
            device: Device to use for evaluation (PyTorch only)
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"Evaluating {model_name}")
        
        # Get predictions
        if isinstance(model, torch.nn.Module):
            y_pred_proba = self._get_pytorch_predictions(model, X_test, device)
        else:
            y_pred_proba = self._get_tensorflow_predictions(model, X_test)
        
        y_pred = (y_pred_proba > self.threshold).astype(int)
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Add model-specific metrics
        if isinstance(model, torch.nn.Module):
            metrics.update(self._calculate_pytorch_metrics(model))
        else:
            metrics.update(self._calculate_tensorflow_metrics(model))
        
        # Store metrics
        metrics['model_name'] = model_name
        self.metrics_history.append(metrics)
        
        logger.info(f"{model_name} evaluation completed")
        return metrics
    
    def _get_pytorch_predictions(
        self,
        model: torch.nn.Module,
        X_test: np.ndarray,
        device: Optional[str] = None,
    ) -> np.ndarray:
        """Get predictions from PyTorch model.
        
        Args:
            model: PyTorch model
            X_test: Test features
            device: Device to use
            
        Returns:
            Prediction probabilities
        """
        model.eval()
        with torch.no_grad():
            X_test_tensor = torch.FloatTensor(X_test)
            if device:
                X_test_tensor = X_test_tensor.to(device)
                model = model.to(device)
            
            if hasattr(model, 'predict_proba'):
                predictions = model.predict_proba(X_test_tensor)
            else:
                predictions = model(X_test_tensor)
            
            if device:
                predictions = predictions.cpu()
            
            return predictions.numpy().flatten()
    
    def _get_tensorflow_predictions(self, model: Any, X_test: np.ndarray) -> np.ndarray:
        """Get predictions from TensorFlow model.
        
        Args:
            model: TensorFlow model
            X_test: Test features
            
        Returns:
            Prediction probabilities
        """
        if hasattr(model, 'predict'):
            predictions = model.predict(X_test)
        else:
            predictions = model(X_test)
        
        return predictions.flatten()
    
    def _calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
    ) -> Dict[str, float]:
        """Calculate standard classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Prediction probabilities
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'auc': roc_auc_score(y_true, y_pred_proba),
        }
        
        # Calculate additional metrics
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        metrics.update({
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp),
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'false_positive_rate': fp / (fp + tn) if (fp + tn) > 0 else 0,
            'false_negative_rate': fn / (fn + tp) if (fn + tp) > 0 else 0,
        })
        
        return metrics
    
    def _calculate_pytorch_metrics(self, model: torch.nn.Module) -> Dict[str, float]:
        """Calculate PyTorch-specific metrics.
        
        Args:
            model: PyTorch model
            
        Returns:
            Dictionary of PyTorch-specific metrics
        """
        return {
            'model_size_mb': get_model_size(model),
            'num_parameters': sum(p.numel() for p in model.parameters()),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        }
    
    def _calculate_tensorflow_metrics(self, model: Any) -> Dict[str, float]:
        """Calculate TensorFlow-specific metrics.
        
        Args:
            model: TensorFlow model
            
        Returns:
            Dictionary of TensorFlow-specific metrics
        """
        return {
            'model_size_mb': get_model_size(model),
            'num_parameters': model.count_params() if hasattr(model, 'count_params') else 0,
        }
    
    def compare_models(self) -> pd.DataFrame:
        """Compare all evaluated models.
        
        Returns:
            DataFrame with model comparison
        """
        if not self.metrics_history:
            logger.warning("No models evaluated yet")
            return pd.DataFrame()
        
        df = pd.DataFrame(self.metrics_history)
        return df.set_index('model_name')
    
    def plot_roc_curves(self, models: Dict[str, Any], X_test: np.ndarray, y_test: np.ndarray) -> go.Figure:
        """Plot ROC curves for multiple models.
        
        Args:
            models: Dictionary of models
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Plotly figure with ROC curves
        """
        fig = go.Figure()
        
        for name, model in models.items():
            # Get predictions
            if isinstance(model, torch.nn.Module):
                y_pred_proba = self._get_pytorch_predictions(model, X_test)
            else:
                y_pred_proba = self._get_tensorflow_predictions(model, X_test)
            
            # Calculate ROC curve
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            auc = roc_auc_score(y_test, y_pred_proba)
            
            # Add ROC curve
            fig.add_trace(go.Scatter(
                x=fpr,
                y=tpr,
                mode='lines',
                name=f'{name} (AUC = {auc:.3f})',
                line=dict(width=2),
            ))
        
        # Add diagonal line
        fig.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(dash='dash', color='gray'),
        ))
        
        fig.update_layout(
            title='ROC Curves Comparison',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            width=600,
            height=500,
        )
        
        return fig
    
    def plot_precision_recall_curves(self, models: Dict[str, Any], X_test: np.ndarray, y_test: np.ndarray) -> go.Figure:
        """Plot precision-recall curves for multiple models.
        
        Args:
            models: Dictionary of models
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Plotly figure with precision-recall curves
        """
        fig = go.Figure()
        
        for name, model in models.items():
            # Get predictions
            if isinstance(model, torch.nn.Module):
                y_pred_proba = self._get_pytorch_predictions(model, X_test)
            else:
                y_pred_proba = self._get_tensorflow_predictions(model, X_test)
            
            # Calculate precision-recall curve
            precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
            
            # Add precision-recall curve
            fig.add_trace(go.Scatter(
                x=recall,
                y=precision,
                mode='lines',
                name=name,
                line=dict(width=2),
            ))
        
        fig.update_layout(
            title='Precision-Recall Curves',
            xaxis_title='Recall',
            yaxis_title='Precision',
            width=600,
            height=500,
        )
        
        return fig
    
    def plot_confusion_matrices(self, models: Dict[str, Any], X_test: np.ndarray, y_test: np.ndarray) -> go.Figure:
        """Plot confusion matrices for multiple models.
        
        Args:
            models: Dictionary of models
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Plotly figure with confusion matrices
        """
        n_models = len(models)
        cols = min(3, n_models)
        rows = (n_models + cols - 1) // cols
        
        fig = make_subplots(
            rows=rows,
            cols=cols,
            subplot_titles=list(models.keys()),
            specs=[[{"type": "heatmap"} for _ in range(cols)] for _ in range(rows)],
        )
        
        for i, (name, model) in enumerate(models.items()):
            row = (i // cols) + 1
            col = (i % cols) + 1
            
            # Get predictions
            if isinstance(model, torch.nn.Module):
                y_pred_proba = self._get_pytorch_predictions(model, X_test)
            else:
                y_pred_proba = self._get_tensorflow_predictions(model, X_test)
            
            y_pred = (y_pred_proba > self.threshold).astype(int)
            
            # Calculate confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            
            # Add heatmap
            fig.add_trace(
                go.Heatmap(
                    z=cm,
                    x=["Predicted Normal", "Predicted Fault"],
                    y=["Actual Normal", "Actual Fault"],
                    colorscale="Blues",
                    text=cm,
                    texttemplate="%{text}",
                    textfont={"size": 12},
                    showscale=False,
                ),
                row=row,
                col=col,
            )
        
        fig.update_layout(
            title='Confusion Matrices Comparison',
            height=200 * rows,
            width=200 * cols,
        )
        
        return fig


class EdgePerformanceEvaluator:
    """Evaluate edge deployment performance."""
    
    def __init__(self):
        """Initialize edge performance evaluator."""
        self.performance_history = []
    
    def evaluate_latency(
        self,
        model: Union[torch.nn.Module, Any],
        X_test: np.ndarray,
        num_runs: int = 100,
        device: Optional[str] = None,
    ) -> Dict[str, float]:
        """Evaluate model inference latency.
        
        Args:
            model: Trained model
            X_test: Test features
            num_runs: Number of inference runs
            device: Device to use for evaluation
            
        Returns:
            Dictionary of latency metrics
        """
        logger.info(f"Evaluating latency with {num_runs} runs")
        
        latencies = []
        
        for _ in range(num_runs):
            start_time = time.time()
            
            if isinstance(model, torch.nn.Module):
                self._pytorch_inference(model, X_test, device)
            else:
                self._tensorflow_inference(model, X_test)
            
            end_time = time.time()
            latencies.append((end_time - start_time) * 1000)  # Convert to ms
        
        # Calculate statistics
        latencies = np.array(latencies)
        
        metrics = {
            'latency_mean': float(np.mean(latencies)),
            'latency_std': float(np.std(latencies)),
            'latency_p50': float(np.percentile(latencies, 50)),
            'latency_p95': float(np.percentile(latencies, 95)),
            'latency_p99': float(np.percentile(latencies, 99)),
            'latency_min': float(np.min(latencies)),
            'latency_max': float(np.max(latencies)),
        }
        
        logger.info(f"Latency evaluation completed: {metrics['latency_mean']:.2f}ms mean")
        return metrics
    
    def _pytorch_inference(self, model: torch.nn.Module, X_test: np.ndarray, device: Optional[str] = None):
        """Run PyTorch inference."""
        model.eval()
        with torch.no_grad():
            X_test_tensor = torch.FloatTensor(X_test)
            if device:
                X_test_tensor = X_test_tensor.to(device)
                model = model.to(device)
            
            if hasattr(model, 'predict_proba'):
                _ = model.predict_proba(X_test_tensor)
            else:
                _ = model(X_test_tensor)
    
    def _tensorflow_inference(self, model: Any, X_test: np.ndarray):
        """Run TensorFlow inference."""
        if hasattr(model, 'predict'):
            _ = model.predict(X_test)
        else:
            _ = model(X_test)
    
    def evaluate_memory_usage(self, model: Union[torch.nn.Module, Any]) -> Dict[str, float]:
        """Evaluate model memory usage.
        
        Args:
            model: Trained model
            
        Returns:
            Dictionary of memory metrics
        """
        logger.info("Evaluating memory usage")
        
        if isinstance(model, torch.nn.Module):
            # PyTorch memory evaluation
            model_size = get_model_size(model)
            num_parameters = sum(p.numel() for p in model.parameters())
            
            metrics = {
                'model_size_mb': model_size,
                'num_parameters': num_parameters,
                'memory_per_parameter_bytes': (model_size * 1024 * 1024) / num_parameters if num_parameters > 0 else 0,
            }
        else:
            # TensorFlow memory evaluation
            model_size = get_model_size(model)
            num_parameters = model.count_params() if hasattr(model, 'count_params') else 0
            
            metrics = {
                'model_size_mb': model_size,
                'num_parameters': num_parameters,
                'memory_per_parameter_bytes': (model_size * 1024 * 1024) / num_parameters if num_parameters > 0 else 0,
            }
        
        logger.info(f"Memory evaluation completed: {metrics['model_size_mb']:.2f}MB")
        return metrics
    
    def evaluate_throughput(
        self,
        model: Union[torch.nn.Module, Any],
        X_test: np.ndarray,
        duration_seconds: int = 10,
        device: Optional[str] = None,
    ) -> Dict[str, float]:
        """Evaluate model throughput.
        
        Args:
            model: Trained model
            X_test: Test features
            duration_seconds: Duration of throughput test
            device: Device to use for evaluation
            
        Returns:
            Dictionary of throughput metrics
        """
        logger.info(f"Evaluating throughput for {duration_seconds} seconds")
        
        start_time = time.time()
        num_inferences = 0
        
        while time.time() - start_time < duration_seconds:
            if isinstance(model, torch.nn.Module):
                self._pytorch_inference(model, X_test, device)
            else:
                self._tensorflow_inference(model, X_test)
            
            num_inferences += 1
        
        actual_duration = time.time() - start_time
        throughput = num_inferences / actual_duration
        
        metrics = {
            'throughput_inferences_per_second': throughput,
            'throughput_samples_per_second': throughput * len(X_test),
            'total_inferences': num_inferences,
            'actual_duration_seconds': actual_duration,
        }
        
        logger.info(f"Throughput evaluation completed: {throughput:.2f} inferences/sec")
        return metrics
    
    def plot_performance_comparison(self, models: Dict[str, Any], X_test: np.ndarray) -> go.Figure:
        """Plot performance comparison for multiple models.
        
        Args:
            models: Dictionary of models
            X_test: Test features
            
        Returns:
            Plotly figure with performance comparison
        """
        model_names = []
        latencies = []
        model_sizes = []
        throughputs = []
        
        for name, model in models.items():
            model_names.append(name)
            
            # Evaluate latency
            latency_metrics = self.evaluate_latency(model, X_test)
            latencies.append(latency_metrics['latency_mean'])
            
            # Evaluate memory
            memory_metrics = self.evaluate_memory_usage(model)
            model_sizes.append(memory_metrics['model_size_mb'])
            
            # Evaluate throughput
            throughput_metrics = self.evaluate_throughput(model, X_test)
            throughputs.append(throughput_metrics['throughput_inferences_per_second'])
        
        # Create subplots
        fig = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=["Latency (ms)", "Model Size (MB)", "Throughput (inf/sec)"],
        )
        
        # Latency bar chart
        fig.add_trace(
            go.Bar(x=model_names, y=latencies, name="Latency", marker_color="blue"),
            row=1, col=1,
        )
        
        # Model size bar chart
        fig.add_trace(
            go.Bar(x=model_names, y=model_sizes, name="Model Size", marker_color="green"),
            row=1, col=2,
        )
        
        # Throughput bar chart
        fig.add_trace(
            go.Bar(x=model_names, y=throughputs, name="Throughput", marker_color="red"),
            row=1, col=3,
        )
        
        fig.update_layout(
            title="Edge Performance Comparison",
            height=400,
            showlegend=False,
        )
        
        return fig


def create_evaluation_report(
    models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_path: str,
) -> None:
    """Create comprehensive evaluation report.
    
    Args:
        models: Dictionary of models to evaluate
        X_test: Test features
        y_test: Test labels
        output_path: Path to save the report
    """
    logger.info("Creating evaluation report")
    
    # Initialize evaluators
    model_evaluator = ModelEvaluator()
    edge_evaluator = EdgePerformanceEvaluator()
    
    # Evaluate all models
    for name, model in models.items():
        model_evaluator.evaluate_model(model, X_test, y_test, name)
    
    # Create comparison DataFrame
    comparison_df = model_evaluator.compare_models()
    
    # Save results
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save comparison table
    comparison_df.to_csv(output_path / "model_comparison.csv")
    
    # Save detailed metrics
    with open(output_path / "detailed_metrics.json", 'w') as f:
        import json
        json.dump(model_evaluator.metrics_history, f, indent=2)
    
    logger.info(f"Evaluation report saved to {output_path}")
