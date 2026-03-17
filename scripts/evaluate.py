#!/usr/bin/env python3
"""Comprehensive evaluation script for Industrial IoT Fault Detection models."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from omegaconf import DictConfig, OmegaConf

from src.models import ModelFactory, PyTorchFaultDetector
from src.data import SensorDataSimulator, DataPreprocessor
from src.evaluation import ModelEvaluator, EdgePerformanceEvaluator, create_evaluation_report
from src.compression import QuantizationManager, PruningManager, DistillationManager
from src.utils import (
    setup_logging,
    set_deterministic_seed,
    get_device,
    load_config,
    ensure_dir,
    PerformanceTimer,
)


def setup_argparse() -> argparse.ArgumentParser:
    """Set up command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Comprehensive evaluation of Industrial IoT Fault Detection models"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/baseline.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["baseline", "quantized", "pruned"],
        help="Models to evaluate",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluation_results/",
        help="Output directory for results",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device to use for evaluation",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    return parser


def load_or_create_models(
    models: List[str],
    config: DictConfig,
    device: str,
) -> Dict[str, PyTorchFaultDetector]:
    """Load existing models or create new ones for evaluation.
    
    Args:
        models: List of model names to load/create
        config: Configuration object
        device: Device to use
        
    Returns:
        Dictionary of loaded/created models
    """
    logger = logging.getLogger(__name__)
    loaded_models = {}
    
    for model_name in models:
        model_path = Path(f"models/{model_name}_model.pth")
        
        if model_path.exists():
            logger.info(f"Loading existing model: {model_name}")
            model = ModelFactory.create_model(
                model_type=config.model.type,
                input_dim=config.model.input_dim,
                hidden_dims=config.model.hidden_dims,
                dropout_rate=config.model.dropout_rate,
                activation=config.model.activation,
            )
            model.load_state_dict(torch.load(model_path, map_location=device))
            model = model.to(device)
            loaded_models[model_name] = model
        else:
            logger.warning(f"Model not found: {model_path}, skipping {model_name}")
    
    return loaded_models


def create_compressed_models(
    base_model: PyTorchFaultDetector,
    config: DictConfig,
    device: str,
) -> Dict[str, PyTorchFaultDetector]:
    """Create compressed models from base model.
    
    Args:
        base_model: Base model to compress
        config: Configuration object
        device: Device to use
        
    Returns:
        Dictionary of compressed models
    """
    logger = logging.getLogger(__name__)
    compressed_models = {}
    
    # Create quantized model
    if "quantized" in config:
        logger.info("Creating quantized model")
        quant_config = OmegaConf.load("configs/quantization.yaml")
        quant_manager = QuantizationManager(quant_config)
        
        # Generate calibration data
        simulator = SensorDataSimulator(n_samples=100, seed=42)
        calib_data, _ = simulator.generate_sensor_data()
        preprocessor = DataPreprocessor()
        calib_data_scaled = preprocessor.fit_transform(calib_data)
        
        quantized_model = quant_manager.quantize_model(
            base_model, calib_data_scaled, device
        )
        compressed_models["quantized"] = quantized_model
    
    # Create pruned model
    if "pruned" in config:
        logger.info("Creating pruned model")
        prune_config = OmegaConf.load("configs/pruning.yaml")
        prune_manager = PruningManager(prune_config)
        
        pruned_model = prune_manager.prune_model(base_model)
        compressed_models["pruned"] = pruned_model
    
    return compressed_models


def run_comprehensive_evaluation(
    models: Dict[str, PyTorchFaultDetector],
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: DictConfig,
    device: str,
) -> Dict[str, Any]:
    """Run comprehensive evaluation on all models.
    
    Args:
        models: Dictionary of models to evaluate
        X_test: Test features
        y_test: Test labels
        config: Configuration object
        device: Device to use
        
    Returns:
        Dictionary of evaluation results
    """
    logger = logging.getLogger(__name__)
    results = {}
    
    # Initialize evaluators
    model_evaluator = ModelEvaluator()
    edge_evaluator = EdgePerformanceEvaluator()
    
    for model_name, model in models.items():
        logger.info(f"Evaluating {model_name} model")
        
        # Model quality evaluation
        quality_metrics = model_evaluator.evaluate_model(
            model, X_test, y_test, model_name, device
        )
        
        # Edge performance evaluation
        latency_metrics = edge_evaluator.evaluate_latency(model, X_test, device=device)
        memory_metrics = edge_evaluator.evaluate_memory_usage(model)
        throughput_metrics = edge_evaluator.evaluate_throughput(model, X_test, device=device)
        
        # Combine results
        results[model_name] = {
            "quality": quality_metrics,
            "latency": latency_metrics,
            "memory": memory_metrics,
            "throughput": throughput_metrics,
        }
        
        logger.info(f"{model_name} evaluation completed")
    
    return results


def create_performance_leaderboard(
    results: Dict[str, Any],
    output_dir: Path,
) -> pd.DataFrame:
    """Create performance leaderboard.
    
    Args:
        results: Evaluation results
        output_dir: Output directory
        
    Returns:
        Performance leaderboard DataFrame
    """
    logger = logging.getLogger(__name__)
    
    # Extract key metrics
    leaderboard_data = []
    
    for model_name, model_results in results.items():
        quality = model_results["quality"]
        latency = model_results["latency"]
        memory = model_results["memory"]
        throughput = model_results["throughput"]
        
        leaderboard_data.append({
            "Model": model_name,
            "Accuracy": quality["accuracy"],
            "F1-Score": quality["f1"],
            "AUC": quality["auc"],
            "Latency (ms)": latency["latency_mean"],
            "Latency P95 (ms)": latency["latency_p95"],
            "Model Size (MB)": memory["model_size_mb"],
            "Throughput (inf/sec)": throughput["throughput_inferences_per_second"],
            "Parameters": quality.get("num_parameters", 0),
        })
    
    # Create DataFrame
    leaderboard_df = pd.DataFrame(leaderboard_data)
    
    # Sort by accuracy (descending)
    leaderboard_df = leaderboard_df.sort_values("Accuracy", ascending=False)
    
    # Save leaderboard
    leaderboard_path = output_dir / "performance_leaderboard.csv"
    leaderboard_df.to_csv(leaderboard_path, index=False)
    
    logger.info(f"Performance leaderboard saved to {leaderboard_path}")
    
    return leaderboard_df


def create_evaluation_plots(
    models: Dict[str, PyTorchFaultDetector],
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path,
) -> None:
    """Create evaluation plots.
    
    Args:
        models: Dictionary of models
        X_test: Test features
        y_test: Test labels
        output_dir: Output directory
    """
    logger = logging.getLogger(__name__)
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Create plots directory
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    
    # ROC curves
    roc_fig = evaluator.plot_roc_curves(models, X_test, y_test)
    roc_fig.write_html(plots_dir / "roc_curves.html")
    roc_fig.write_image(plots_dir / "roc_curves.png")
    
    # Precision-recall curves
    pr_fig = evaluator.plot_precision_recall_curves(models, X_test, y_test)
    pr_fig.write_html(plots_dir / "precision_recall_curves.html")
    pr_fig.write_image(plots_dir / "precision_recall_curves.png")
    
    # Confusion matrices
    cm_fig = evaluator.plot_confusion_matrices(models, X_test, y_test)
    cm_fig.write_html(plots_dir / "confusion_matrices.html")
    cm_fig.write_image(plots_dir / "confusion_matrices.png")
    
    # Performance comparison
    edge_evaluator = EdgePerformanceEvaluator()
    perf_fig = edge_evaluator.plot_performance_comparison(models, X_test)
    perf_fig.write_html(plots_dir / "performance_comparison.html")
    perf_fig.write_image(plots_dir / "performance_comparison.png")
    
    logger.info(f"Evaluation plots saved to {plots_dir}")


def main():
    """Main evaluation function."""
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
        simulator = SensorDataSimulator(
            n_samples=config.data.n_samples,
            fault_rate=config.data.fault_rate,
            noise_level=config.data.noise_level,
            seed=config.data.random_seed,
        )
        X, y = simulator.generate_sensor_data()
        
        # Split data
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
    
    # Load or create models
    with PerformanceTimer("Model loading"):
        models = load_or_create_models(args.models, config, device)
        
        # If no models loaded, create a baseline model
        if not models:
            logger.info("No models found, creating baseline model")
            baseline_model = ModelFactory.create_model(
                model_type=config.model.type,
                input_dim=config.model.input_dim,
                hidden_dims=config.model.hidden_dims,
                dropout_rate=config.model.dropout_rate,
                activation=config.model.activation,
            )
            baseline_model = baseline_model.to(device)
            models["baseline"] = baseline_model
        
        # Create compressed models if requested
        if "baseline" in models and len(args.models) > 1:
            compressed_models = create_compressed_models(
                models["baseline"], config, device
            )
            models.update(compressed_models)
    
    # Run comprehensive evaluation
    with PerformanceTimer("Model evaluation"):
        results = run_comprehensive_evaluation(models, X_test, y_test, config, device)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    
    # Save results
    results_path = output_dir / "evaluation_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Create performance leaderboard
    leaderboard_df = create_performance_leaderboard(results, output_dir)
    
    # Create evaluation plots
    create_evaluation_plots(models, X_test, y_test, output_dir)
    
    # Print summary
    logger.info("Evaluation completed successfully!")
    logger.info(f"Results saved to {output_dir}")
    
    print("\n" + "="*60)
    print("PERFORMANCE LEADERBOARD")
    print("="*60)
    print(leaderboard_df.to_string(index=False))
    print("="*60)
    
    # Print key insights
    best_model = leaderboard_df.iloc[0]
    print(f"\nBest Model: {best_model['Model']}")
    print(f"Accuracy: {best_model['Accuracy']:.3f}")
    print(f"Latency: {best_model['Latency (ms)']:.2f}ms")
    print(f"Model Size: {best_model['Model Size (MB)']:.2f}MB")
    print(f"Throughput: {best_model['Throughput (inf/sec)']:.1f} inf/sec")


if __name__ == "__main__":
    main()
