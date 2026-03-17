#!/usr/bin/env python3
"""Test script for Industrial IoT Fault Detection system."""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import torch
from src.models import PyTorchFaultDetector, ModelFactory
from src.data import SensorDataSimulator, DataPreprocessor
from src.utils import setup_logging, set_deterministic_seed, get_device
from src.evaluation import ModelEvaluator


def test_basic_functionality():
    """Test basic system functionality."""
    print("Testing Industrial IoT Fault Detection System...")
    
    # Setup logging
    logger = setup_logging("INFO")
    
    # Set random seeds
    set_deterministic_seed(42)
    
    # Test data generation
    print("\n1. Testing data generation...")
    simulator = SensorDataSimulator(n_samples=100, fault_rate=0.2, seed=42)
    X, y = simulator.generate_sensor_data()
    print(f"   Generated {len(X)} samples with {y.sum()} faults")
    print(f"   Data shape: {X.shape}, Labels shape: {y.shape}")
    
    # Test data preprocessing
    print("\n2. Testing data preprocessing...")
    preprocessor = DataPreprocessor()
    X_scaled = preprocessor.fit_transform(X)
    print(f"   Scaled data shape: {X_scaled.shape}")
    print(f"   Scaled data range: [{X_scaled.min():.3f}, {X_scaled.max():.3f}]")
    
    # Test model creation
    print("\n3. Testing model creation...")
    model = ModelFactory.create_model(
        model_type="pytorch",
        input_dim=4,
        hidden_dims=[16, 8],
        dropout_rate=0.1,
    )
    print(f"   Model created: {type(model).__name__}")
    print(f"   Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Test model inference
    print("\n4. Testing model inference...")
    model.eval()
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X_scaled[:5])
        predictions = model.predict_proba(X_tensor)
        print(f"   Predictions shape: {predictions.shape}")
        print(f"   Sample predictions: {predictions[:3].flatten().tolist()}")
    
    # Test evaluation
    print("\n5. Testing model evaluation...")
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate_model(model, X_scaled, y, "Test Model")
    print(f"   Accuracy: {metrics['accuracy']:.3f}")
    print(f"   F1-Score: {metrics['f1']:.3f}")
    print(f"   AUC: {metrics['auc']:.3f}")
    
    # Test device detection
    print("\n6. Testing device detection...")
    device = get_device("auto")
    print(f"   Available device: {device}")
    
    print("\n✅ All tests passed successfully!")
    return True


def test_edge_optimization():
    """Test edge optimization features."""
    print("\nTesting edge optimization features...")
    
    # Create a simple model
    model = PyTorchFaultDetector(input_dim=4, hidden_dims=[16, 8])
    
    # Test quantization (simplified)
    print("\n1. Testing quantization...")
    quantized_model = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )
    print(f"   Quantized model created: {type(quantized_model).__name__}")
    
    # Test pruning (simplified)
    print("\n2. Testing pruning...")
    pruned_model = model
    for module in pruned_model.modules():
        if isinstance(module, torch.nn.Linear):
            torch.nn.utils.prune.l1_unstructured(module, name='weight', amount=0.2)
    print(f"   Pruned model created")
    
    print("✅ Edge optimization tests passed!")
    return True


def main():
    """Main test function."""
    try:
        # Test basic functionality
        test_basic_functionality()
        
        # Test edge optimization
        test_edge_optimization()
        
        print("\n🎉 All tests completed successfully!")
        print("\nSystem is ready for:")
        print("  - Training models: python scripts/train.py --config configs/baseline.yaml")
        print("  - Model compression: python scripts/compress.py --config configs/quantization.yaml")
        print("  - Interactive demo: streamlit run demo/app.py")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
