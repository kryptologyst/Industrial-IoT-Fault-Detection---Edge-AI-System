#!/usr/bin/env python3
"""Simple test script for Industrial IoT Fault Detection system."""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_imports():
    """Test basic imports."""
    print("Testing basic imports...")
    
    try:
        import numpy as np
        print("✅ NumPy imported successfully")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False
    
    try:
        import torch
        print("✅ PyTorch imported successfully")
    except ImportError as e:
        print(f"❌ PyTorch import failed: {e}")
        return False
    
    try:
        from src.models import PyTorchFaultDetector
        print("✅ Model classes imported successfully")
    except ImportError as e:
        print(f"❌ Model import failed: {e}")
        return False
    
    try:
        from src.data import SensorDataSimulator
        print("✅ Data classes imported successfully")
    except ImportError as e:
        print(f"❌ Data import failed: {e}")
        return False
    
    return True

def test_basic_functionality():
    """Test basic functionality without heavy dependencies."""
    print("\nTesting basic functionality...")
    
    try:
        import numpy as np
        from src.data import SensorDataSimulator
        
        # Test data generation
        simulator = SensorDataSimulator(n_samples=10, fault_rate=0.2, seed=42)
        X, y = simulator.generate_sensor_data()
        
        print(f"✅ Generated {len(X)} samples with {y.sum()} faults")
        print(f"   Data shape: {X.shape}, Labels shape: {y.shape}")
        
        # Test model creation
        from src.models import PyTorchFaultDetector
        
        model = PyTorchFaultDetector(input_dim=4, hidden_dims=[8, 4])
        print(f"✅ Model created with {sum(p.numel() for p in model.parameters())} parameters")
        
        # Test basic inference
        model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X[:3])
            predictions = model.predict_proba(X_tensor)
            print(f"✅ Inference successful, predictions shape: {predictions.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_project_structure():
    """Test project structure."""
    print("\nTesting project structure...")
    
    required_dirs = [
        "src",
        "src/models",
        "src/data", 
        "src/compression",
        "src/deployment",
        "src/evaluation",
        "src/utils",
        "configs",
        "scripts",
        "demo",
        "tests",
    ]
    
    required_files = [
        "pyproject.toml",
        "README.md",
        "src/__init__.py",
        "src/models/__init__.py",
        "src/data/__init__.py",
        "configs/baseline.yaml",
        "scripts/train.py",
        "demo/app.py",
    ]
    
    all_good = True
    
    for dir_path in required_dirs:
        if Path(dir_path).exists():
            print(f"✅ Directory exists: {dir_path}")
        else:
            print(f"❌ Directory missing: {dir_path}")
            all_good = False
    
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"✅ File exists: {file_path}")
        else:
            print(f"❌ File missing: {file_path}")
            all_good = False
    
    return all_good

def main():
    """Main test function."""
    print("Industrial IoT Fault Detection - System Test")
    print("=" * 50)
    
    tests = [
        ("Project Structure", test_project_structure),
        ("Basic Imports", test_imports),
        ("Basic Functionality", test_basic_functionality),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        print("-" * 20)
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("\n🎉 All tests passed! System is ready.")
        print("\nNext steps:")
        print("1. Install dependencies: pip install -e '.[dev,edge]'")
        print("2. Train model: python scripts/train.py --config configs/baseline.yaml")
        print("3. Run demo: streamlit run demo/app.py")
    else:
        print("\n⚠️ Some tests failed. Check the output above for details.")
    
    return passed == len(results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
