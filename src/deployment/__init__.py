"""Edge deployment utilities for Industrial IoT Fault Detection."""

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import tensorflow as tf
import onnx
import onnxruntime as ort
from omegaconf import DictConfig

from ..utils import setup_logging, get_device


logger = setup_logging(__name__)


class ModelExporter:
    """Export models to various edge deployment formats."""
    
    def __init__(self):
        """Initialize model exporter."""
        self.supported_formats = ["pytorch", "onnx", "tflite", "coreml", "openvino"]
    
    def export_to_onnx(
        self,
        model: torch.nn.Module,
        input_shape: tuple,
        output_path: str,
        opset_version: int = 11,
        optimize: bool = True,
    ) -> bool:
        """Export PyTorch model to ONNX format.
        
        Args:
            model: PyTorch model to export
            input_shape: Input tensor shape (batch_size, features)
            output_path: Path to save ONNX model
            opset_version: ONNX opset version
            optimize: Whether to optimize the model
            
        Returns:
            True if export successful
        """
        logger.info(f"Exporting model to ONNX format: {output_path}")
        
        try:
            model.eval()
            
            # Create dummy input
            dummy_input = torch.randn(input_shape)
            
            # Export to ONNX
            torch.onnx.export(
                model,
                dummy_input,
                output_path,
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={
                    "input": {0: "batch_size"},
                    "output": {0: "batch_size"},
                },
            )
            
            # Verify ONNX model
            onnx_model = onnx.load(output_path)
            onnx.checker.check_model(onnx_model)
            
            logger.info("ONNX export completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"ONNX export failed: {e}")
            return False
    
    def export_to_tflite(
        self,
        model: torch.nn.Module,
        input_shape: tuple,
        output_path: str,
        quantize: bool = False,
        optimize: bool = True,
    ) -> bool:
        """Export PyTorch model to TensorFlow Lite format.
        
        Args:
            model: PyTorch model to export
            input_shape: Input tensor shape
            output_path: Path to save TFLite model
            quantize: Whether to quantize the model
            optimize: Whether to optimize the model
            
        Returns:
            True if export successful
        """
        logger.info(f"Exporting model to TFLite format: {output_path}")
        
        try:
            # First export to ONNX
            with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp_file:
                onnx_path = tmp_file.name
            
            if not self.export_to_onnx(model, input_shape, onnx_path):
                return False
            
            # Convert ONNX to TensorFlow
            import tf2onnx
            from tf2onnx import convert
            
            # Convert ONNX to TensorFlow
            tf_model = convert.from_onnx(onnx_path)
            
            # Convert to TFLite
            converter = tf.lite.TFLiteConverter.from_saved_model(tf_model)
            
            if optimize:
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
            
            if quantize:
                converter.target_spec.supported_types = [tf.float16]
            
            tflite_model = converter.convert()
            
            # Save TFLite model
            with open(output_path, 'wb') as f:
                f.write(tflite_model)
            
            # Cleanup
            os.unlink(onnx_path)
            
            logger.info("TFLite export completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"TFLite export failed: {e}")
            return False
    
    def export_to_coreml(
        self,
        model: torch.nn.Module,
        input_shape: tuple,
        output_path: str,
        target_platform: str = "ios",
    ) -> bool:
        """Export PyTorch model to CoreML format.
        
        Args:
            model: PyTorch model to export
            input_shape: Input tensor shape
            output_path: Path to save CoreML model
            target_platform: Target platform (ios, macos)
            
        Returns:
            True if export successful
        """
        logger.info(f"Exporting model to CoreML format: {output_path}")
        
        try:
            import coremltools as ct
            
            model.eval()
            
            # Create dummy input
            dummy_input = torch.randn(input_shape)
            
            # Trace the model
            traced_model = torch.jit.trace(model, dummy_input)
            
            # Convert to CoreML
            coreml_model = ct.convert(
                traced_model,
                inputs=[ct.TensorType(name="input", shape=input_shape)],
                outputs=[ct.TensorType(name="output")],
                minimum_deployment_target=ct.target.iOS13 if target_platform == "ios" else ct.target.macOS10_15,
            )
            
            # Save CoreML model
            coreml_model.save(output_path)
            
            logger.info("CoreML export completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"CoreML export failed: {e}")
            return False
    
    def export_to_openvino(
        self,
        model: torch.nn.Module,
        input_shape: tuple,
        output_path: str,
        precision: str = "FP16",
    ) -> bool:
        """Export PyTorch model to OpenVINO format.
        
        Args:
            model: PyTorch model to export
            input_shape: Input tensor shape
            output_path: Path to save OpenVINO model
            precision: Model precision (FP32, FP16, INT8)
            
        Returns:
            True if export successful
        """
        logger.info(f"Exporting model to OpenVINO format: {output_path}")
        
        try:
            # First export to ONNX
            with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp_file:
                onnx_path = tmp_file.name
            
            if not self.export_to_onnx(model, input_shape, onnx_path):
                return False
            
            # Convert ONNX to OpenVINO
            from openvino.tools import mo
            from openvino.runtime import serialize
            
            # Convert ONNX to OpenVINO IR
            ov_model = mo.convert_model(onnx_path)
            
            # Set precision
            if precision == "FP16":
                ov_model = mo.convert_model(onnx_path, compress_to_fp16=True)
            elif precision == "INT8":
                # Note: INT8 quantization requires calibration data
                logger.warning("INT8 quantization not implemented, using FP16")
                ov_model = mo.convert_model(onnx_path, compress_to_fp16=True)
            
            # Serialize model
            serialize(ov_model, output_path)
            
            # Cleanup
            os.unlink(onnx_path)
            
            logger.info("OpenVINO export completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"OpenVINO export failed: {e}")
            return False


class EdgeRuntime:
    """Edge runtime for model inference."""
    
    def __init__(self, model_path: str, runtime_type: str = "onnx"):
        """Initialize edge runtime.
        
        Args:
            model_path: Path to model file
            runtime_type: Type of runtime (onnx, tflite, coreml, openvino)
        """
        self.model_path = model_path
        self.runtime_type = runtime_type.lower()
        self.session = None
        self.input_name = None
        self.output_name = None
        
        self._load_model()
    
    def _load_model(self):
        """Load model for inference."""
        logger.info(f"Loading {self.runtime_type} model from {self.model_path}")
        
        try:
            if self.runtime_type == "onnx":
                self._load_onnx_model()
            elif self.runtime_type == "tflite":
                self._load_tflite_model()
            elif self.runtime_type == "coreml":
                self._load_coreml_model()
            elif self.runtime_type == "openvino":
                self._load_openvino_model()
            else:
                raise ValueError(f"Unsupported runtime type: {self.runtime_type}")
            
            logger.info(f"{self.runtime_type} model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load {self.runtime_type} model: {e}")
            raise
    
    def _load_onnx_model(self):
        """Load ONNX model."""
        self.session = ort.InferenceSession(self.model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
    
    def _load_tflite_model(self):
        """Load TFLite model."""
        import tflite_runtime.interpreter as tflite
        
        self.interpreter = tflite.Interpreter(model_path=self.model_path)
        self.interpreter.allocate_tensors()
        
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
    
    def _load_coreml_model(self):
        """Load CoreML model."""
        import coremltools as ct
        
        self.model = ct.models.MLModel(self.model_path)
    
    def _load_openvino_model(self):
        """Load OpenVINO model."""
        from openvino.runtime import Core
        
        core = Core()
        self.model = core.read_model(self.model_path)
        self.compiled_model = core.compile_model(self.model, "CPU")
    
    def predict(self, input_data: np.ndarray) -> np.ndarray:
        """Run inference on input data.
        
        Args:
            input_data: Input data array
            
        Returns:
            Prediction results
        """
        if self.runtime_type == "onnx":
            return self._predict_onnx(input_data)
        elif self.runtime_type == "tflite":
            return self._predict_tflite(input_data)
        elif self.runtime_type == "coreml":
            return self._predict_coreml(input_data)
        elif self.runtime_type == "openvino":
            return self._predict_openvino(input_data)
        else:
            raise ValueError(f"Unsupported runtime type: {self.runtime_type}")
    
    def _predict_onnx(self, input_data: np.ndarray) -> np.ndarray:
        """Run ONNX inference."""
        input_data = input_data.astype(np.float32)
        outputs = self.session.run([self.output_name], {self.input_name: input_data})
        return outputs[0]
    
    def _predict_tflite(self, input_data: np.ndarray) -> np.ndarray:
        """Run TFLite inference."""
        input_data = input_data.astype(np.float32)
        
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        return output_data
    
    def _predict_coreml(self, input_data: np.ndarray) -> np.ndarray:
        """Run CoreML inference."""
        input_data = input_data.astype(np.float32)
        
        # Convert to CoreML input format
        input_dict = {"input": input_data}
        output = self.model.predict(input_dict)
        
        return output["output"]
    
    def _predict_openvino(self, input_data: np.ndarray) -> np.ndarray:
        """Run OpenVINO inference."""
        input_data = input_data.astype(np.float32)
        
        output = self.compiled_model([input_data])
        return output[0]


class EdgeDeploymentManager:
    """Manage edge deployment configurations and scripts."""
    
    def __init__(self, config: DictConfig):
        """Initialize deployment manager.
        
        Args:
            config: Deployment configuration
        """
        self.config = config
        self.deployment_targets = config.deployment.targets
        self.runtime_configs = config.runtime
    
    def generate_deployment_scripts(self, output_dir: str):
        """Generate deployment scripts for different targets.
        
        Args:
            output_dir: Directory to save deployment scripts
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for target_name, target_config in self.deployment_targets.items():
            self._generate_target_script(target_name, target_config, output_path)
        
        # Generate main deployment script
        self._generate_main_deployment_script(output_path)
        
        logger.info(f"Deployment scripts generated in {output_path}")
    
    def _generate_target_script(self, target_name: str, target_config: Dict, output_path: Path):
        """Generate deployment script for specific target.
        
        Args:
            target_name: Name of deployment target
            target_config: Target configuration
            output_path: Output directory path
        """
        script_content = f"""#!/bin/bash
# Deployment script for {target_name}

set -e

echo "Deploying to {target_name}..."

# Configuration
PLATFORM="{target_config['platform']}"
RUNTIME="{target_config['runtime']}"
PRECISION="{target_config['precision']}"
BATCH_SIZE="{target_config['batch_size']}"

# Model paths
MODEL_PATH="models/fault_detector_{target_config['precision'].lower()}.{target_config['runtime']}"
CONFIG_PATH="configs/{target_name}_config.yaml"

# Check if model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "Error: Model file not found: $MODEL_PATH"
    exit 1
fi

# Create deployment directory
DEPLOY_DIR="deployments/{target_name}"
mkdir -p "$DEPLOY_DIR"

# Copy model and config
cp "$MODEL_PATH" "$DEPLOY_DIR/"
cp "$CONFIG_PATH" "$DEPLOY_DIR/" 2>/dev/null || echo "Config file not found, using defaults"

# Generate runtime configuration
cat > "$DEPLOY_DIR/runtime_config.json" << EOF
{{
    "platform": "$PLATFORM",
    "runtime": "$RUNTIME",
    "precision": "$PRECISION",
    "batch_size": $BATCH_SIZE,
    "model_path": "$MODEL_PATH"
}}
EOF

# Generate startup script
cat > "$DEPLOY_DIR/start.sh" << 'EOF'
#!/bin/bash
cd "$(dirname "$0")"

echo "Starting Industrial IoT Fault Detection on {target_name}..."

# Set environment variables
export OMP_NUM_THREADS={target_config.get('threads', 4)}
export MKL_NUM_THREADS={target_config.get('threads', 4)}

# Start the application
python3 fault_detection_app.py --config runtime_config.json
EOF

chmod +x "$DEPLOY_DIR/start.sh"

echo "Deployment to {target_name} completed!"
echo "To start the application, run: $DEPLOY_DIR/start.sh"
"""
        
        script_path = output_path / f"deploy_{target_name}.sh"
        with open(script_path, 'w') as f:
            f.write(script_content)
        
        # Make script executable
        os.chmod(script_path, 0o755)
    
    def _generate_main_deployment_script(self, output_path: Path):
        """Generate main deployment script.
        
        Args:
            output_path: Output directory path
        """
        script_content = """#!/bin/bash
# Main deployment script for Industrial IoT Fault Detection

set -e

echo "Industrial IoT Fault Detection - Edge Deployment"
echo "=============================================="

# Check if models exist
MODELS_DIR="models"
if [ ! -d "$MODELS_DIR" ]; then
    echo "Error: Models directory not found. Please train models first."
    exit 1
fi

# List available models
echo "Available models:"
ls -la "$MODELS_DIR"/*.{pth,onnx,tflite,mlmodel} 2>/dev/null || echo "No models found"

# List available targets
echo ""
echo "Available deployment targets:"
for script in deploy_*.sh; do
    if [ -f "$script" ]; then
        target=$(echo "$script" | sed 's/deploy_\\(.*\\)\\.sh/\\1/')
        echo "  - $target"
    fi
done

echo ""
echo "Usage: ./deploy_<target>.sh"
echo "Example: ./deploy_raspberry_pi.sh"
"""
        
        script_path = output_path / "deploy.sh"
        with open(script_path, 'w') as f:
            f.write(script_content)
        
        # Make script executable
        os.chmod(script_path, 0o755)
    
    def generate_device_configs(self, output_dir: str):
        """Generate device-specific configuration files.
        
        Args:
            output_dir: Directory to save configuration files
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for target_name, target_config in self.deployment_targets.items():
            config_content = {
                "device": {
                    "name": target_name,
                    "platform": target_config["platform"],
                    "runtime": target_config["runtime"],
                    "precision": target_config["precision"],
                    "batch_size": target_config["batch_size"],
                },
                "performance": {
                    "latency_targets": self.config.performance.latency_targets,
                    "memory_targets": self.config.performance.memory_targets,
                    "energy_targets": self.config.performance.energy_targets,
                },
                "monitoring": {
                    "metrics": self.config.monitoring.metrics,
                    "sampling_rate": self.config.monitoring.sampling_rate,
                    "buffer_size": self.config.monitoring.buffer_size,
                    "alerts": self.config.monitoring.alerts,
                },
            }
            
            config_path = output_path / f"{target_name}_config.yaml"
            with open(config_path, 'w') as f:
                import yaml
                yaml.dump(config_content, f, default_flow_style=False)
        
        logger.info(f"Device configurations generated in {output_path}")


def create_edge_application(
    model_path: str,
    runtime_type: str,
    output_path: str,
    config: Optional[DictConfig] = None,
) -> None:
    """Create edge application for fault detection.
    
    Args:
        model_path: Path to model file
        runtime_type: Type of runtime
        output_path: Path to save application
        config: Optional configuration
    """
    logger.info(f"Creating edge application for {runtime_type}")
    
    app_content = f'''#!/usr/bin/env python3
"""Edge application for Industrial IoT Fault Detection."""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, Any

import numpy as np
from src.deployment import EdgeRuntime
from src.data import SensorDataSimulator, DataPreprocessor
from src.utils import setup_logging, set_deterministic_seed

# Setup logging
logger = setup_logging("INFO")

class EdgeFaultDetectionApp:
    """Edge application for real-time fault detection."""
    
    def __init__(self, config_path: str):
        """Initialize edge application.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.runtime = None
        self.preprocessor = None
        self.simulator = None
        
        self._initialize()
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from file.
        
        Args:
            config_path: Path to configuration file
            
        Returns:
            Configuration dictionary
        """
        with open(config_path, 'r') as f:
            return json.load(f)
    
    def _initialize(self):
        """Initialize application components."""
        logger.info("Initializing edge application...")
        
        # Initialize runtime
        model_path = self.config["model_path"]
        runtime_type = self.config["runtime"]
        
        self.runtime = EdgeRuntime(model_path, runtime_type)
        
        # Initialize data components
        self.preprocessor = DataPreprocessor()
        self.simulator = SensorDataSimulator(
            n_samples=1,
            fault_rate=0.15,
            noise_level=0.05,
        )
        
        logger.info("Edge application initialized")
    
    def run_inference(self, sensor_data: np.ndarray) -> Dict[str, Any]:
        """Run inference on sensor data.
        
        Args:
            sensor_data: Sensor readings array
            
        Returns:
            Inference results
        """
        # Preprocess data
        sensor_data_scaled = self.preprocessor.transform(sensor_data.reshape(1, -1))
        
        # Run inference
        start_time = time.time()
        prediction = self.runtime.predict(sensor_data_scaled)
        inference_time = (time.time() - start_time) * 1000  # Convert to ms
        
        # Determine fault
        fault_detected = prediction[0] > 0.5
        confidence = float(prediction[0])
        
        return {{
            "fault_detected": fault_detected,
            "confidence": confidence,
            "inference_time_ms": inference_time,
            "timestamp": time.time(),
        }}
    
    def run_simulation(self, duration_seconds: int = 60):
        """Run simulation for specified duration.
        
        Args:
            duration_seconds: Duration of simulation
        """
        logger.info(f"Starting simulation for {{duration_seconds}} seconds")
        
        start_time = time.time()
        sample_count = 0
        
        while time.time() - start_time < duration_seconds:
            # Generate sensor data
            sensor_data, actual_fault = self.simulator.generate_streaming_data()
            
            # Run inference
            result = self.run_inference(sensor_data)
            
            # Log results
            sample_count += 1
            if sample_count % 10 == 0:
                logger.info(
                    f"Sample {{sample_count}}: "
                    f"Fault={{result['fault_detected']}}, "
                    f"Confidence={{result['confidence']:.3f}}, "
                    f"Time={{result['inference_time_ms']:.2f}}ms"
                )
            
            # Simulate real-time interval
            time.sleep(1.0)
        
        logger.info(f"Simulation completed. Processed {{sample_count}} samples")

def main():
    """Main application entry point."""
    parser = argparse.ArgumentParser(description="Edge Fault Detection Application")
    parser.add_argument("--config", required=True, help="Path to configuration file")
    parser.add_argument("--duration", type=int, default=60, help="Simulation duration in seconds")
    
    args = parser.parse_args()
    
    # Create application
    app = EdgeFaultDetectionApp(args.config)
    
    # Run simulation
    app.run_simulation(args.duration)

if __name__ == "__main__":
    main()
'''
    
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    app_file = output_path / "fault_detection_app.py"
    with open(app_file, 'w') as f:
        f.write(app_content)
    
    # Make executable
    os.chmod(app_file, 0o755)
    
    logger.info(f"Edge application created at {app_file}")
