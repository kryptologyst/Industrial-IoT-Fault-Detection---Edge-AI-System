#!/usr/bin/env python3
"""Interactive demo for Industrial IoT Fault Detection system."""

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
import torch
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

from src.models import PyTorchFaultDetector, QuantizedFaultDetector, PrunedFaultDetector
from src.data import SensorDataSimulator, DataPreprocessor, DataBuffer
from src.utils import setup_logging, set_deterministic_seed, get_device


# Configure Streamlit page
st.set_page_config(
    page_title="Industrial IoT Fault Detection",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Add disclaimer
st.warning(
    "⚠️ **DISCLAIMER**: This system is NOT intended for safety-critical industrial deployment. "
    "Use only for research, education, and demonstration purposes."
)

# Setup logging
logger = setup_logging("INFO")


@st.cache_data
def load_sensor_data(n_samples: int = 1000, fault_rate: float = 0.15) -> Tuple[np.ndarray, np.ndarray]:
    """Load sensor data for demonstration.
    
    Args:
        n_samples: Number of samples to generate
        fault_rate: Fault rate in the data
        
    Returns:
        Tuple of (sensor_data, fault_labels)
    """
    simulator = SensorDataSimulator(
        n_samples=n_samples,
        fault_rate=fault_rate,
        noise_level=0.05,
        seed=42,
    )
    return simulator.generate_sensor_data()


@st.cache_resource
def load_models() -> Dict[str, Any]:
    """Load pre-trained models for demonstration.
    
    Returns:
        Dictionary containing loaded models
    """
    models = {}
    
    try:
        # Load baseline model
        baseline_model = PyTorchFaultDetector(
            input_dim=4,
            hidden_dims=[32, 16],
            dropout_rate=0.2,
        )
        
        # Load model weights (if available)
        model_path = Path("models/baseline_model.pth")
        if model_path.exists():
            baseline_model.load_state_dict(torch.load(model_path, map_location="cpu"))
        
        baseline_model.eval()
        models["baseline"] = baseline_model
        
        # Load quantized model (if available)
        quantized_path = Path("models/quantized_model.pth")
        if quantized_path.exists():
            quantized_model = QuantizedFaultDetector(
                base_model=baseline_model,
                quantization_bits=8,
            )
            quantized_model.load_state_dict(torch.load(quantized_path, map_location="cpu"))
            quantized_model.eval()
            models["quantized"] = quantized_model
        
        # Load pruned model (if available)
        pruned_path = Path("models/pruned_model.pth")
        if pruned_path.exists():
            pruned_model = PrunedFaultDetector(
                base_model=baseline_model,
                pruning_ratio=0.3,
            )
            pruned_model.load_state_dict(torch.load(pruned_path, map_location="cpu"))
            pruned_model.eval()
            models["pruned"] = pruned_model
            
    except Exception as e:
        st.error(f"Error loading models: {e}")
        logger.error(f"Model loading error: {e}")
    
    return models


def create_sensor_visualization(sensor_data: np.ndarray, fault_labels: np.ndarray) -> go.Figure:
    """Create interactive sensor data visualization.
    
    Args:
        sensor_data: Sensor readings array
        fault_labels: Fault labels array
        
    Returns:
        Plotly figure
    """
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=["Vibration", "Temperature", "Pressure", "Current"],
        vertical_spacing=0.1,
        horizontal_spacing=0.1,
    )
    
    sensor_names = ["Vibration", "Temperature", "Pressure", "Current"]
    colors = ["blue", "red", "green", "orange"]
    
    for i, (name, color) in enumerate(zip(sensor_names, colors)):
        row = (i // 2) + 1
        col = (i % 2) + 1
        
        # Create scatter plot
        fig.add_trace(
            go.Scatter(
                x=list(range(len(sensor_data))),
                y=sensor_data[:, i],
                mode="markers",
                marker=dict(
                    color=fault_labels,
                    colorscale="RdYlBu",
                    size=4,
                    opacity=0.7,
                ),
                name=name,
                showlegend=False,
            ),
            row=row, col=col,
        )
        
        # Add fault threshold lines
        if name == "Vibration":
            fig.add_hline(y=0.4, line_dash="dash", line_color="red", row=row, col=col)
        elif name == "Temperature":
            fig.add_hline(y=65, line_dash="dash", line_color="red", row=row, col=col)
        elif name == "Pressure":
            fig.add_hline(y=28, line_dash="dash", line_color="red", row=row, col=col)
    
    fig.update_layout(
        title="Sensor Data Visualization (Red = Fault, Blue = Normal)",
        height=600,
        showlegend=False,
    )
    
    return fig


def create_performance_comparison(models: Dict[str, Any], X_test: np.ndarray, y_test: np.ndarray) -> go.Figure:
    """Create performance comparison chart.
    
    Args:
        models: Dictionary of loaded models
        X_test: Test features
        y_test: Test labels
        
    Returns:
        Plotly figure
    """
    model_names = []
    accuracies = []
    model_sizes = []
    inference_times = []
    
    for name, model in models.items():
        model_names.append(name.capitalize())
        
        # Calculate accuracy
        with torch.no_grad():
            X_test_tensor = torch.FloatTensor(X_test)
            y_pred_proba = model.predict_proba(X_test_tensor).numpy().flatten()
        
        y_pred = (y_pred_proba > 0.5).astype(int)
        accuracy = accuracy_score(y_test, y_pred)
        accuracies.append(accuracy)
        
        # Calculate model size
        model_size = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024)
        model_sizes.append(model_size)
        
        # Calculate inference time
        start_time = time.time()
        with torch.no_grad():
            _ = model.predict_proba(X_test_tensor[:100])  # Test on 100 samples
        inference_time = (time.time() - start_time) * 10  # Convert to ms per sample
        inference_times.append(inference_time)
    
    # Create subplots
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=["Accuracy", "Model Size (MB)", "Inference Time (ms)"],
        specs=[[{"secondary_y": False}, {"secondary_y": False}, {"secondary_y": False}]],
    )
    
    # Accuracy bar chart
    fig.add_trace(
        go.Bar(x=model_names, y=accuracies, name="Accuracy", marker_color="blue"),
        row=1, col=1,
    )
    
    # Model size bar chart
    fig.add_trace(
        go.Bar(x=model_names, y=model_sizes, name="Model Size", marker_color="green"),
        row=1, col=2,
    )
    
    # Inference time bar chart
    fig.add_trace(
        go.Bar(x=model_names, y=inference_times, name="Inference Time", marker_color="red"),
        row=1, col=3,
    )
    
    fig.update_layout(
        title="Model Performance Comparison",
        height=400,
        showlegend=False,
    )
    
    # Update y-axis labels
    fig.update_yaxes(title_text="Accuracy", row=1, col=1)
    fig.update_yaxes(title_text="Size (MB)", row=1, col=2)
    fig.update_yaxes(title_text="Time (ms)", row=1, col=3)
    
    return fig


def create_confusion_matrix_plot(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    """Create confusion matrix heatmap.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Plotly figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=["Predicted Normal", "Predicted Fault"],
        y=["Actual Normal", "Actual Fault"],
        colorscale="Blues",
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 16},
    ))
    
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted",
        yaxis_title="Actual",
    )
    
    return fig


def simulate_real_time_data(models: Dict[str, Any], preprocessor: DataPreprocessor) -> None:
    """Simulate real-time fault detection.
    
    Args:
        models: Dictionary of loaded models
        preprocessor: Fitted data preprocessor
    """
    st.subheader("Real-time Fault Detection Simulation")
    
    # Create data buffer
    buffer = DataBuffer(max_size=100)
    
    # Simulation controls
    col1, col2, col3 = st.columns(3)
    
    with col1:
        simulation_speed = st.slider("Simulation Speed (Hz)", 1, 10, 5)
    
    with col2:
        fault_probability = st.slider("Fault Probability", 0.0, 1.0, 0.15)
    
    with col3:
        selected_model = st.selectbox("Model", list(models.keys()))
    
    # Start simulation
    if st.button("Start Simulation"):
        # Create placeholders for real-time plots
        sensor_plot = st.empty()
        prediction_plot = st.empty()
        metrics_plot = st.empty()
        
        # Initialize simulation data
        simulator = SensorDataSimulator(
            n_samples=1,
            fault_rate=fault_probability,
            noise_level=0.05,
            seed=None,  # Random seed for real-time
        )
        
        model = models[selected_model]
        predictions = []
        actual_labels = []
        timestamps = []
        
        # Simulation loop
        for i in range(100):  # Simulate 100 samples
            # Generate new sensor data
            sensor_data, fault_label = simulator.generate_streaming_data()
            
            # Preprocess data
            sensor_data_scaled = preprocessor.transform(sensor_data.reshape(1, -1))
            
            # Make prediction
            with torch.no_grad():
                sensor_tensor = torch.FloatTensor(sensor_data_scaled)
                prediction_proba = model.predict_proba(sensor_tensor).numpy().flatten()[0]
                prediction = int(prediction_proba > 0.5)
            
            # Store results
            predictions.append(prediction)
            actual_labels.append(fault_label)
            timestamps.append(i)
            
            # Update buffer
            buffer.put({
                "timestamp": i,
                "vibration": sensor_data[0],
                "temperature": sensor_data[1],
                "pressure": sensor_data[2],
                "current": sensor_data[3],
                "fault": fault_label,
                "prediction": prediction,
                "confidence": prediction_proba,
            })
            
            # Update plots
            if i % 5 == 0:  # Update every 5 samples
                # Sensor data plot
                buffer_data = buffer.get_all()
                if buffer_data:
                    df = pd.DataFrame(buffer_data)
                    
                    fig = make_subplots(
                        rows=2, cols=2,
                        subplot_titles=["Vibration", "Temperature", "Pressure", "Current"],
                    )
                    
                    sensors = ["vibration", "temperature", "pressure", "current"]
                    for j, sensor in enumerate(sensors):
                        row = (j // 2) + 1
                        col = (j % 2) + 1
                        
                        fig.add_trace(
                            go.Scatter(
                                x=df["timestamp"],
                                y=df[sensor],
                                mode="lines+markers",
                                name=sensor,
                                showlegend=False,
                            ),
                            row=row, col=col,
                        )
                    
                    sensor_plot.plotly_chart(fig, use_container_width=True)
                
                # Prediction plot
                pred_fig = go.Figure()
                pred_fig.add_trace(go.Scatter(
                    x=timestamps,
                    y=predictions,
                    mode="lines+markers",
                    name="Predictions",
                    line=dict(color="blue"),
                ))
                pred_fig.add_trace(go.Scatter(
                    x=timestamps,
                    y=actual_labels,
                    mode="lines+markers",
                    name="Actual",
                    line=dict(color="red"),
                ))
                pred_fig.update_layout(
                    title="Fault Predictions vs Actual",
                    xaxis_title="Time",
                    yaxis_title="Fault (1) / Normal (0)",
                )
                prediction_plot.plotly_chart(pred_fig, use_container_width=True)
                
                # Metrics
                if len(predictions) > 10:
                    accuracy = accuracy_score(actual_labels, predictions)
                    metrics_text = f"""
                    **Real-time Metrics:**
                    - Accuracy: {accuracy:.3f}
                    - Samples Processed: {len(predictions)}
                    - Faults Detected: {sum(predictions)}
                    - Actual Faults: {sum(actual_labels)}
                    """
                    metrics_plot.markdown(metrics_text)
            
            # Control simulation speed
            time.sleep(1.0 / simulation_speed)
        
        st.success("Simulation completed!")


def main():
    """Main demo application."""
    st.title("🔧 Industrial IoT Fault Detection System")
    st.markdown("Real-time fault detection for industrial equipment using edge AI")
    
    # Load data and models
    with st.spinner("Loading data and models..."):
        X, y = load_sensor_data(n_samples=1000, fault_rate=0.15)
        models = load_models()
    
    if not models:
        st.error("No models available. Please train models first.")
        return
    
    # Create sidebar
    st.sidebar.title("Configuration")
    
    # Data preprocessing
    st.sidebar.subheader("Data Preprocessing")
    normalize_data = st.sidebar.checkbox("Normalize Data", value=True)
    
    if normalize_data:
        preprocessor = DataPreprocessor()
        X_scaled = preprocessor.fit_transform(X)
    else:
        preprocessor = None
        X_scaled = X
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Data Overview", "Model Performance", "Real-time Simulation", "About"])
    
    with tab1:
        st.header("Sensor Data Overview")
        
        # Data statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Samples", len(X))
        with col2:
            st.metric("Fault Rate", f"{y.mean():.1%}")
        with col3:
            st.metric("Training Samples", len(X_train))
        with col4:
            st.metric("Test Samples", len(X_test))
        
        # Sensor data visualization
        st.subheader("Sensor Data Visualization")
        fig = create_sensor_visualization(X, y)
        st.plotly_chart(fig, use_container_width=True)
        
        # Data distribution
        st.subheader("Sensor Data Distribution")
        
        sensor_names = ["Vibration", "Temperature", "Pressure", "Current"]
        fig_dist = make_subplots(
            rows=2, cols=2,
            subplot_titles=sensor_names,
        )
        
        for i, name in enumerate(sensor_names):
            row = (i // 2) + 1
            col = (i % 2) + 1
            
            fig_dist.add_trace(
                go.Histogram(
                    x=X[:, i],
                    name=name,
                    showlegend=False,
                ),
                row=row, col=col,
            )
        
        fig_dist.update_layout(height=600)
        st.plotly_chart(fig_dist, use_container_width=True)
    
    with tab2:
        st.header("Model Performance Comparison")
        
        if len(models) > 1:
            # Performance comparison
            fig_perf = create_performance_comparison(models, X_test, y_test)
            st.plotly_chart(fig_perf, use_container_width=True)
        
        # Individual model evaluation
        st.subheader("Individual Model Evaluation")
        
        selected_model_name = st.selectbox("Select Model", list(models.keys()))
        model = models[selected_model_name]
        
        # Make predictions
        with torch.no_grad():
            X_test_tensor = torch.FloatTensor(X_test)
            y_pred_proba = model.predict_proba(X_test_tensor).numpy().flatten()
        
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        # Display metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Accuracy", f"{accuracy:.3f}")
        with col2:
            st.metric("Precision", f"{precision:.3f}")
        with col3:
            st.metric("Recall", f"{recall:.3f}")
        with col4:
            st.metric("F1-Score", f"{f1:.3f}")
        
        # Confusion matrix
        st.subheader("Confusion Matrix")
        cm_fig = create_confusion_matrix_plot(y_test, y_pred)
        st.plotly_chart(cm_fig, use_container_width=True)
        
        # Prediction distribution
        st.subheader("Prediction Confidence Distribution")
        
        fig_conf = go.Figure()
        fig_conf.add_trace(go.Histogram(
            x=y_pred_proba,
            nbinsx=20,
            name="Prediction Confidence",
        ))
        
        fig_conf.update_layout(
            title="Distribution of Prediction Confidence",
            xaxis_title="Confidence Score",
            yaxis_title="Count",
        )
        
        st.plotly_chart(fig_conf, use_container_width=True)
    
    with tab3:
        st.header("Real-time Fault Detection Simulation")
        
        if preprocessor is None:
            st.warning("Please enable data normalization for real-time simulation.")
        else:
            simulate_real_time_data(models, preprocessor)
    
    with tab4:
        st.header("About This System")
        
        st.markdown("""
        ## Industrial IoT Fault Detection System
        
        This system demonstrates real-time fault detection for industrial equipment using edge AI techniques.
        
        ### Features
        - **Real-time Monitoring**: Continuous sensor data processing
        - **Multiple Models**: Baseline, quantized, and pruned models
        - **Edge Optimization**: Model compression for deployment
        - **Interactive Demo**: Real-time visualization and simulation
        
        ### Sensor Data
        The system monitors four key parameters:
        - **Vibration**: Equipment vibration levels
        - **Temperature**: Operating temperature
        - **Pressure**: System pressure
        - **Current**: Motor current draw
        
        ### Fault Detection Logic
        Faults are detected when:
        - High vibration (>0.4) AND (high temperature (>65°C) OR low pressure (<28))
        - Random faults based on configurable probability
        
        ### Model Architecture
        - **Input**: 4D sensor data
        - **Architecture**: Dense neural network with ReLU activation
        - **Output**: Binary classification (fault/no-fault)
        
        ### Edge Deployment
        The system supports deployment to various edge devices:
        - Raspberry Pi (TensorFlow Lite)
        - Jetson Nano (TensorRT)
        - Android/iOS (CoreML)
        - Industrial Gateways (OpenVINO)
        
        ### Performance Metrics
        - **Accuracy**: Classification accuracy
        - **Latency**: Inference time per sample
        - **Memory**: Peak RAM usage
        - **Model Size**: Compressed model size
        
        ### Limitations
        - Uses synthetic sensor data for demonstration
        - Binary classification only (fault/no-fault)
        - Single equipment monitoring
        - Not suitable for safety-critical applications
        
        ### Technical Stack
        - **Framework**: PyTorch, TensorFlow
        - **Compression**: Quantization, Pruning, Distillation
        - **Deployment**: TensorFlow Lite, ONNX, CoreML, OpenVINO
        - **Visualization**: Streamlit, Plotly
        - **Data**: MQTT, WebSocket streaming
        """)


if __name__ == "__main__":
    main()
