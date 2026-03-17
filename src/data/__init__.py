"""Data processing and streaming pipelines for Industrial IoT Fault Detection."""

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from paho.mqtt.client import Client as MQTTClient
from sklearn.preprocessing import StandardScaler
import websockets
from websockets.server import WebSocketServerProtocol

from ..utils import setup_logging


logger = setup_logging(__name__)


class SensorDataSimulator:
    """Simulates industrial sensor data for fault detection."""
    
    def __init__(
        self,
        n_samples: int = 1000,
        fault_rate: float = 0.15,
        noise_level: float = 0.05,
        seed: Optional[int] = None,
    ):
        """Initialize sensor data simulator.
        
        Args:
            n_samples: Number of samples to generate
            fault_rate: Probability of fault occurrence
            noise_level: Standard deviation of noise added to signals
            seed: Random seed for reproducibility
        """
        self.n_samples = n_samples
        self.fault_rate = fault_rate
        self.noise_level = noise_level
        self.seed = seed
        
        if seed is not None:
            np.random.seed(seed)
    
    def generate_sensor_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generate synthetic sensor data.
        
        Returns:
            Tuple of (sensor_data, fault_labels)
            sensor_data: Array of shape (n_samples, 4) with columns:
                [vibration, temperature, pressure, current]
            fault_labels: Binary array indicating fault presence
        """
        # Generate base sensor readings
        vibration = np.random.normal(0.3, 0.1, self.n_samples)
        temperature = np.random.normal(60, 5, self.n_samples)
        pressure = np.random.normal(30, 3, self.n_samples)
        current = np.random.normal(15, 2, self.n_samples)
        
        # Add noise
        vibration += np.random.normal(0, self.noise_level, self.n_samples)
        temperature += np.random.normal(0, self.noise_level, self.n_samples)
        pressure += np.random.normal(0, self.noise_level, self.n_samples)
        current += np.random.normal(0, self.noise_level, self.n_samples)
        
        # Create fault conditions
        # High vibration + (high temperature OR low pressure) → fault
        fault_conditions = (
            (vibration > 0.4) & 
            ((temperature > 65) | (pressure < 28))
        )
        
        # Add some random faults based on fault_rate
        random_faults = np.random.random(self.n_samples) < self.fault_rate
        fault_labels = (fault_conditions | random_faults).astype(int)
        
        # Stack sensor data
        sensor_data = np.stack([vibration, temperature, pressure, current], axis=1)
        
        logger.info(f"Generated {self.n_samples} samples with {fault_labels.sum()} faults")
        
        return sensor_data, fault_labels
    
    def generate_streaming_data(self, interval: float = 1.0) -> Tuple[np.ndarray, int]:
        """Generate single streaming data point.
        
        Args:
            interval: Time interval between samples (seconds)
            
        Returns:
            Tuple of (sensor_reading, fault_label)
        """
        # Generate single sample
        vibration = np.random.normal(0.3, 0.1)
        temperature = np.random.normal(60, 5)
        pressure = np.random.normal(30, 3)
        current = np.random.normal(15, 2)
        
        # Add noise
        vibration += np.random.normal(0, self.noise_level)
        temperature += np.random.normal(0, self.noise_level)
        pressure += np.random.normal(0, self.noise_level)
        current += np.random.normal(0, self.noise_level)
        
        # Determine fault
        fault_condition = (
            (vibration > 0.4) & 
            ((temperature > 65) | (pressure < 28))
        )
        fault_label = int(fault_condition)
        
        sensor_reading = np.array([vibration, temperature, pressure, current])
        
        return sensor_reading, fault_label


class DataPreprocessor:
    """Data preprocessing utilities for sensor data."""
    
    def __init__(self, scaler: Optional[StandardScaler] = None):
        """Initialize data preprocessor.
        
        Args:
            scaler: Optional pre-fitted scaler
        """
        self.scaler = scaler or StandardScaler()
        self.is_fitted = scaler is not None
    
    def fit(self, X: np.ndarray) -> "DataPreprocessor":
        """Fit the scaler on training data.
        
        Args:
            X: Training data array
            
        Returns:
            Self for method chaining
        """
        self.scaler.fit(X)
        self.is_fitted = True
        logger.info("Data preprocessor fitted")
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform data using fitted scaler.
        
        Args:
            X: Data to transform
            
        Returns:
            Transformed data
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        return self.scaler.transform(X)
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit scaler and transform data.
        
        Args:
            X: Data to fit and transform
            
        Returns:
            Transformed data
        """
        return self.fit(X).transform(X)
    
    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """Inverse transform data.
        
        Args:
            X: Transformed data
            
        Returns:
            Original scale data
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before inverse_transform")
        
        return self.scaler.inverse_transform(X)


class MQTTDataStreamer:
    """MQTT-based data streaming for real-time sensor data."""
    
    def __init__(
        self,
        broker_host: str = "localhost",
        broker_port: int = 1883,
        topic_prefix: str = "sensors/",
        qos: int = 1,
    ):
        """Initialize MQTT data streamer.
        
        Args:
            broker_host: MQTT broker hostname
            broker_port: MQTT broker port
            topic_prefix: Topic prefix for sensor data
            qos: Quality of Service level
        """
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.topic_prefix = topic_prefix
        self.qos = qos
        
        self.client = MQTTClient()
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_publish = self._on_publish
        
        self.is_connected = False
    
    def _on_connect(self, client, userdata, flags, rc):
        """Handle MQTT connection."""
        if rc == 0:
            self.is_connected = True
            logger.info(f"Connected to MQTT broker {self.broker_host}:{self.broker_port}")
        else:
            logger.error(f"Failed to connect to MQTT broker. Return code: {rc}")
    
    def _on_disconnect(self, client, userdata, rc):
        """Handle MQTT disconnection."""
        self.is_connected = False
        logger.info("Disconnected from MQTT broker")
    
    def _on_publish(self, client, userdata, mid):
        """Handle MQTT publish confirmation."""
        logger.debug(f"Message {mid} published successfully")
    
    def connect(self) -> bool:
        """Connect to MQTT broker.
        
        Returns:
            True if connection successful
        """
        try:
            self.client.connect(self.broker_host, self.broker_port, 60)
            self.client.loop_start()
            return True
        except Exception as e:
            logger.error(f"Failed to connect to MQTT broker: {e}")
            return False
    
    def disconnect(self):
        """Disconnect from MQTT broker."""
        self.client.loop_stop()
        self.client.disconnect()
    
    def publish_sensor_data(
        self,
        sensor_data: np.ndarray,
        timestamp: Optional[float] = None,
        sensor_id: str = "sensor_001",
    ) -> bool:
        """Publish sensor data to MQTT topic.
        
        Args:
            sensor_data: Sensor readings array
            timestamp: Optional timestamp
            sensor_id: Sensor identifier
            
        Returns:
            True if publish successful
        """
        if not self.is_connected:
            logger.warning("Not connected to MQTT broker")
            return False
        
        if timestamp is None:
            timestamp = asyncio.get_event_loop().time()
        
        # Create message payload
        payload = {
            "sensor_id": sensor_id,
            "timestamp": timestamp,
            "vibration": float(sensor_data[0]),
            "temperature": float(sensor_data[1]),
            "pressure": float(sensor_data[2]),
            "current": float(sensor_data[3]),
        }
        
        message = json.dumps(payload)
        topic = f"{self.topic_prefix}{sensor_id}"
        
        try:
            result = self.client.publish(topic, message, qos=self.qos)
            return result.rc == 0
        except Exception as e:
            logger.error(f"Failed to publish sensor data: {e}")
            return False


class WebSocketDataServer:
    """WebSocket server for real-time data streaming."""
    
    def __init__(self, host: str = "localhost", port: int = 8765):
        """Initialize WebSocket server.
        
        Args:
            host: Server hostname
            port: Server port
        """
        self.host = host
        self.port = port
        self.clients: List[WebSocketServerProtocol] = []
    
    async def register_client(self, websocket: WebSocketServerProtocol):
        """Register new WebSocket client.
        
        Args:
            websocket: WebSocket connection
        """
        self.clients.append(websocket)
        logger.info(f"Client connected. Total clients: {len(self.clients)}")
    
    async def unregister_client(self, websocket: WebSocketServerProtocol):
        """Unregister WebSocket client.
        
        Args:
            websocket: WebSocket connection
        """
        if websocket in self.clients:
            self.clients.remove(websocket)
        logger.info(f"Client disconnected. Total clients: {len(self.clients)}")
    
    async def broadcast_data(self, data: Dict[str, Any]):
        """Broadcast data to all connected clients.
        
        Args:
            data: Data dictionary to broadcast
        """
        if not self.clients:
            return
        
        message = json.dumps(data)
        disconnected_clients = []
        
        for client in self.clients:
            try:
                await client.send(message)
            except websockets.exceptions.ConnectionClosed:
                disconnected_clients.append(client)
        
        # Remove disconnected clients
        for client in disconnected_clients:
            await self.unregister_client(client)
    
    async def handle_client(self, websocket: WebSocketServerProtocol, path: str):
        """Handle WebSocket client connection.
        
        Args:
            websocket: WebSocket connection
            path: Request path
        """
        await self.register_client(websocket)
        try:
            async for message in websocket:
                # Echo back any received messages
                await websocket.send(f"Echo: {message}")
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            await self.unregister_client(websocket)
    
    async def start_server(self):
        """Start WebSocket server."""
        logger.info(f"Starting WebSocket server on {self.host}:{self.port}")
        async with websockets.serve(self.handle_client, self.host, self.port):
            await asyncio.Future()  # Run forever


class DataBuffer:
    """Ring buffer for streaming data with backpressure handling."""
    
    def __init__(self, max_size: int = 1000):
        """Initialize data buffer.
        
        Args:
            max_size: Maximum buffer size
        """
        self.max_size = max_size
        self.buffer: List[Dict[str, Any]] = []
        self.write_index = 0
        self.read_index = 0
        self.size = 0
    
    def put(self, data: Dict[str, Any]) -> bool:
        """Add data to buffer.
        
        Args:
            data: Data dictionary to add
            
        Returns:
            True if data added successfully, False if buffer full
        """
        if self.size >= self.max_size:
            logger.warning("Buffer full, dropping oldest data")
            self.read_index = (self.read_index + 1) % self.max_size
            self.size -= 1
        
        if self.size < self.max_size:
            self.buffer.append(data)
            self.write_index = (self.write_index + 1) % self.max_size
            self.size += 1
            return True
        
        return False
    
    def get(self) -> Optional[Dict[str, Any]]:
        """Get data from buffer.
        
        Returns:
            Data dictionary or None if buffer empty
        """
        if self.size == 0:
            return None
        
        data = self.buffer[self.read_index]
        self.read_index = (self.read_index + 1) % self.max_size
        self.size -= 1
        return data
    
    def get_all(self) -> List[Dict[str, Any]]:
        """Get all data from buffer.
        
        Returns:
            List of all data in buffer
        """
        all_data = []
        while self.size > 0:
            data = self.get()
            if data:
                all_data.append(data)
        return all_data
    
    def clear(self):
        """Clear buffer."""
        self.buffer.clear()
        self.write_index = 0
        self.read_index = 0
        self.size = 0
