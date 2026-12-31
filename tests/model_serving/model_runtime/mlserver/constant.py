"""
Constants for MLServer model serving tests.

This module defines configuration values, resource specifications, deployment configs,
and input queries used across MLServer runtime tests for different frameworks.
"""

from typing import Any

from semver import Version

from utilities.constants import (
    AcceleratorType,
    KServeDeploymentType,
    Labels,
    ModelFormat,
    ModelInferenceRuntime,
    RuntimeTemplates,
)

MLSERVER_MODELCAR_MIN_OCP_VERSION: Version = Version.parse("4.20.0")


class OutputType:
    """Model output types for response validation."""

    DETERMINISTIC: str = "deterministic"
    NON_DETERMINISTIC: str = "non_deterministic"


LOCALHOST_URL: str = "http://localhost"
MODEL_PATH_PREFIX: str = "mlserver/model_repository"

PREDICT_RESOURCES: dict[str, list[dict[str, str | dict[str, str]]] | dict[str, dict[str, str]]] = {
    "volumes": [
        {"name": "shared-memory", "emptyDir": {"medium": "Memory", "sizeLimit": "2Gi"}},
        {"name": "tmp", "emptyDir": {}},
        {"name": "home", "emptyDir": {}},
    ],
    "volume_mounts": [
        {"name": "shared-memory", "mountPath": "/dev/shm"},
        {"name": "tmp", "mountPath": "/tmp"},
        {"name": "home", "mountPath": "/home/mlserver"},
    ],
    "resources": {"requests": {"cpu": "1", "memory": "2Gi"}, "limits": {"cpu": "2", "memory": "4Gi"}},
}

BASE_RAW_DEPLOYMENT_CONFIG: dict[str, Any] = {
    "deployment_mode": KServeDeploymentType.STANDARD,
    "min-replicas": 1,
    "enable_external_route": True,
}

SKLEARN_REST_INPUT_QUERY: dict[str, Any] = {
    "id": "sklearn",
    "inputs": [
        {
            "name": "sklearn-input-0",
            "shape": [2, 4],
            "datatype": "FP32",
            "data": [[6.8, 2.8, 4.8, 1.4], [6, 3.4, 4.5, 1.6]],
        }
    ],
}

XGBOOST_REST_INPUT_QUERY: dict[str, Any] = {
    "id": "xgboost",
    "inputs": [
        {
            "name": "xgboost-input-0",
            "shape": [2, 4],
            "datatype": "FP32",
            "data": [[6.8, 2.8, 4.8, 1.4], [6, 3.4, 4.5, 1.6]],
        }
    ],
}

LIGHTGBM_REST_INPUT_QUERY: dict[str, Any] = {
    "id": "lightgbm",
    "inputs": [
        {
            "name": "lightgbm-input-0",
            "shape": [1, 4],
            "datatype": "FP32",
            "data": [[6.7, 3.3, 5.7, 2.1]],
        }
    ],
}

ONNX_REST_INPUT_QUERY = {
    "id": "onnx",
    "inputs": [
        {
            "name": "input",
            "shape": [1, 4],
            "datatype": "FP32",
            "data": [[-1.44964521969853, -0.6500239344068982, -0.08343796979036086, -1.496529255090079]],
        }
    ],
}


_RESNET50_INPUT_SIZE: int = 3 * 224 * 224

ONNX_RESNET50_REST_INPUT_QUERY: dict[str, Any] = {
    "id": "resnet50",
    "inputs": [
        {
            "name": "pixel_values",
            "shape": [1, 3, 224, 224],
            "datatype": "FP32",
            "data": [0.5] * _RESNET50_INPUT_SIZE,
        }
    ],
}


# Single-row iris query for multi-model resident sets: each model in the
# shared bucket's mlserver/model_repository variants answers this input, so
# one payload exercises every resident model (see multi_model suite).
SKLEARN_IRIS_REST_INPUT_QUERY: dict[str, Any] = {
    "inputs": [
        {
            "name": "predict",
            "shape": [1, 4],
            "datatype": "FP32",
            "data": [[5.1, 3.5, 1.4, 0.2]],
        }
    ],
}


MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    ModelFormat.LIGHTGBM: {
        "model_name": ModelFormat.LIGHTGBM,
        "model_version": "v0.1.0",
        "rest_query": LIGHTGBM_REST_INPUT_QUERY,
        "output_type": OutputType.DETERMINISTIC,
    },
    ModelFormat.ONNX: {
        "model_name": ModelFormat.ONNX,
        "model_version": "",
        "rest_query": ONNX_RESNET50_REST_INPUT_QUERY,
        "output_type": OutputType.DETERMINISTIC,
        "s3_model_dir": "resnet-50-onnx",
    },
    ModelFormat.SKLEARN: {
        "model_name": ModelFormat.SKLEARN,
        "model_version": "v1.0.0",
        "rest_query": SKLEARN_REST_INPUT_QUERY,
        "output_type": OutputType.DETERMINISTIC,
    },
    ModelFormat.XGBOOST: {
        "model_name": ModelFormat.XGBOOST,
        "model_version": "v1.0.0",
        "rest_query": XGBOOST_REST_INPUT_QUERY,
        "output_type": OutputType.DETERMINISTIC,
    },
}


MLSERVER_TEMPLATE_MAP: dict[str, str] = {
    AcceleratorType.NVIDIA: RuntimeTemplates.MLSERVER_CUDA,
}

MLSERVER_ACCELERATOR_IDENTIFIER: dict[str, str] = {
    AcceleratorType.NVIDIA: Labels.Nvidia.NVIDIA_COM_GPU,
}

MLSERVER_RUNTIME_NAME_MAP: dict[str, str] = {
    AcceleratorType.NVIDIA: ModelInferenceRuntime.MLSERVER_CUDA_RUNTIME,
}


RESNET50_INFERENCE_REQUEST_COUNT: int = 10
GPU_SPEEDUP_THRESHOLD_RATIO: float = 1.5
