"""Constants for MLServer multi-model serving tests.

S3 path prefixes map to directories under a single dedicated namespace,
``mlserver/multi_model_repository``, in the shared QE S3 bucket, pre-staged
via the standard QE population process. One subdirectory per scenario keeps
each resident-model set deterministic and isolated, separate from the
single-model layout the s3/pvc/probes/upgrade/gpu suites consume under
``MODEL_PATH_PREFIX`` (``mlserver/model_repository``) in ``mlserver/constant.py``.
"""

from __future__ import annotations

import os
from typing import Any

from utilities.constants import Timeout

# ---------------------------------------------------------------------------
# S3 path prefixes
# ---------------------------------------------------------------------------
S3_PATH_10_MODEL: str = "mlserver/multi_model_repository/resident_set"
S3_PATH_MULTI_VERSION: str = "mlserver/multi_model_repository/multi_version"
S3_PATH_ONE_FAILED: str = "mlserver/multi_model_repository/one_failed_model"
S3_PATH_MALFORMED: str = "mlserver/multi_model_repository/malformed_settings"
S3_PATH_UNSUPPORTED_IMPL: str = "mlserver/multi_model_repository/unsupported_impl"
S3_PATH_MISSING_ARTIFACT: str = "mlserver/multi_model_repository/missing_artifact"

# ---------------------------------------------------------------------------
# PVC sizes
# ---------------------------------------------------------------------------
MULTI_MODEL_PVC_SIZE: str = "10Gi"
STORAGE_EXHAUSTION_PVC_SIZE: str = "1Mi"

# ---------------------------------------------------------------------------
# Namespace names
# ---------------------------------------------------------------------------
MULTI_MODEL_E2E_NS: str = "multi-model-e2e"
MULTI_MODEL_NEG_NS: str = "multi-model-neg"
MULTI_MODEL_NFR_NS: str = "multi-model-nfr"
MULTI_MODEL_UPG_NS: str = "multi-model-upg"

# ---------------------------------------------------------------------------
# Model lists and counts
# ---------------------------------------------------------------------------
EXPECTED_MODEL_COUNT: int = 10
MODEL_NAMES: list[str] = [
    "sklearn-iris-1",
    "sklearn-iris-2",
    "xgb-classifier-1",
    "xgb-classifier-2",
    "lgbm-classifier-1",
    "lgbm-classifier-2",
    "onnx-iris-1",
    "onnx-iris-2",
    "sklearn-iris-3",
    "onnx-iris-3",
]
CONCURRENT_MODELS: list[str] = [
    "sklearn-iris-1",
    "xgb-classifier-1",
    "lgbm-classifier-1",
    "onnx-iris-1",
    "sklearn-iris-3",
]

# ---------------------------------------------------------------------------
# Shared payloads
# ---------------------------------------------------------------------------
MALFORMED_PAYLOAD: dict[str, Any] = {
    "inputs": [
        {
            "name": "predict",
            "shape": [1, 99],
            "datatype": "FP32",
            "data": [[1.0]],
        }
    ]
}

# ---------------------------------------------------------------------------
# Timing constants
# ---------------------------------------------------------------------------
ISVC_READY_TIMEOUT_SEC: int = Timeout.TIMEOUT_5MIN
STARTUP_MEASUREMENT_TIMEOUT_SEC: int = Timeout.TIMEOUT_5MIN
POLL_INTERVAL_SEC: int = 5
MODEL_STABILITY_WAIT_SEC: int = 300
POD_SCHEDULE_TIMEOUT_SEC: int = Timeout.TIMEOUT_2MIN
RESOURCE_EXHAUSTION_OBSERVE_SEC: int = 180
CREDENTIAL_FAILURE_TIMEOUT_SEC: int = Timeout.TIMEOUT_2MIN

# ---------------------------------------------------------------------------
# NFR constants
# ---------------------------------------------------------------------------
SINGLE_MODEL_COUNT: int = 1
MULTI_MODEL_COUNT: int = 10

# TC-NFR-002 fleet sizing: the fleet scales to free cluster capacity between
# FLEET_SINGLE_MIN and FLEET_SINGLE_MAX while preserving the single:multi
# ratio; below the minimum the test fails loudly (never skips silently).
FLEET_SINGLE_MIN: int = 10
FLEET_SINGLE_MAX: int = 50
FLEET_RATIO: int = 10
# Safety margin applied to measured free capacity (allocatable minus active
# pod requests); the measurement is precise so the margin stays small.
FLEET_CAPACITY_MARGIN: float = 0.9
# Per-pod scheduling overhead on top of the ISVC request: the kube-rbac-proxy
# sidecar on raw deployments. The storage-initializer init container is covered
# by the scheduler's max(sum(init), sum(containers)) semantics and adds nothing.
FLEET_SIDECAR_CPU_OVERHEAD_M: int = 100
FLEET_SIDECAR_MEM_OVERHEAD_MIB: int = 64

# Fleet resource profile (FLEET_RESOURCE_PROFILE env var):
# - "production" (default): both fleets use the suite-standard PREDICT_RESOURCES
#   (1 CPU / 2Gi) — the conservative profile every other ISVC in the suite uses,
#   so the efficiency evidence represents standard deployments.
# - "compact": measured-need sizing (iris-class single-model pods idle at
#   ~3m CPU / ~420Mi RSS), letting fuller fleets fit capacity-constrained
#   clusters. The active profile is recorded with the capacity plan so the
#   evidence states its basis.
FLEET_RESOURCE_PROFILE: str = os.environ.get("FLEET_RESOURCE_PROFILE", "production").lower()
FLEET_COMPACT_SINGLE_RESOURCES: dict[str, dict[str, str]] = {
    "requests": {"cpu": "100m", "memory": "512Mi"},
    "limits": {"cpu": "500m", "memory": "1Gi"},
}
FLEET_COMPACT_MULTI_RESOURCES: dict[str, dict[str, str]] = {
    "requests": {"cpu": "200m", "memory": "768Mi"},
    "limits": {"cpu": "1", "memory": "2Gi"},
}
FLEET_READY_TIMEOUT_SEC: int = Timeout.TIMEOUT_15MIN
FLEET_POLL_INTERVAL_SEC: int = 15
FLEET_SINGLE_LABEL: dict[str, str] = {"app": "single-model-bench"}
FLEET_SINGLE_LABEL_SELECTOR: str = "app=single-model-bench"
FLEET_MULTI_LABEL: dict[str, str] = {"app": "multi-model-bench"}
FLEET_MULTI_LABEL_SELECTOR: str = "app=multi-model-bench"

V2_LOAD_PATH: str = "/v2/repository/models/{model_name}/load"
V2_UNLOAD_PATH: str = "/v2/repository/models/{model_name}/unload"
V2_INFER_PATH: str = "/v2/models/{model_name}/infer"
