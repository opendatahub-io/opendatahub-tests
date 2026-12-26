"""Utilities for MLServer readiness and liveness probe validation."""

from typing import Any

from ocp_resources.pod import Pod

from tests.model_serving.model_runtime.mlserver.utils import (
    exec_curl_in_pod,
)
from utilities.constants import Ports

MLSERVER_READINESS_PROBE: dict[str, Any] = {
    "httpGet": {"path": "/v2/health/ready", "port": Ports.REST_PORT, "scheme": "HTTP"},
    "initialDelaySeconds": 120,
    "periodSeconds": 10,
    "timeoutSeconds": 10,
    "failureThreshold": 30,
}

MLSERVER_LIVENESS_PROBE: dict[str, Any] = {
    "httpGet": {"path": "/v2/health/live", "port": Ports.REST_PORT, "scheme": "HTTP"},
    "initialDelaySeconds": 180,
    "periodSeconds": 30,
    "timeoutSeconds": 10,
    "failureThreshold": 20,
}


def resolve_http_get(probe: dict[str, Any] | None, *, default_port: int = Ports.REST_PORT) -> dict[str, Any]:
    """Map a Kubernetes probe spec to an HTTP GET target for in-pod health checks.

    When httpGet is absent, fall back to the standard MLServer REST port and /v2/health/ready path.
    """
    if probe:
        if http_get := probe.get("httpGet"):
            return dict(http_get)
        if tcp_socket := probe.get("tcpSocket"):
            port = tcp_socket.get("port", default_port)
            return {"path": "/v2/health/ready", "port": port, "scheme": "HTTP"}
    return {"path": "/v2/health/ready", "port": default_port, "scheme": "HTTP"}


def exec_http_probe(pod: Pod, http_get: dict[str, Any]) -> str:
    """Execute an HTTP GET probe inside the pod and return the status code.

    Args:
        pod: Predictor pod for the MLServer InferenceService.
        http_get: httpGet block from a readiness or liveness probe.

    Returns:
        HTTP status code as a string (e.g. "200").

    Raises:
        ValueError: If http_get is missing required fields.
    """
    path = http_get.get("path")
    port = http_get.get("port")
    if not path or port is None:
        raise ValueError(f"httpGet probe missing path or port: {http_get!r}")

    scheme = http_get.get("scheme", "HTTP")
    url = f"{'https' if scheme == 'HTTPS' else 'http'}://localhost:{port}{path}"
    status_code, _ = exec_curl_in_pod(pod=pod, url=url, insecure=scheme == "HTTPS")
    return str(status_code)


def exec_mlserver_health_check(pod: Pod, http_get: dict[str, Any]) -> str:
    """Execute health check probe on MLServer pod using the configured probe path."""
    return exec_http_probe(pod=pod, http_get=http_get)
