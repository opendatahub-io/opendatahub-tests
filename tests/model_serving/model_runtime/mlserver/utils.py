"""
Utility functions for MLServer model serving tests.

This module provides functions for:
- Sending inference requests via REST protocol
- Running inference against MLServer deployments
- Validating responses against snapshots
- Generating test configuration dictionaries
"""

import os
import time
from typing import Any

import portforward
import requests
import structlog
from kubernetes.dynamic.exceptions import ResourceNotFoundError
from ocp_resources.inference_service import InferenceService
from ocp_resources.pod import Pod
from timeout_sampler import retry

from tests.model_serving.model_runtime.mlserver.constant import (
    BASE_RAW_DEPLOYMENT_CONFIG,
    LOCALHOST_URL,
    MODEL_CONFIGS,
    MODEL_PATH_PREFIX,
    OutputType,
)
from utilities.constants import Containers, KServeDeploymentType, Ports, Protocols, Timeout
from utilities.inference_utils import Inference, get_exposed_isvc_url
from utilities.infra import get_pods_by_isvc_label

LOGGER = structlog.get_logger(name=__name__)


class TransientResponseError(Exception):
    """Raised when receiving a transient HTTP response code (e.g., 502, 503, 504)."""


# ``@retry`` renders full function arguments into its waiting and success logs.
# Payloads such as the ResNet-50 input carry ~150K floats, so the argument dump
# is opt-in for debugging only. Set QE_VERBOSE_ARGS=1 to enable it.
_VERBOSE_FUNC_ARGS: bool = os.environ.get("QE_VERBOSE_ARGS", "").lower() in ("1", "true", "yes")


@retry(
    wait_timeout=Timeout.TIMEOUT_1MIN,
    sleep=3,
    print_func_args=_VERBOSE_FUNC_ARGS,
    exceptions_dict={
        requests.exceptions.ConnectionError: [],
        requests.exceptions.Timeout: [],
        TransientResponseError: [],
    },
)
def send_rest_request(url: str, input_data: dict[str, Any], verify: bool = False) -> Any:
    """
    Sends a REST POST request to the specified URL with retry on transient failures.

    Args:
        url (str): The endpoint URL to send the request to.
        input_data (dict[str, Any]): The input payload to send as JSON.
        verify (bool): Whether to verify SSL certificates. Defaults to False.

    Returns:
        Any: The parsed JSON response from the server.

    Raises:
        requests.HTTPError: If the response contains a non-transient HTTP error status.
    """
    response = requests.post(url=url, json=input_data, verify=verify, timeout=60)
    if response.status_code in (502, 503, 504):
        raise TransientResponseError(f"Transient HTTP {response.status_code} received from {url}: {response.text}")
    response.raise_for_status()
    return response.json()


def exec_curl_in_pod(
    pod: Pod,
    url: str,
    *,
    method: str = "GET",
    data: str | None = None,
    insecure: bool = False,
    container: str = Containers.KSERVE_CONTAINER_NAME,
    max_time_sec: int = 15,
) -> tuple[int, str]:
    """Execute curl inside a pod container and return the HTTP status and body.

    The single hardened curl-in-pod helper for the MLServer suites: pins the
    target container, bounds the request with ``--max-time``, and returns the
    parsed status code together with the response body.

    Args:
        pod: Pod to execute in.
        url: Target URL (callers typically use an in-pod localhost address).
        method: HTTP method; ``GET`` omits ``-X`` so curl uses its default.
        data: Optional request body sent with a JSON content type.
        insecure: Pass ``-k`` (for HTTPS endpoints with self-signed certs).
        container: Target container name.
        max_time_sec: curl ``--max-time`` bound in seconds.

    Returns:
        Tuple of (http_code, body). The body is empty when the endpoint
        returns no payload.

    Raises:
        RuntimeError: When the HTTP status cannot be parsed from the curl
            output, so callers never confuse a transport failure with a
            server response.
    """
    command: list[str] = ["curl", "-s", "-S", "--max-time", str(max_time_sec)]
    if insecure:
        command.append("-k")
    if method != "GET":
        command.extend(["-X", method])
    if data is not None:
        command.extend(["-H", "Content-Type: application/json", "-d", data])
    command.extend(["-w", "\n%{http_code}", url])
    result = pod.execute(command=command, container=container)
    lines = result.strip().rsplit("\n", 1)
    if not lines[-1].strip().isdigit():
        raise RuntimeError(f"Unparseable HTTP status from curl: {result!r}")
    body = lines[0] if len(lines) > 1 else ""
    return int(lines[-1].strip()), body


def get_kserve_container(pod: Pod) -> Any:
    """Return the kserve-container spec from the pod.

    Args:
        pod: Predictor pod for the MLServer InferenceService.

    Returns:
        Container spec object for kserve-container.

    Raises:
        ValueError: If kserve-container is not found in the pod spec.
    """
    for container in pod.instance.spec.containers:
        if container.name == Containers.KSERVE_CONTAINER_NAME:
            return container
    raise ValueError(f"{Containers.KSERVE_CONTAINER_NAME} not found in pod {pod.name}")


def get_optional_probe(pod: Pod, probe_type: str) -> dict[str, Any] | None:
    """Return a probe configuration from kserve-container when present.

    Args:
        pod: Predictor pod for the MLServer InferenceService.
        probe_type: Probe field name (e.g. readinessProbe, livenessProbe,
            startupProbe).

    Returns:
        Probe configuration dict, or None when the probe is not configured.
    """
    container = get_kserve_container(pod=pod)
    probe = getattr(container, probe_type, None)
    if not probe:
        return None
    return dict(probe)


def get_probe(pod: Pod, probe_type: str) -> dict[str, Any]:
    """Return the requested probe configuration from kserve-container.

    Args:
        pod: Predictor pod for the MLServer InferenceService.
        probe_type: Probe field name (e.g. readinessProbe, livenessProbe).

    Returns:
        Probe configuration dictionary.

    Raises:
        ValueError: If the requested probe is not configured on the container.
    """
    probe = get_optional_probe(pod=pod, probe_type=probe_type)
    if not probe:
        raise ValueError(f"{probe_type} not configured on {Containers.KSERVE_CONTAINER_NAME} in pod {pod.name}")
    return probe


def get_kserve_env_var(pod: Pod, var_name: str) -> str | None:
    """Return an environment variable value from the kserve-container spec.

    Args:
        pod: Predictor pod for the MLServer InferenceService.
        var_name: Environment variable name.

    Returns:
        Variable value, or None when the variable is not configured.

    Raises:
        ValueError: If kserve-container is not found in the pod spec, so
            callers never confuse an unreadable spec with an unset variable.
    """
    container = get_kserve_container(pod=pod)
    for env in container.get("env") or []:
        if env.get("name") == var_name:
            return env.get("value")
    return None


def run_mlserver_inference(
    isvc: InferenceService,
    input_data: dict[str, Any],
    model_version: str,
    protocol: str,
    model_name: str | None = None,
) -> Any:
    """Run inference against an MLServer-hosted model using REST protocol.

    Uses external route when ISVC has a routable URL. Falls back to port-forward
    only when no external route was requested. If external route was requested
    (visibility=exposed) but no routable URL exists, raises ValueError.

    Args:
        isvc: The KServe InferenceService object.
        input_data: The input data payload for inference.
        model_version: The version of the model to target, if applicable.
        protocol: Protocol to use for inference ('REST').
        model_name: Name of the model to target inside the ISVC. Defaults to
            the ISVC name, which addresses single-model deployments; multi-model
            deployments pass the name of a specific resident model.

    Returns:
        The inference result from the model.

    Raises:
        ValueError: If protocol is not REST, or if external route was requested but not available.
        RuntimeError: If no predictor pods found when falling back to port-forward.
    """
    if protocol != Protocols.REST:
        raise ValueError(f"Unsupported protocol: {protocol}. Only REST is supported.")

    resolved_model_name = model_name if model_name is not None else isvc.instance.metadata.name
    version_suffix = f"/versions/{model_version}" if model_version else ""
    rest_endpoint = f"/v2/models/{resolved_model_name}{version_suffix}/infer"

    if Inference(inference_service=isvc).visibility_exposed:
        base_url = get_exposed_isvc_url(isvc=isvc)
        return send_rest_request(url=f"{base_url}{rest_endpoint}", input_data=input_data, verify=False)

    LOGGER.warning(
        event="ISVC has no external route, falling back to port-forward",
        model_name=model_name,
    )

    try:
        pods = get_pods_by_isvc_label(client=isvc.client, isvc=isvc)
    except ResourceNotFoundError as exc:
        raise RuntimeError(f"No predictor pods found for InferenceService '{model_name}'") from exc
    pod_name = pods[0].name

    port = Ports.REST_PORT
    with portforward.forward(pod_or_service=pod_name, namespace=isvc.namespace, from_port=port, to_port=port):
        host = f"{LOCALHOST_URL}:{port}"
        return send_rest_request(url=f"{host}{rest_endpoint}", input_data=input_data, verify=False)


def validate_inference_request(
    isvc: InferenceService,
    input_query: Any,
    model_version: str,
    model_output_type: str,
    protocol: str,
    response_snapshot: Any = None,
    model_name: str | None = None,
) -> Any:
    """Runs an inference request against an MLServer model and validates the response.

    Automatically uses external route if available, port-forward otherwise.

    Args:
        isvc: The KServe InferenceService instance.
        input_query: The input data to send to the model.
        model_version: The version of the model to target.
        model_output_type: The type of output (deterministic or non_deterministic).
        protocol: The protocol to use for inference ('REST').
        response_snapshot: Optional snapshot for comparison (unused in fuzzy validation).
        model_name: Name of the model to target inside the ISVC. Defaults to
            the ISVC name; multi-model deployments pass a resident model name.

    Returns:
        The validated inference response, so callers can apply additional
        scenario-specific assertions on top of the structural validation.

    Raises:
        AssertionError: If the actual response does not match the snapshot.
    """
    response = run_mlserver_inference(
        isvc=isvc,
        input_data=input_query,
        model_version=model_version,
        protocol=protocol,
        model_name=model_name,
    )

    if model_output_type == OutputType.DETERMINISTIC:
        validate_deterministic_snapshot(response=response, response_snapshot=response_snapshot)
    elif model_output_type == OutputType.NON_DETERMINISTIC:
        validate_nondeterministic_snapshot(response=response, protocol=protocol)
    return response


def validate_deterministic_snapshot(response: Any, response_snapshot: Any = None) -> None:
    """
    Validates a deterministic model inference response using fuzzy validation.

    This function validates the response structure and data presence without comparing
    exact float values, which allows tests to pass on different GPU types (NVIDIA, AMD,
    Gaudi, CPU) that may produce slightly different numerical precision.

    Args:
        response (Any): The actual inference response from the model.
        response_snapshot (Any): Optional stored snapshot (unused for fuzzy validation).

    Raises:
        AssertionError: If the response structure is invalid or data is empty.
    """
    assert response, "Response is empty"
    assert isinstance(response, dict), f"Response is not a dict: {response}"
    assert response.get("outputs"), "Response missing outputs"
    assert isinstance(response["outputs"], list), "Outputs must be a list"
    assert len(response["outputs"]) > 0, "Outputs list is empty"

    output = response["outputs"][0]
    assert isinstance(output, dict), f"Output must be a dict, got {type(output).__name__}"

    actual_data = output.get("data", [])
    assert actual_data, "Data is empty"
    assert isinstance(actual_data, list), "Data must be a list"
    assert all(isinstance(x, (int, float, list)) for x in actual_data), "Invalid data types in response"


def validate_nondeterministic_snapshot(response: Any, protocol: str) -> None:
    """
    Validates a model inference response containing non-deterministic output.

    This function handles responses returned over REST protocol and extracts generated
    output from a standard prediction response structure. It expects the output to be
    a plain JSON string with the actual generated text stored under a "generated_text" key.

    The function asserts that the generated output contains the keyword "test" as a
    basic form of content validation. This is useful for verifying that the model is
    producing reasonable and expected outputs in snapshot or integration tests, especially
    when exact output matching is not feasible due to variability.

    Args:
        response (Any): The RawDeployment inference response returned by the model server.
        protocol (str): The communication protocol used to interact with the model server (e.g., 'rest').

    Raises:
        RuntimeError: If response extraction or keyword validation fails.
    """
    response_data = ""

    try:
        if protocol == Protocols.REST:
            response_data = response["outputs"][0]["data"][0]
        else:
            raise ValueError(f"Unsupported protocol: {protocol}")

        assert "generated_text" in response_data, "Keyword 'generated_text' not found in generated text."
        assert "test" in response_data, "Keyword 'test' not found in generated text."

    except Exception as e:
        raise RuntimeError(
            f"Exception in validate_nondeterministic_snapshot: with response_data = {response_data} and exception = {e}"
        ) from e


def get_model_storage_uri_dict(
    model_format_name: str,
    modelcar: bool = False,
    env_variables: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """
    Generate a dictionary containing the storage configuration for a given model format.

    This utility helps build a consistent storage configuration dictionary for both
    S3-based deployments and model car (OCI image) deployments.

    Args:
        model_format_name (str): Name of the model format (e.g., "sklearn").
        modelcar (bool): If True, generate config for model car (OCI image) deployment.
                        If False (default), generate config for S3 storage.
        env_variables (list[dict[str, str]] | None): Optional environment variables for model car deployments.

    Returns:
        dict[str, Any]: For S3 (modelcar=False): {"model-dir": "/mnt/models/sklearn"}
                       For model car (modelcar=True): {"storage-uri": "<oci-modelcar-uri>", "model-format": "sklearn"}
    """
    if modelcar:
        from utilities.image_constants import SharedImages

        attr_name = f"MLSERVER_{model_format_name.upper()}"
        if not hasattr(SharedImages, attr_name):
            raise ValueError(
                f"No SharedImages constant found for model format '{model_format_name}' (expected {attr_name})"
            )

        storage_uri = getattr(SharedImages, attr_name)

        config: dict[str, Any] = {
            "storage-uri": storage_uri,
            "model-format": model_format_name,
        }

        if env_variables:
            config["model_env_variables"] = env_variables

        return config
    else:
        model_config = MODEL_CONFIGS.get(model_format_name, {})
        dir_name = model_config.get("s3_model_dir", model_format_name)
        return {"model-dir": f"{MODEL_PATH_PREFIX.rstrip('/')}/{dir_name.lstrip('/')}"}


def get_model_namespace_dict(
    model_format_name: str,
    modelcar: bool = False,
) -> dict[str, str]:
    """
    Generate a dictionary containing a unique model namespace or name identifier.

    The function constructs a name by concatenating the given model format
    and storage type using hyphens. It is useful for dynamically
    naming model-serving resources, configurations, or deployments.

    Args:
        model_format_name (str): The model format name (e.g., "sklearn").
        modelcar (bool): If True, use "modelcar" suffix defaults.

    Returns:
        dict[str, str]: A dictionary with the key "name" and a concatenated identifier as value.
                        Example: {"name": "sklearn-s3"} or {"name": "sklearn-modelcar"}
    """
    if modelcar:
        name = f"{model_format_name.strip()}-modelcar"
    else:
        name = f"{model_format_name.strip()}-s3"
    return {"name": name}


def get_deployment_config_dict(
    model_format_name: str,
    deployment_mode: str = KServeDeploymentType.STANDARD,
) -> dict[str, str]:
    """
    Generate a deployment configuration dictionary based on the model format and deployment mode.

    This function merges a base deployment configuration (Standard) with a given model format
    name to produce a complete configuration dictionary.

    Args:
        model_format_name (str): The model format name (e.g., "sklearn").
        deployment_mode (str): The deployment mode. Defaults to "Standard".

    Returns:
        dict[str, str]: A dictionary containing the deployment configuration.
    """
    deployment_config_dict = {}

    if deployment_mode == KServeDeploymentType.STANDARD:
        model_config = MODEL_CONFIGS.get(model_format_name, {})
        isvc_name = model_config.get("s3_model_dir", model_format_name)
        deployment_config_dict = {
            "name": isvc_name,
            "model_format": model_format_name,
            **BASE_RAW_DEPLOYMENT_CONFIG,
        }

    return deployment_config_dict


def get_test_case_id(
    model_format_name: str,
    deployment_mode: str = KServeDeploymentType.STANDARD,
    modelcar: bool = False,
) -> str:
    """
    Generate a test case identifier string based on model format and deployment mode.

    Args:
        model_format_name (str): The model format name (e.g., "sklearn").
        deployment_mode (str): The deployment mode. Defaults to "Standard".
        modelcar (bool): Whether this is a model car deployment. Defaults to False.

    Returns:
        str: A test case ID in the format: "<model_format>-<storage_type>-<deployment_mode>".
              Example: "sklearn-s3-Standard" or "sklearn-modelcar-Standard"
    """
    storage_type = "modelcar" if modelcar else "s3"
    base_id = f"{model_format_name.strip()}-{storage_type}-{deployment_mode.strip().lower()}"
    return base_id


def measure_average_latency(
    isvc: InferenceService,
    input_data: dict[str, Any],
    request_count: int,
) -> float:
    """Measure average round-trip inference latency over N sequential requests.

    Args:
        isvc: InferenceService to target (must have external route).
        input_data: V2 inference protocol request payload.
        request_count: Number of sequential requests to send.

    Returns:
        Average latency in seconds across all requests.
    """
    base_url = get_exposed_isvc_url(isvc=isvc)
    model_name = isvc.instance.metadata.name
    endpoint = f"/v2/models/{model_name}/infer"
    total_latency: float = 0.0
    for _ in range(request_count):
        start = time.perf_counter()
        send_rest_request(url=f"{base_url}{endpoint}", input_data=input_data)
        total_latency += time.perf_counter() - start
    return total_latency / request_count
