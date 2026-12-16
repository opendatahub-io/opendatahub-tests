"""
Utility functions for LLM Deployment (LLMD) tests.

This module provides helper functions for LLMD test operations using ocp_resources.
Follows the established model server utils pattern for consistency.
"""

import json
import re
import time
from pathlib import Path
from typing import Any, NamedTuple

import structlog
from _pytest.fixtures import FixtureRequest
from kubernetes.client.exceptions import ApiException
from kubernetes.dynamic import DynamicClient
from ocp_resources.event import Event
from ocp_resources.node import Node
from ocp_resources.pod import Pod
from ocp_resources.prometheus import Prometheus
from pyhelper_utils.shell import run_command
from timeout_sampler import TimeoutExpiredError, retry
from urllib3.exceptions import HTTPError

from tests.model_serving.model_server.llmd.constants import LLMD_TESTS_DETECTED_ACCELERATORS
from tests.model_serving.model_server.utils import assert_service_account_exists, wait_for_cleared_predicate
from utilities.certificates_utils import get_ca_bundle
from utilities.constants import Timeout
from utilities.general import collect_pod_information
from utilities.infra import get_dsci_applications_namespace
from utilities.jira import is_jira_issue_open
from utilities.llmd_constants import LLMEndpoint
from utilities.llmd_utils import get_llm_inference_url
from utilities.monitoring import get_metrics_value
from utilities.resources.llm_inference_service import LLMInferenceService
from utilities.resources.llm_inference_service_config import LLMInferenceServiceConfig

LOGGER = structlog.get_logger(name=__name__)
AUTH_DIAGNOSTIC_HEADERS = {"content-type", "server", "x-ext-auth-reason", "x-request-id"}


def detect_accelerators(client: DynamicClient) -> list[dict[str, Any]]:
    """Detect accelerator resources available on cluster worker nodes.

    Returns:
        List of dicts, one per accelerator node with node name and resources.
        Example: [{"name": "worker-0", "resources": {"amd.com/gpu": 8}}]
    """
    accelerators: list[dict[str, Any]] = []
    for node in Node.get(client=client, label_selector="node-role.kubernetes.io/worker"):
        allocatable = node.instance.status.allocatable or {}
        node_accelerators = {
            resource: int(allocatable[resource])
            for resource in LLMD_TESTS_DETECTED_ACCELERATORS
            if int(allocatable.get(resource, 0)) > 0
        }
        if node_accelerators:
            accelerators.append({"name": node.name, "resources": node_accelerators})

    return accelerators


class LLMInferenceServiceConfigDetails(NamedTuple):
    name: str
    accelerators: list[str]
    topologies: list[str]


class BaseRefsResult(NamedTuple):
    matched: str | None
    configs: list[LLMInferenceServiceConfigDetails]
    namespace: str


def find_matching_llminferenceserviceconfig(
    client: DynamicClient,
    accelerator: str | None,
    topology: str,
    name_regex: str = "",
) -> BaseRefsResult:
    """Find an LLMInferenceServiceConfig matching topology and accelerator/name filters.

    Lists CRs in the DSCI applications namespace, filters by
    ``opendatahub.io/recommended-accelerators`` and
    ``opendatahub.io/supported-topologies`` annotations.

    Args:
        client: Kubernetes dynamic client.
        accelerator: The k8s accelerator resource name (e.g. ``nvidia.com/gpu``).
            If None, match configs with no recommended accelerators (an empty
            ``opendatahub.io/recommended-accelerators`` list).
        topology: The deployment topology to match (e.g. ``workload-single-node``).
        name_regex: Optional regex to filter CR names (e.g. ``.*fast-1$``).

    Returns:
        BaseRefsResult with the matched CR name (or None), CR details, and near misses.
    """
    namespace = get_dsci_applications_namespace(client=client)

    llminferenceserviceconfigs = []
    for cr in LLMInferenceServiceConfig.get(client=client, namespace=namespace):
        annotations = cr.instance.metadata.get("annotations") or {}
        llminferenceserviceconfigs.append(
            LLMInferenceServiceConfigDetails(
                name=cr.name,
                accelerators=json.loads(annotations.get("opendatahub.io/recommended-accelerators", "[]")),
                topologies=json.loads(annotations.get("opendatahub.io/supported-topologies", "[]")),
            )
        )

    matched = None

    for llmisvcconfig in llminferenceserviceconfigs:
        if name_regex and not re.search(name_regex, llmisvcconfig.name):
            continue

        if accelerator is None:
            if llmisvcconfig.accelerators:
                continue
        elif accelerator not in llmisvcconfig.accelerators:
            continue

        if topology not in llmisvcconfig.topologies:
            continue

        matched = llmisvcconfig.name
        break

    return BaseRefsResult(matched=matched, configs=llminferenceserviceconfigs, namespace=namespace)


def ns_from_file(file: str) -> str:
    """Derive namespace name from test filename.

    Example: __file__ of test_llmd_smoke.py → "llmd-smoke"
    """
    return Path(file).stem.removeprefix("test_").replace("_", "-")[:63]


def wait_for_llmisvc(llmisvc: LLMInferenceService, timeout: int = 300) -> None:
    """Wait for an LLMInferenceService to become Ready with failure diagnostics.

    Args:
        llmisvc: Service whose Ready condition is required.
        timeout: Maximum time in seconds to wait for readiness.

    Raises:
        AssertionError: If the service does not become Ready before ``timeout``.
    """
    try:
        llmisvc.wait_for_condition(
            condition="Ready",
            status="True",
            timeout=timeout,
        )
    except TimeoutExpiredError as error:
        diagnostics = _llmisvc_readiness_diagnostics(llmisvc=llmisvc)
        LOGGER.error(diagnostics)
        raise AssertionError(
            f"LLMInferenceService {llmisvc.namespace}/{llmisvc.name} did not become Ready within {timeout}s."
            f"\n{diagnostics}"
        ) from error
    LOGGER.info(f"LLMInferenceService {llmisvc.name} is Ready in namespace {llmisvc.namespace}")


def wait_for_llmisvc_pods_ready(
    client: DynamicClient,
    llmisvc: LLMInferenceService,
    timeout: int = 30,
) -> None:
    """Wait for all LLMISVC pods (workload + router-scheduler) to be Ready."""
    pods = list(
        Pod.get(
            client=client,
            namespace=llmisvc.namespace,
            label_selector=(
                f"{Pod.ApiGroup.APP_KUBERNETES_IO}/part-of=llminferenceservice,"
                f"{Pod.ApiGroup.APP_KUBERNETES_IO}/name={llmisvc.name}"
            ),
        )
    )
    LOGGER.info(f"Waiting for {len(pods)} pod(s) to be Ready for {llmisvc.name}")
    for pod in pods:
        pod.wait_for_condition(condition="Ready", status="True", timeout=timeout)
        LOGGER.info(f"Pod {pod.name} is Ready")


def _build_chat_body(model_name: str, prompt: str, max_tokens: int = LLMEndpoint.DEFAULT_MAX_TOKENS) -> str:
    """Build OpenAI chat completion request body."""
    return json.dumps({
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": LLMEndpoint.DEFAULT_TEMPERATURE,
        "stream": False,
    })


def _resolve_ca_cert(client: DynamicClient) -> str:
    """Get CA cert path for TLS verification. Returns path or empty string."""
    try:
        return get_ca_bundle(client=client, deployment_mode="raw")
    except Exception:  # noqa: BLE001
        return ""


def _curl_request_with_headers(
    method: str,
    url: str,
    body: str | None = None,
    token: str | None = None,
    ca_cert: str | None = None,
    timeout: int = LLMEndpoint.DEFAULT_TIMEOUT,
) -> tuple[int, str, dict[str, str]]:
    """Execute an HTTP request via curl and return selected safe response headers."""
    cmd = [
        "curl",
        "-s",
        "-w",
        "\n%{http_code}",
        "-H",
        "Accept: application/json",
        "--max-time",
        str(timeout),
    ]
    if body is not None:
        cmd.extend(["-X", "POST", "-H", "Content-Type: application/json", "-d", body])
    if token:
        cmd.extend(["-H", f"Authorization: Bearer {token}"])
    if ca_cert:
        cmd.extend(["--cacert", ca_cert])
    else:
        cmd.append("--insecure")
    cmd.append(url)

    if body is not None:
        _log_curl_command(url=url, body=body, token=bool(token), ca_cert=ca_cert)
    else:
        LOGGER.info(f"{method} {url}")

    cmd.extend(["--dump-header", "/dev/stderr"])
    _, stdout, stderr = run_command(command=cmd, verify_stderr=False, check=False, hide_log_command=True)
    if not stdout.strip():
        raise ConnectionError(f"curl {method} failed with no output: {stderr}")

    parts = stdout.rsplit("\n", 1)
    response_body = parts[0] if len(parts) > 1 else ""
    try:
        status_code = int(parts[-1].strip())
    except ValueError:
        status_code = 0
    response_headers = {
        header_name.lower(): header_value.strip()
        for line in stderr.splitlines()
        for header_name, separator, header_value in [line.partition(":")]
        if separator and header_name.lower() in AUTH_DIAGNOSTIC_HEADERS
    }
    return status_code, response_body, response_headers


def _curl_request(
    method: str,
    url: str,
    body: str | None = None,
    token: str | None = None,
    ca_cert: str | None = None,
    timeout: int = LLMEndpoint.DEFAULT_TIMEOUT,
) -> tuple[int, str]:
    """Execute an HTTP request via curl. Returns (status_code, response_body)."""
    status_code, response_body, _ = _curl_request_with_headers(
        method=method,
        url=url,
        body=body,
        token=token,
        ca_cert=ca_cert,
        timeout=timeout,
    )
    return status_code, response_body


def _curl_post(
    url: str,
    body: str,
    token: str | None = None,
    ca_cert: str | None = None,
    timeout: int = LLMEndpoint.DEFAULT_TIMEOUT,
) -> tuple[int, str]:
    """POST to URL via curl. Returns (status_code, response_body)."""
    return _curl_request(method="POST", url=url, body=body, token=token, ca_cert=ca_cert, timeout=timeout)


def _curl_post_with_headers(
    url: str,
    body: str,
    token: str | None = None,
    ca_cert: str | None = None,
    timeout: int = LLMEndpoint.DEFAULT_TIMEOUT,
) -> tuple[int, str, dict[str, str]]:
    """POST to URL via curl and return selected safe response headers."""
    return _curl_request_with_headers(
        method="POST",
        url=url,
        body=body,
        token=token,
        ca_cert=ca_cert,
        timeout=timeout,
    )


def _curl_get(
    url: str,
    token: str | None = None,
    ca_cert: str | None = None,
    timeout: int = LLMEndpoint.DEFAULT_TIMEOUT,
) -> tuple[int, str]:
    """GET a URL via curl. Returns (status_code, response_body)."""
    return _curl_request(method="GET", url=url, token=token, ca_cert=ca_cert, timeout=timeout)


def get_vllm_version(
    llmisvc: LLMInferenceService,
    token: str | None = None,
    insecure: bool = True,
) -> str:
    """Query the vLLM /version endpoint and return the version string.

    Args:
        llmisvc: The LLMInferenceService to query.
        token: Optional bearer token for authentication.
        insecure: Skip TLS verification (default True).

    Returns:
        The vLLM version string (e.g. "0.8.5").

    Raises:
        ValueError: If the response cannot be parsed or the endpoint returns an error.
    """
    base_url = get_llm_inference_url(llm_service=llmisvc)
    url = base_url + "/version"
    ca_cert = None if insecure else _resolve_ca_cert(llmisvc.client)

    LOGGER.info(f"Querying vLLM version from {llmisvc.name} at {url}")
    status_code, response_body = _curl_get(url=url, token=token, ca_cert=ca_cert)
    if status_code != 200:
        raise ValueError(f"vLLM /version returned {status_code}: {response_body}")

    try:
        data: dict[str, Any] = json.loads(response_body)
        version = data["version"]
        if not isinstance(version, str):
            raise TypeError(f"Expected version to be str, got {type(version).__name__}")
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise ValueError(f"Failed to parse vLLM version response: {e}\nBody: {response_body[:500]}") from e

    LOGGER.info(f"vLLM version for {llmisvc.name}: {version}")
    return version


def get_llmd_model_name(llmisvc: LLMInferenceService) -> str:
    """Read model name from spec.model.name, falling back to the resource name."""
    return llmisvc.instance.spec.model.get("name", llmisvc.name)


def _send_chat_completions(
    llmisvc: LLMInferenceService,
    prompt: str,
    token: str | None = None,
    insecure: bool = True,
    inference_base_url: str | None = None,
    request_model_name: str | None = None,
    capture_response_headers: bool = False,
) -> tuple[int, str, dict[str, str]]:
    """Send a chat completion request and optionally capture safe response headers.

    This internal helper keeps direct LLM-d request behavior unchanged while allowing
    MaaS tests to report Authorino's diagnostic response headers.
    """
    base_url = inference_base_url or get_llm_inference_url(llm_service=llmisvc)
    url = base_url + LLMEndpoint.CHAT_COMPLETIONS
    model_name = request_model_name or get_llmd_model_name(llmisvc=llmisvc)
    body = _build_chat_body(model_name=model_name, prompt=prompt)
    ca_cert = None if insecure else _resolve_ca_cert(llmisvc.client)

    LOGGER.info(f"Sending inference request to {llmisvc.name} — URL: {url}, Model: {model_name}")
    if capture_response_headers:
        status_code, response_body, response_headers = _curl_post_with_headers(
            url=url,
            body=body,
            token=token,
            ca_cert=ca_cert,
        )
    else:
        status_code, response_body = _curl_post(url=url, body=body, token=token, ca_cert=ca_cert)
        response_headers = {}
    safe_response_body = response_body.replace(token, "***REDACTED***") if token else response_body
    LOGGER.info(f"Inference response — status={status_code}\n{safe_response_body}")
    return status_code, response_body, response_headers


def send_chat_completions(
    llmisvc: LLMInferenceService,
    prompt: str,
    token: str | None = None,
    insecure: bool = True,
    inference_base_url: str | None = None,
    request_model_name: str | None = None,
) -> tuple[int, str]:
    """Send a chat completion request.

    Args:
        llmisvc: The LLMInferenceService that supplies the model identity.
        prompt: The user prompt sent in the request.
        token: Optional bearer token for authentication.
        insecure: Skip TLS verification when using the service endpoint.
        inference_base_url: Optional OpenAI-compatible base URL. When supplied,
            requests use it instead of the LLMInferenceService's direct endpoint.
        request_model_name: Optional model value for the OpenAI request body. Defaults
            to the model configured on the LLMInferenceService.

    Returns:
        Tuple of HTTP status code and response body.
    """
    status_code, response_body, _ = _send_chat_completions(
        llmisvc=llmisvc,
        prompt=prompt,
        token=token,
        insecure=insecure,
        inference_base_url=inference_base_url,
        request_model_name=request_model_name,
    )
    return status_code, response_body


def send_chat_completions_with_response_headers(
    llmisvc: LLMInferenceService,
    prompt: str,
    token: str | None = None,
    insecure: bool = True,
    inference_base_url: str | None = None,
    request_model_name: str | None = None,
) -> tuple[int, str, dict[str, str]]:
    """Send a chat completion request and return safe response headers for diagnostics."""
    return _send_chat_completions(
        llmisvc=llmisvc,
        prompt=prompt,
        token=token,
        insecure=insecure,
        inference_base_url=inference_base_url,
        request_model_name=request_model_name,
        capture_response_headers=True,
    )


def _build_completions_body(model_name: str, prompt: str, max_tokens: int = LLMEndpoint.DEFAULT_MAX_TOKENS) -> str:
    """Build OpenAI completions request body (non-chat)."""
    return json.dumps({
        "model": model_name,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": LLMEndpoint.DEFAULT_TEMPERATURE,
        "stream": False,
    })


def send_completions(
    llmisvc: LLMInferenceService,
    prompt: str,
    token: str | None = None,
    insecure: bool = True,
) -> tuple[int, str]:
    """Send a completions request to /v1/completions.

    Args:
        llmisvc: The LLMInferenceService to send the request to.
        prompt: The prompt text.
        token: Optional bearer token for authentication.
        insecure: Skip TLS verification (default True).

    Returns:
        Tuple of (status_code, response_body).
    """
    base_url = get_llm_inference_url(llm_service=llmisvc)
    url = base_url + LLMEndpoint.COMPLETIONS
    model_name = get_llmd_model_name(llmisvc=llmisvc)
    body = _build_completions_body(model_name=model_name, prompt=prompt)
    ca_cert = None if insecure else _resolve_ca_cert(llmisvc.client)

    LOGGER.info(f"Sending completions request to {llmisvc.name} — URL: {url}, Model: {model_name}")
    status_code, response_body = _curl_post(url=url, body=body, token=token, ca_cert=ca_cert)
    LOGGER.info(f"Completions response — status={status_code}\n{response_body}")
    return status_code, response_body


def parse_completion_text(response_body: str) -> str:
    """Extract completion text from a chat completion response."""
    try:
        data = json.loads(response_body)
        return data["choices"][0]["message"]["content"]
    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as e:
        raise ValueError(f"Failed to parse completion response: {e}\nBody: {response_body[:500]}") from e


def parse_prompt_tokens(response_body: str) -> int:
    """Extract prompt_tokens from an inference response's usage field.

    Args:
        response_body: JSON response body from a chat completion or completion request.

    Returns:
        Number of prompt tokens reported by the model.
    """
    try:
        data = json.loads(response_body)
        return data["usage"]["prompt_tokens"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise ValueError(f"Failed to parse prompt_tokens: {e}\nBody: {response_body[:500]}") from e


@retry(wait_timeout=120, sleep=10, exceptions_dict={AssertionError: []}, print_log=False)
def assert_kv_transfer(
    prometheus: Prometheus,
    unprivileged_client: DynamicClient,
    llmisvc: LLMInferenceService,
    expected_transferred_tokens: int,
    num_requests: int,
) -> bool:
    """Assert P/D KV transfer metrics match expected values.

    In Prefill/Decode disaggregation, the prefill engine computes all prompt tokens
    locally and transfers the KV cache to the decode engine via NIXL. The decode
    engine receives all tokens externally and reports 0 local compute.

    Note: the decode engine actually recomputes 1 token per request for the forward
    pass, but vLLM 0.21+ has a metrics bug where this is not reflected in the
    local_compute counter (the metric snapshot is taken before the recomputation).

    Expected metric values on kserve_vllm:prompt_tokens_by_source_total:
    - prefill pod, source=local_compute: all prompt tokens (prefill did the work)
    - prefill pod, source=external_kv_transfer: 0 (prefill never receives KV)
    - decode pod, source=external_kv_transfer: all prompt tokens (received from prefill)
    - decode pod, source=local_compute: 0 (see note above about vLLM metrics bug)

    Args:
        prometheus: Prometheus client for querying metrics.
        unprivileged_client: DynamicClient instance.
        llmisvc: The LLMInferenceService under test.
        expected_transferred_tokens: sum of prompt_tokens from all responses.
        num_requests: number of requests sent (unused, kept for future upstream fix).

    Returns:
        True when all assertions pass (required by @retry to stop retrying).
    """
    prompt_tokens_by_source_total_metric = "kserve_vllm:prompt_tokens_by_source_total"

    decode_pod = get_llmd_pod_by_role(client=unprivileged_client, llmisvc=llmisvc, role="decode")
    prefill_pod = get_llmd_pod_by_role(client=unprivileged_client, llmisvc=llmisvc, role="prefill")

    def _query(pod_name: str, source: str) -> float:
        query = (
            f"{prompt_tokens_by_source_total_metric}"
            f'{{namespace="{llmisvc.namespace}",pod="{pod_name}",source="{source}"}}'
        )
        raw = get_metrics_value(prometheus=prometheus, metrics_query=query)
        LOGGER.info(f"PromQL: {query} → {raw}")
        return float(raw or 0)

    decode_kv = _query(pod_name=decode_pod.name, source="external_kv_transfer")
    decode_local = _query(pod_name=decode_pod.name, source="local_compute")
    prefill_compute = _query(pod_name=prefill_pod.name, source="local_compute")
    prefill_kv = _query(pod_name=prefill_pod.name, source="external_kv_transfer")

    LOGGER.info(
        f"KV transfer metrics — "
        f"decode.external_kv_transfer={decode_kv}, "
        f"decode.local_compute={decode_local}, "
        f"prefill.local_compute={prefill_compute}, "
        f"prefill.external_kv_transfer={prefill_kv}, "
        f"expected_transferred_tokens={expected_transferred_tokens}"
    )

    assert decode_kv == expected_transferred_tokens, (
        f"decode.external_kv_transfer={decode_kv} != expected {expected_transferred_tokens}"
    )
    # In P/D mode the decode engine receives ALL prompt tokens via KV transfer from
    # the prefill engine. It then recomputes 1 token locally to run a forward pass
    # for sampling. However, vLLM 0.21+ has a metrics bug: the metric snapshot is
    # taken BEFORE that recomputation happens, so local_compute reports 0 instead
    # of 1 per request. The actual model behavior is correct — only the metric is wrong.
    assert decode_local == 0, (
        f"decode.local_compute={decode_local} != 0 (vLLM 0.21+ does not count the recomputed token in PD mode metrics)"
    )
    assert prefill_compute == expected_transferred_tokens, (
        f"prefill.local_compute={prefill_compute} != expected {expected_transferred_tokens}"
    )
    assert prefill_kv == 0, f"Prefill pod should not receive KV transfers (got {prefill_kv})"
    return True


def get_llmd_pod_by_role(
    client: DynamicClient,
    llmisvc: LLMInferenceService,
    role: str,
) -> Pod:
    """Get the workload pod with a specific llm-d.ai/role label.

    Args:
        client: DynamicClient instance.
        llmisvc: The LLMInferenceService to get the pod for.
        role: Pod role label value (decode or prefill).

    Returns:
        The matching Pod object.

    Raises:
        RuntimeError: If no pod with the given role is found.
    """
    for pod in Pod.get(
        client=client,
        namespace=llmisvc.namespace,
        label_selector=(
            f"{Pod.ApiGroup.APP_KUBERNETES_IO}/part-of=llminferenceservice,"
            f"{Pod.ApiGroup.APP_KUBERNETES_IO}/name={llmisvc.name},"
            f"llm-d.ai/role={role}"
        ),
    ):
        return pod
    raise RuntimeError(f"No pod with role={role} for {llmisvc.name} in {llmisvc.namespace}")


def get_llmd_inference_pool_pods(
    client: DynamicClient,
    llmisvc: LLMInferenceService,
) -> list[Pod]:
    """Get pods selected by the InferencePool for an LLMInferenceService.

    The InferencePool uses the label selector kserve.io/component=workload
    to route traffic from the scheduler to model-serving pods. Only pods
    with this label receive inference requests.

    In single-node deployments, every Deployment pod (1 or more replicas)
    has this label — all of them are InferencePool members.
    In single-node P/D, both the main and prefill Deployment pods have it.
    In multinode (LWS) deployments, only the leader pod has it — worker
    pods are headless data-parallel participants and are not pool members.

    Args:
        client: Kubernetes dynamic client.
        llmisvc: The LLMInferenceService to get pods for.

    Returns:
        List of Pod objects that are members of the InferencePool.
    """
    pods = []
    for pod in Pod.get(
        client=client,
        namespace=llmisvc.namespace,
        label_selector=(
            f"{Pod.ApiGroup.APP_KUBERNETES_IO}/part-of=llminferenceservice,"
            f"{Pod.ApiGroup.APP_KUBERNETES_IO}/name={llmisvc.name}"
        ),
    ):
        labels = pod.instance.metadata.get("labels", {})
        if labels.get("kserve.io/component") == "workload":
            pods.append(pod)
    return pods


def collect_llmisvc_pod_information(llmisvc: LLMInferenceService) -> None:
    """Save workload and scheduler pod diagnostics before service cleanup.

    Args:
        llmisvc: Service whose pod YAML and container logs should be collected.
    """
    try:
        for pod in Pod.get(
            client=llmisvc.client,
            namespace=llmisvc.namespace,
            label_selector=(
                f"{Pod.ApiGroup.APP_KUBERNETES_IO}/part-of=llminferenceservice,"
                f"{Pod.ApiGroup.APP_KUBERNETES_IO}/name={llmisvc.name}"
            ),
        ):
            collect_pod_information(pod=pod)
    except ApiException, HTTPError, TimeoutExpiredError:
        LOGGER.warning(f"Pod information gathering failed for {llmisvc.namespace}/{llmisvc.name}.")


def get_llmd_vllm_pods(
    client: DynamicClient,
    llmisvc: LLMInferenceService,
) -> list[Pod]:
    """Get all pods running the vLLM model engine for an LLMInferenceService.

    Matches pods by app.kubernetes.io/component starting with
    "llminferenceservice-workload". This includes every pod running the
    model, regardless of whether it serves traffic directly:

    - Single-node: the Deployment pod (llminferenceservice-workload)
    - Multinode leader: the LWS head pod (llminferenceservice-workload-leader)
    - Multinode worker: headless DP participants (llminferenceservice-workload-worker)
    - Prefill variants: prefill leader and worker pods

    Excludes the router-scheduler pod (llminferenceservice-router-scheduler).

    Use get_llmd_inference_pool_pods when you only need pods that receive
    inference traffic via the InferencePool.

    Args:
        client: Kubernetes dynamic client.
        llmisvc: The LLMInferenceService to get pods for.

    Returns:
        List of all Pod objects running vLLM for this LLMInferenceService.
    """
    pods = []
    for pod in Pod.get(
        client=client,
        namespace=llmisvc.namespace,
        label_selector=(
            f"{Pod.ApiGroup.APP_KUBERNETES_IO}/part-of=llminferenceservice,"
            f"{Pod.ApiGroup.APP_KUBERNETES_IO}/name={llmisvc.name}"
        ),
    ):
        labels = pod.instance.metadata.get("labels", {})
        component = labels.get(f"{Pod.ApiGroup.APP_KUBERNETES_IO}/component", "")
        if component.startswith("llminferenceservice-workload"):
            pods.append(pod)
    return pods


def get_llmd_tokenizer_pods(
    client: DynamicClient,
    llmisvc: LLMInferenceService,
) -> list[Pod]:
    """Get the tokenizer pods for an LLMInferenceService.

    Args:
        client: Kubernetes dynamic client.
        llmisvc: The LLMInferenceService to get pods for.

    Returns:
        List of tokenizer Pod objects.
    """
    return list(
        Pod.get(
            client=client,
            namespace=llmisvc.namespace,
            label_selector=(
                f"{Pod.ApiGroup.APP_KUBERNETES_IO}/part-of=llminferenceservice,"
                f"{Pod.ApiGroup.APP_KUBERNETES_IO}/name={llmisvc.name},"
                f"{Pod.ApiGroup.APP_KUBERNETES_IO}/component=tokenizer"
            ),
        )
    )


def get_llmd_router_scheduler_pod(
    client: DynamicClient,
    llmisvc: LLMInferenceService,
) -> Pod | None:
    """
    Get the router-scheduler pod for an LLMInferenceService.

    Args:
        client: DynamicClient instance
        llmisvc: The LLMInferenceService to get router-scheduler pod for

    Returns:
        Router-scheduler Pod object or None if not found
    """
    for pod in Pod.get(
        client=client,
        namespace=llmisvc.namespace,
        label_selector=(
            f"{Pod.ApiGroup.APP_KUBERNETES_IO}/part-of=llminferenceservice,"
            f"{Pod.ApiGroup.APP_KUBERNETES_IO}/name={llmisvc.name}"
        ),
    ):
        labels = pod.instance.metadata.get("labels", {})
        if labels.get(f"{Pod.ApiGroup.APP_KUBERNETES_IO}/component") == "llminferenceservice-router-scheduler":
            return pod
    return None


def query_metric_by_pod(
    prometheus: Prometheus,
    metric_name: str,
    llmisvc: LLMInferenceService,
    pods: list[Pod],
) -> dict[str, float]:
    """Query a Prometheus metric for each pod. Returns {pod_name: value}."""
    result: dict[str, float] = {}
    for pod in pods:
        query = f'sum({metric_name}{{namespace="{llmisvc.namespace}",pod="{pod.name}"}})'
        result[pod.name] = float(get_metrics_value(prometheus=prometheus, metrics_query=query) or 0)
    return result


def scheduler_has_plugin(
    client: DynamicClient,
    llmisvc: LLMInferenceService,
    plugin_name: str,
) -> bool:
    """Check whether a named plugin exists in the scheduler's --config-text.

    Args:
        client: DynamicClient instance.
        llmisvc: The LLMInferenceService to check.
        plugin_name: Name of the plugin to search for (e.g. 'prefill-filter').

    Returns:
        True if the plugin is found in the scheduler config.

    Raises:
        RuntimeError: If no scheduler pod or --config-text is found.
    """
    pod = get_llmd_router_scheduler_pod(client=client, llmisvc=llmisvc)
    if not pod:
        raise RuntimeError(f"No scheduler pod found for {llmisvc.name} in {llmisvc.namespace}")

    containers = pod.instance.spec.containers
    for container in containers:
        args = container.get("args") or []
        for i, arg in enumerate(args):
            if arg == "--config-text" and i + 1 < len(args):
                return plugin_name in args[i + 1]

    raise RuntimeError(f"No --config-text found in scheduler pod {pod.name}")


@retry(wait_timeout=120, sleep=10, exceptions_dict={AssertionError: []}, print_log=False)
def assert_prefix_cache_routing(
    prometheus: Prometheus,
    llmisvc: LLMInferenceService,
    pods: list[Pod],
    expected_requests: int,
    block_size: int = 64,
    verify_cache_hits: bool = True,
) -> bool:
    """Assert all traffic routed to 1 pod with correct cache hits. Retries for metric delay.

    Set verify_cache_hits=False for backends that do not report prefix cache hits (e.g. vllm-spyre).
    """
    requests = query_metric_by_pod(
        prometheus=prometheus,
        metric_name="kserve_vllm:request_success_total",
        llmisvc=llmisvc,
        pods=pods,
    )
    LOGGER.info(f"Request count by pod: {requests}")

    pods_with_traffic = [p for p, count in requests.items() if count > 0]
    assert len(pods_with_traffic) == 1, f"Expected traffic on exactly 1 pod, got {len(pods_with_traffic)}: {requests}"

    active_pod = pods_with_traffic[0]
    assert requests[active_pod] == expected_requests, (
        f"Expected {expected_requests} requests on '{active_pod}', got {requests[active_pod]}"
    )

    if not verify_cache_hits:
        return True

    hits = query_metric_by_pod(
        prometheus=prometheus,
        metric_name="kserve_vllm:prefix_cache_hits_total",
        llmisvc=llmisvc,
        pods=pods,
    )
    LOGGER.info(f"Prefix cache hits by pod: {hits}")

    expected_hits = (expected_requests - 1) * block_size
    assert hits[active_pod] == expected_hits, (
        f"Expected {expected_hits} cache hits on '{active_pod}', got {hits[active_pod]}"
    )
    return True


@retry(wait_timeout=90, sleep=30, exceptions_dict={AssertionError: []}, print_log=False)
def assert_scheduler_routing(router_pod: Pod, min_decisions: int) -> bool:
    """Assert scheduler made enough routing decisions. Retries for log propagation."""
    logs = get_scheduler_decision_logs(router_scheduler_pod=router_pod)
    assert len(logs) >= min_decisions, f"Expected >= {min_decisions} scheduler decisions, got {len(logs)}"
    return True


def send_prefix_cache_requests(
    llmisvc: LLMInferenceService,
    prompt: str,
    token: str | None,
    count: int,
    max_failures: int = 5,
    delay_after_first_request: int | None = None,
    inference_base_url: str | None = None,
    insecure: bool = False,
    request_model_name: str | None = None,
) -> int:
    """Send identical chat completion requests until ``count`` succeed.

    Keeps sending the same prompt until the target number of successful (HTTP 200)
    responses is reached. Aborts with AssertionError if failures exceed ``max_failures``.

    Args:
        llmisvc: The LLMInferenceService to send requests to.
        prompt: The prompt text sent in every request.
        token: Bearer token for authentication, or None when auth is disabled.
        count: Number of successful responses required.
        max_failures: Maximum tolerated failures (non-200 or exceptions) before aborting.
        delay_after_first_request: Seconds to wait after the first successful request,
            used to allow KV cache index propagation before subsequent requests.
        inference_base_url: Optional OpenAI-compatible base URL. When supplied, requests
            use it instead of the LLMInferenceService's direct endpoint.
        insecure: Skip TLS verification. Direct LLM-d tests use the cluster CA by
            default; MaaS Gateway tests may opt into the Gateway's existing
            verification behavior.
        request_model_name: Optional model value for the OpenAI request body. MaaS
            body-routed requests use the canonical publisher model identity.

    Returns:
        The number of successful requests (always equal to ``count``).

    Raises:
        AssertionError: If requests reach ``max_failures`` before the target succeeds.
    """
    LOGGER.info(f"Sending requests until {count} succeed (max {max_failures} failures allowed)")
    successful = 0
    failures = 0
    failure_details: list[str] = []
    base_url = inference_base_url or get_llm_inference_url(llm_service=llmisvc)
    endpoint = base_url + LLMEndpoint.CHAT_COMPLETIONS
    model_name = request_model_name or get_llmd_model_name(llmisvc=llmisvc)

    while successful < count:
        try:
            status, body, response_headers = send_chat_completions_with_response_headers(
                llmisvc=llmisvc,
                prompt=prompt,
                token=token,
                insecure=insecure,
                inference_base_url=inference_base_url,
                request_model_name=request_model_name,
            )
        except Exception as error:  # noqa: BLE001 - preserve all request diagnostics
            failures += 1
            error_message = (str(error).replace(token, "***REDACTED***") if token else str(error))[:500]
            failure_details.append(f"attempt {successful + failures}: {type(error).__name__}: {error_message}")
            LOGGER.error(f"Request raised {type(error).__name__}: {error_message} ({failures}/{max_failures} failures)")
        else:
            if status == 200:
                successful += 1
                # add delay after first successful request for KV cache index propagation
                if successful == 1 and delay_after_first_request:
                    LOGGER.info(f"Waiting {delay_after_first_request}s for KV cache index propagation")
                    time.sleep(delay_after_first_request)
            else:
                failures += 1
                response_body = (body.replace(token, "***REDACTED***") if token else body)[:500]
                header_details = ", ".join(
                    f"{header_name}={header_value!r}" for header_name, header_value in response_headers.items()
                )
                failure_details.append(
                    f"attempt {successful + failures}: HTTP {status}: {response_body!r}; headers=[{header_details}]"
                )
                LOGGER.warning(
                    f"Request failed with status {status}: {response_body} ({failures}/{max_failures} failures)"
                )
                if failures < max_failures:
                    time.sleep(5)

        if failures >= max_failures:
            failure_summary = "; ".join(failure_details)
            raise AssertionError(
                "Prefix-cache requests exceeded the allowed failures: "
                f"successful={successful}/{count}, failures={failures}/{max_failures}, "
                f"endpoint={endpoint}, model={model_name}, details=[{failure_summary}]"
            )

    LOGGER.info(f"{successful} requests succeeded ({failures} failures)")
    return successful


def get_scheduler_decision_logs(
    router_scheduler_pod: Pod,
    lookback_seconds: int = 600,
) -> list[dict]:
    """
    Retrieve scheduling decision logs from the router-scheduler pod.

    Args:
        router_scheduler_pod: The router-scheduler Pod object
        lookback_seconds: How far back to look in logs (default: 600s = 10 minutes)

    Returns:
        list[dict]: List of parsed JSON log entries containing scheduler decisions
    """
    LOGGER.info(f"Retrieving logs from scheduler pod {router_scheduler_pod.name}")

    # Get all logs from the scheduler pod
    # Note: The router-scheduler container is the default/main container
    raw_logs = router_scheduler_pod.log(container="main")

    # Target decision message
    target_decision_msg = "Selecting endpoints from candidates sorted by max score"

    # Filtering logs
    filtered_logs = "\n".join(line for line in raw_logs.splitlines() if target_decision_msg in line)

    # Parsing as json
    json_logs = [json.loads(line) for line in filtered_logs.splitlines()]

    LOGGER.info(f"Retrieved {len(json_logs)} logs from router-scheduler pod")
    return json_logs


def workaround_503_no_healthy_upstream(llmisvc: LLMInferenceService, prompt: str) -> None:
    """Warm up inference endpoint to work around RHOAIENG-55154.

    Requests soon after Ready condition may 503 with 'no healthy upstream'.
    Retries every 3s for up to 30s until the endpoint stops returning 503.
    Swallows TimeoutExpiredError if retries are exhausted, letting the real test assertion decide.
    Skips entirely if the Jira issue is closed (result is cached).

    See: https://redhat.atlassian.net/browse/RHOAIENG-55154

    Args:
        llmisvc: The LLMInferenceService to warm up
        prompt: The prompt to send in the warm up request
    """
    if not is_jira_issue_open(jira_id="RHOAIENG-55154"):
        LOGGER.info("RHOAIENG-55154 is closed - remove this block")
        return

    try:
        _send_warm_up_request(llmisvc=llmisvc, prompt=prompt)
    except TimeoutExpiredError:
        LOGGER.warning(f"RHOAIENG-55154: warm up retries exhausted for {llmisvc.name}")


@retry(wait_timeout=30, sleep=3)
def _send_warm_up_request(llmisvc: LLMInferenceService, prompt: str) -> bool:
    """Send one warm-up request; return True to stop retrying, False to retry."""
    LOGGER.info(f"RHOAIENG-55154: sending warm up request to {llmisvc.name}")
    status, body = send_chat_completions(llmisvc=llmisvc, prompt=prompt)
    LOGGER.info(f"RHOAIENG-55154: warm up returned {status}")
    return not (status == 503 and "no healthy upstream" in body)


# ---------------------------------------------------------------------------
#  Structured log helpers
# ---------------------------------------------------------------------------


def log_accelerator_selection(
    config_name: str,
    detected_nodes: list[dict],
    selected: str,
    qualifying_gpus: int,
    qualifying_nodes: int,
) -> None:
    node_lines = "\n".join(
        f"  {res} x{count}  {node['name']}" for node in detected_nodes for res, count in node["resources"].items()
    )
    LOGGER.info(
        f"\n{'=' * 60}\n"
        f"  Accelerator selection — {config_name}\n"
        f"{'=' * 60}\n"
        f"{node_lines or '  (no accelerator nodes found)'}\n"
        f"------------------------------------------------------------\n"
        f"  Selected: {selected} ({qualifying_gpus} GPU(s) on {qualifying_nodes} node(s))\n"
        f"{'=' * 60}\n"
    )


def log_base_refs_selection(
    accelerator: str | None,
    topology: str,
    name_regex: str,
    result: BaseRefsResult | None = None,
) -> None:
    """Log base refs selection block.

    ``accelerator=None`` represents an empty recommended-accelerators filter.
    Pass ``result=None`` for NVIDIA's default configuration (no discovery).
    """
    sections = [
        f"\n{'=' * 60}",
        "  Base refs selection",
        f"{'=' * 60}",
        f"  Accelerator:  {accelerator}",
        f"  Topology:     {topology}",
        f"  Name regex:   {name_regex}",
    ]

    if result is None:
        sections.extend((f"{'-' * 60}", "  Selected: (default CUDA — no CR override needed)"))
    else:
        sections.extend((
            f"  Namespace:    {result.namespace}",
            f"{'-' * 60}",
            "  LLMInferenceServiceConfig CRs:",
        ))
        if result.configs:
            for c in result.configs:
                sections.append(f"  {c.name}  accelerators={c.accelerators or '[]'}  topologies={c.topologies or '[]'}")
        else:
            sections.append("  (none)")
        sections.extend((
            f"{'-' * 60}",
            f"  Selected: {result.matched}" if result.matched else "  No match found",
        ))

    sections.append(f"{'=' * 60}")
    LOGGER.info("\n".join(sections) + "\n")


def _log_curl_command(url: str, body: str, token: bool, ca_cert: str | None) -> None:
    """Log a human-readable curl command with token redacted and payload formatted."""
    formatted_body = json.dumps(json.loads(body), indent=2)
    auth_header = "\n  -H 'Authorization: Bearer ***REDACTED***'" if token else ""
    tls_flag = f"\n  --cacert {ca_cert}" if ca_cert else "\n  --insecure"
    LOGGER.info(
        f"curl -s -X POST \\\n"
        f"  -H 'Content-Type: application/json' \\\n"
        f"  -H 'Accept: application/json' \\{auth_header}\n"
        f"  -d '{formatted_body}' \\{tls_flag}\n"
        f"  {url}"
    )


def _debug_info_conditions(llmisvc: LLMInferenceService) -> str:
    """Return debug info containing LLMISVC status conditions."""
    conditions = llmisvc.instance.status.get("conditions", [])
    lines = []
    for condition in conditions:
        line = f"  * {condition['type']}: {condition['status']}"
        if condition.get("reason"):
            line += f" reason={condition['reason']}"
        if condition.get("message"):
            line += f" message={condition['message']}"
        lines.append(line)
    return "\n".join(lines) or "  (no conditions)"


def _debug_info_pod_statuses(llmisvc: LLMInferenceService) -> str:
    """Return debug info containing pod phase, restart count, and waiting reasons."""
    pods = list(
        Pod.get(
            client=llmisvc.client,
            namespace=llmisvc.namespace,
            label_selector=(
                f"{Pod.ApiGroup.APP_KUBERNETES_IO}/part-of=llminferenceservice,"
                f"{Pod.ApiGroup.APP_KUBERNETES_IO}/name={llmisvc.name}"
            ),
        )
    )
    if not pods:
        return "  (no pods found)"

    lines = []
    for pod in pods:
        phase = pod.instance.status.phase
        all_statuses = (pod.instance.status.get("initContainerStatuses") or []) + (
            pod.instance.status.get("containerStatuses") or []
        )
        restarts = sum(container_status.get("restartCount", 0) for container_status in all_statuses)
        parts = [f"* pod={pod.name} phase={phase} restarts={restarts}"]

        for container_status in all_statuses:
            state = container_status.get("state") or {}
            waiting = state.get("waiting")
            if waiting:
                reason = waiting.get("reason", "Unknown")
                message = waiting.get("message", "")
                parts.append(f"{reason}" + (f": {message}" if message else ""))
            elif container_status.get("restartCount", 0) > 0:
                terminated = (container_status.get("lastState") or {}).get("terminated")
                if terminated:
                    parts.append(
                        f" {container_status['name']}: last terminated"
                        f" reason={terminated.get('reason', 'Unknown')}"
                        f" exitCode={terminated.get('exitCode', '?')}"
                    )

        lines.append("  " + " | ".join(parts))
    return "\n".join(lines)


def _debug_info_events(llmisvc: LLMInferenceService) -> str:
    """Collect recent warning events from the LLMISVC namespace."""
    events = Event.list(
        client=llmisvc.client,
        namespace=llmisvc.namespace,
        field_selector="type=Warning",
        since_seconds=600,
    )
    if not events:
        return "  (no warning events)"

    lines = []
    for event in events:
        timestamp = str(event.get("lastTimestamp") or event.get("eventTime") or "")
        if "T" in timestamp:
            timestamp = timestamp.split("T")[1][:8]
        reason = event.get("reason", "")
        obj = event.get("involvedObject") or {}
        obj_name = obj.get("name", "")
        msg = " ".join(event.get("message", "").split())
        count = event.get("count", 1)
        count_str = f" (x{count})" if count and count > 1 else ""
        lines.append(f"  * {reason}{count_str} — {msg} [{obj_name}][{timestamp}]")
    return "\n".join(lines)


def _llmisvc_readiness_diagnostics(llmisvc: LLMInferenceService) -> str:
    """Return LLMInferenceService conditions, pod states, and warning events."""
    name, ns = llmisvc.name, llmisvc.namespace
    separator = "=" * 60
    sections = [
        f"\n{separator}",
        f"  LLMISVC {name} timed out in {ns}",
        separator,
    ]
    for label, func in [
        ("Conditions", lambda: _debug_info_conditions(llmisvc)),
        ("Pods", lambda: _debug_info_pod_statuses(llmisvc)),
        ("Events", lambda: _debug_info_events(llmisvc)),
    ]:
        try:
            sections.append(f"\n {label}:\n{func()}")
        except Exception:  # noqa: BLE001
            sections.append(f"\n {label}:\n  (failed to collect)")
    sections.append(separator + "\n")
    return "\n".join(sections)


# ---------------------------------------------------------------------------
# ConnectionsAPI — LLMInferenceService injection assertions
# ---------------------------------------------------------------------------
def assert_llmisvc_s3_injected(llmisvc: LLMInferenceService, secret_name: str, expected_uri: str) -> None:
    """Assert an S3 connection was injected into an LLMInferenceService.

    Args:
        llmisvc: LLMInferenceService to inspect (re-read via `.instance`).
        secret_name: Name of the S3 connection Secret that should have been injected.
        expected_uri: Expected `spec.model.uri` value (`s3://{bucket}/{path}`).

    Raises:
        AssertionError: If the SA name or model URI do not match.
    """
    sa_name = llmisvc.instance.spec.template.get("serviceAccountName")
    assert sa_name == f"{secret_name}-sa", f"Expected template.serviceAccountName={secret_name}-sa, got {sa_name!r}"

    model_uri = llmisvc.instance.spec.model.get("uri")
    assert model_uri == expected_uri, f"Expected spec.model.uri={expected_uri!r}, got {model_uri!r}"


def assert_llmisvc_s3_fully_injected(
    client: DynamicClient,
    llmisvc: LLMInferenceService,
    namespace: str,
    secret_name: str,
    bucket: str,
    path: str,
) -> None:
    """Assert both effects of S3 injection on an LLMInferenceService: spec fields and SA creation.

    Computes the expected `s3://{bucket}/{path}` URI once, then combines `assert_llmisvc_s3_injected`
    and `assert_service_account_exists` so callers only need one call and never duplicate the URI
    computation.

    Args:
        client: Kubernetes dynamic client.
        llmisvc: LLMInferenceService to inspect (re-read via `.instance`).
        namespace: Namespace the `{secret}-sa` ServiceAccount is expected in.
        secret_name: Name of the S3 connection Secret that should have been injected.
        bucket: S3 bucket name backing the connection Secret.
        path: S3 sub-path (`opendatahub.io/connection-path`) the model is stored under.

    Raises:
        AssertionError: If the spec fields don't match, or the ServiceAccount doesn't exist.
    """
    expected_uri = f"s3://{bucket}/{path}"
    assert_llmisvc_s3_injected(llmisvc=llmisvc, secret_name=secret_name, expected_uri=expected_uri)
    assert_service_account_exists(client=client, namespace=namespace, name=f"{secret_name}-sa")


def assert_llmisvc_uri_injected(llmisvc: LLMInferenceService, expected_uri: str) -> None:
    """Assert a `uri` connection was injected as `spec.model.uri`.

    Args:
        llmisvc: LLMInferenceService to inspect (re-read via `.instance`).
        expected_uri: Expected `spec.model.uri` value (the connection Secret's `URI` key).

    Raises:
        AssertionError: If `spec.model.uri` does not match.
    """
    model_uri = llmisvc.instance.spec.model.get("uri")
    assert model_uri == expected_uri, f"Expected spec.model.uri={expected_uri!r}, got {model_uri!r}"


def assert_llmisvc_oci_injected(llmisvc: LLMInferenceService, secret_name: str) -> None:
    """Assert an `oci` connection was injected as a `template.imagePullSecrets` entry.

    Args:
        llmisvc: LLMInferenceService to inspect (re-read via `.instance`).
        secret_name: Name of the OCI connection Secret expected in `imagePullSecrets`.

    Raises:
        AssertionError: If the secret name is not present in `imagePullSecrets`.
    """
    pull_secrets = llmisvc.instance.spec.template.get("imagePullSecrets") or []
    names = [dict(entry).get("name") for entry in pull_secrets]
    assert secret_name in names, f"Expected {secret_name!r} in template.imagePullSecrets, got {names}"


def assert_llmisvc_connection_cleared(llmisvc: LLMInferenceService) -> None:
    """Assert an LLMISVC's S3 injection fields were cleared by an UPDATE-remove action.

    `spec.model.uri` is a typed field (`*apis.URL`), not an arbitrary map key, so the webhook's
    cleanup (`performLLMISVCCleanup` in odh-model-controller) can only reset it to an empty URL —
    it cannot remove `spec.model` itself. This checks for that emptiness rather than absence.

    Args:
        llmisvc: LLMInferenceService to inspect (re-read via `.instance`).

    Raises:
        AssertionError: If `template.serviceAccountName` is still set, or `spec.model.uri` is
            still populated.
    """
    sa_name = llmisvc.instance.spec.template.get("serviceAccountName")
    assert not sa_name, f"Expected template.serviceAccountName to be cleared, got {sa_name!r}"

    model_uri = llmisvc.instance.spec.model.get("uri")
    assert not model_uri, f"Expected spec.model.uri to be cleared, got {model_uri!r}"


def wait_for_llmisvc_connection_cleared(llmisvc: LLMInferenceService, timeout: int = Timeout.TIMEOUT_2MIN) -> None:
    """Poll until an LLMISVC's connection fields are cleared after an UPDATE-remove action.

    Args:
        llmisvc: LLMInferenceService to poll (re-read via `.instance` on every sample).
        timeout: Seconds to wait before giving up.

    Raises:
        TimeoutError: If the fields are not cleared within `timeout` seconds.
    """

    def _cleared() -> bool:
        spec = llmisvc.instance.spec
        return not spec.template.get("serviceAccountName") and not spec.model.get("uri")

    wait_for_cleared_predicate(
        predicate=_cleared, timeout=timeout, resource_label=f"LLMInferenceService {llmisvc.name}"
    )


def bind_connection_overrides(request: FixtureRequest, config_cls: type) -> type:
    """Resolve a `use_connection` config's connection Secret and bind it via `with_overrides`.

    No-op (returns `config_cls` unchanged) for configs that don't use ConnectionsAPI storage. Used
    by the `llmisvc` fixture so the connection Secret name (and, for S3, bucket) is bound onto a
    *derived* class before `_create_llmisvc_from_config` builds the resource — the original,
    unbound class passed via `request.param` never carries these fixture-resolved values.
    """
    if not config_cls.use_connection:
        return config_cls
    secret = request.getfixturevalue(argname=config_cls.connection_secret_fixture)
    overrides: dict[str, Any] = {"connection_secret_name": secret.name}
    if config_cls.connection_secret_fixture == "s3_connection_secret":  # pragma: allowlist secret
        overrides["connection_bucket"] = request.getfixturevalue(argname="models_s3_bucket_name")
    return config_cls.with_overrides(**overrides)
