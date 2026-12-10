import json
from collections.abc import Generator
from typing import Any, TypedDict

import pytest
import structlog
from kubernetes.dynamic import DynamicClient
from ocp_resources.config_map import ConfigMap
from ocp_resources.data_science_cluster import DataScienceCluster
from ocp_resources.deployment import Deployment
from ocp_resources.gateway import Gateway
from ocp_resources.inference_service import InferenceService
from ocp_resources.prometheus import Prometheus
from ocp_resources.route import Route
from ocp_resources.secret import Secret
from timeout_sampler import TimeoutExpiredError, TimeoutSampler

from tests.model_serving.model_server.utils import verify_inference_response
from utilities.constants import (
    Annotations,
    DscComponents,
    Labels,
    ModelAndFormat,
    ModelCarImage,
    Protocols,
    RuntimeTemplates,
    Timeout,
)
from utilities.data_science_cluster_utils import get_dsc_ready_condition, wait_for_dsc_reconciliation
from utilities.exceptions import PodContainersRestartError, ResourceMismatchError
from utilities.general import create_isvc_label_selector_str
from utilities.infra import get_inference_serving_runtime, get_pods_by_isvc_label
from utilities.kueue_utils import (
    ClusterQueue,
    Kueue,
    LocalQueue,
    ResourceFlavor,
    check_gated_pods_and_running_pods,
    create_cluster_queue,
    create_local_queue,
    create_resource_flavor,
    is_kueue_operator_installed,
    wait_for_kueue_crds_available,
)
from utilities.manifests.onnx import ONNX_INFERENCE_CONFIG, ONNX_RESNET50_INFERENCE_CONFIG
from utilities.manifests.openvino import OPENVINO_KSERVE_INFERENCE_CONFIG
from utilities.resources.http_route import HTTPRoute
from utilities.resources.inference_pool import InferencePool
from utilities.resources.llm_inference_service import LLMInferenceService

LOGGER = structlog.get_logger(name=__name__)

UPGRADE_BASELINE_CM_NAME = "upgrade-test-baseline"
UPGRADE_AUTH_TOKEN_SECRET_NAME = "upgrade-test-auth-token"  # pragma: allowlist secret
UPGRADE_AUTH_TOKEN_EXPIRATION_SECONDS: int = 7 * 24 * 60 * 60
UPGRADE_KUEUE_DSC_STATE_CM_NAME = "upgrade-kueue-dsc-state"


def _isvc_model_format(inference_service: InferenceService) -> str:
    """Return the ISVC predictor's model format name (e.g. ``onnx``, ``openvino_ir``)."""
    return inference_service.instance.spec.predictor.model.modelFormat.name


def get_upgrade_isvc_inference_config(inference_service: InferenceService) -> dict[str, Any]:
    """Return the inference config matching the ISVC's storage URI and model format.

    The storage URI is checked before the model format: on the base branch, the ModelCar
    ISVCs in ``model_car_inference_service_fixture`` and ``metrics_inference_service_fixture``
    were created on the OVMS_KSERVE runtime with ``storage_uri=ModelCarImage.MNIST_8_1``, so
    they report ``openvino_ir`` while the base lanes sent them the MNIST payload — the URI
    check must win so post-upgrade runs keep using the MNIST payload for those ISVCs.

    Upgrade lanes re-run inference against ISVCs created by the pre-upgrade run. During the
    OVMS-to-MLServer migration window, pre-upgrade release branches still deploy ``openvino_ir``
    models served by OVMS, while this branch deploys ONNX models served by MLServer. Selecting
    the payload by the ISVC's actual model (storage URI plus format) keeps post-upgrade
    verification working for both: the S3 MNIST ONNX model takes the MNIST payload, while the
    ``MLSERVER_ONNX`` ModelCar is a ResNet-50 image whose payload differs, and only non-ModelCar
    ``openvino_ir`` ISVCs take the OpenVINO/KServe payload. Remove the ``openvino_ir`` branch
    once the oldest supported pre-upgrade branch deploys MLServer (see RHOAIENG-95304).

    Args:
        inference_service: ISVC created by the pre-upgrade lane run.

    Returns:
        The inference config whose payload matches the ISVC's model.
    """
    storage_uri = inference_service.instance.spec.predictor.model.storageUri
    if storage_uri == ModelCarImage.MNIST_8_1:
        return ONNX_INFERENCE_CONFIG
    if storage_uri == ModelCarImage.MLSERVER_ONNX:
        return ONNX_RESNET50_INFERENCE_CONFIG
    if _isvc_model_format(inference_service) == ModelAndFormat.OPENVINO_IR:
        return OPENVINO_KSERVE_INFERENCE_CONFIG
    return ONNX_INFERENCE_CONFIG


def get_upgrade_isvc_metrics_query(inference_service: InferenceService) -> str:
    """Return the Prometheus success-counter query matching the ISVC's serving runtime.

    OVMS exposes ``ovms_requests_success`` (label ``name``), MLServer exposes
    ``model_infer_request_success_total`` (label ``model``). Both are scraped through the
    per-ISVC metrics ServiceMonitor which adds the ``namespace`` label.

    Args:
        inference_service: ISVC created by the pre-upgrade lane run.

    Returns:
        The Prometheus success-counter query for the ISVC's serving runtime.
    """
    if _isvc_model_format(inference_service) == ModelAndFormat.OPENVINO_IR:
        return f'ovms_requests_success{{namespace="{inference_service.namespace}", name="{inference_service.name}"}}'
    return (
        f'model_infer_request_success_total{{namespace="{inference_service.namespace}", '
        f'model="{inference_service.name}"}}'
    )


def get_upgrade_modelcar_storage_uri(inference_service: InferenceService) -> str:
    """Return the ModelCar storage URI the pre-upgrade lane deployed for this ISVC.

    Pre-migration branches deployed the OpenVINO MNIST ModelCar (``openvino`` model format);
    this branch deploys the MLServer-compatible ResNet-50 ONNX ModelCar.

    Args:
        inference_service: ISVC created by the pre-upgrade lane run.

    Returns:
        The ModelCar storage URI that matches the ISVC's deployed model.
    """
    if _isvc_model_format(inference_service) == ModelAndFormat.OPENVINO_IR:
        return ModelCarImage.MNIST_8_1
    return ModelCarImage.MLSERVER_ONNX


def _kserve_kueue_upgrade_runtime_template_kwargs(
    runtime_kwargs: dict[str, Any],
    teardown_resources: bool,
) -> dict[str, Any]:
    """Build ServingRuntimeFromTemplate kwargs for KServe Kueue upgrade tests."""
    return {
        **runtime_kwargs,
        "template_name": RuntimeTemplates.MLSERVER,
        "multi_model": False,
        "teardown": teardown_resources,
    }


class ISVCBaseline(TypedDict):
    isvc_observed_generation: int
    runtime_name: str
    runtime_generation: int
    pod_restart_counts: dict[str, dict[str, int]]


class ISVCKueueBaseline(ISVCBaseline):
    kueue_integration_stats: dict[str, int]
    total_copies: int
    min_replicas: int


def verify_inference_generation(isvc: InferenceService, expected_generation: int) -> None:
    """
    Verify that inference generation is equal to expected generation.

    Args:
        isvc (InferenceService): InferenceService instance
        expected_generation (int): Expected generation

    Raises:
        ResourceMismatch: If inference generation is not equal to expected generation
    """
    if isvc.instance.status.observedGeneration != expected_generation:
        raise ResourceMismatchError(f"Inference service {isvc.name} was modified")


def verify_serving_runtime_generation(isvc: InferenceService, expected_generation: int) -> None:
    """
    Verify that serving runtime generation is equal to expected generation.
    Args:
        isvc (InferenceService): InferenceService instance
        expected_generation (int): Expected generation

    Raises:
        ResourceMismatch: If serving runtime generation is not equal to expected generation
    """
    runtime = get_inference_serving_runtime(isvc=isvc)
    if runtime.instance.metadata.generation != expected_generation:
        raise ResourceMismatchError(f"Serving runtime {runtime.name} was modified")


def verify_auth_enabled(isvc: InferenceService) -> None:
    """
    Verify that authentication is enabled on the InferenceService.

    Args:
        isvc: InferenceService instance to verify

    Raises:
        AssertionError: If authentication annotation is not set to 'true'
    """
    annotations = isvc.instance.metadata.annotations or {}
    auth_value = annotations.get(Annotations.KserveAuth.SECURITY)

    if auth_value != "true":
        raise AssertionError(
            f"Authentication not enabled on InferenceService {isvc.name}. "
            f"Expected annotation '{Annotations.KserveAuth.SECURITY}' to be 'true', got '{auth_value}'"
        )


def verify_model_status_loaded(isvc: InferenceService) -> None:
    """
    Verify that the model status is in Loaded state.

    Args:
        isvc: InferenceService instance to verify

    Raises:
        AssertionError: If model is not in Loaded state or not UpToDate
    """
    model_status = isvc.instance.status.modelStatus

    if not model_status:
        raise AssertionError(f"Model status not available for InferenceService {isvc.name}")

    active_state = model_status.states.activeModelState
    target_state = model_status.states.targetModelState
    transition_status = model_status.transitionStatus

    if active_state != "Loaded":
        raise AssertionError(
            f"Model not loaded for InferenceService {isvc.name}. "
            f"Expected activeModelState 'Loaded', got '{active_state}'"
        )

    if target_state != "Loaded":
        raise AssertionError(
            f"Model target state incorrect for InferenceService {isvc.name}. "
            f"Expected targetModelState 'Loaded', got '{target_state}'"
        )

    if transition_status != "UpToDate":
        raise AssertionError(
            f"Model transition status incorrect for InferenceService {isvc.name}. "
            f"Expected transitionStatus 'UpToDate', got '{transition_status}'"
        )


def read_isvc_total_copies(isvc: InferenceService) -> int:
    """Return totalCopies from ISVC status without requiring a fully Loaded model state.

    Use for Kueue gating scenarios where additional replicas are pending admission and
    ``targetModelState`` may remain ``Pending`` while ``totalCopies`` reflects running
    loaded copies (see ``test_kueue_isvc_raw``).
    """
    model_status = isvc.instance.status.modelStatus
    if not model_status or model_status.copies is None:
        raise AssertionError(f"modelStatus.copies not populated for InferenceService {isvc.name}")
    return model_status.copies.totalCopies


def wait_for_isvc_inference_url(isvc: InferenceService, timeout: int = Timeout.TIMEOUT_2MIN) -> str:
    """Wait until the ISVC status reports an external inference URL.

    Args:
        isvc: InferenceService to poll.
        timeout: Maximum wait time in seconds.

    Returns:
        The ISVC status URL string.
    """
    last_url = ""
    try:
        for last_url in TimeoutSampler(
            wait_timeout=timeout,
            sleep=5,
            func=lambda: isvc.instance.status.url or "",
        ):
            if last_url:
                LOGGER.info(f"ISVC '{isvc.name}' inference URL ready: {last_url}")
                return last_url
    except TimeoutExpiredError:
        pytest.fail(
            f"Timeout waiting for inference URL on ISVC '{isvc.name}' in namespace '{isvc.namespace}'. "
            f"Last status.url={last_url!r}. Ensure external_route=True and the OpenShift Route is reconciled."
        )
    raise AssertionError(f"ISVC '{isvc.name}' has no status.url")


def verify_kserve_kueue_upgrade_inference(
    inference_service: InferenceService,
    inference_config: dict[str, Any],
    inference_type: str,
    inference_timeout: int | None = None,
) -> None:
    """Verify post-upgrade inference via the external route (no port-forward).

    The Python ``portforward`` library uses a Rust kube client that fails TLS verification
    on some ROSA kubeconfigs (``unable to get local issuer certificate``). External routes
    use curl with ``--insecure`` on managed clusters instead, avoiding API-server port-forward.

    Args:
        inference_service: InferenceService to query.
        inference_config: Inference request/response configuration.
        inference_type: Inference type key in ``inference_config``.
        inference_timeout: Retry timeout in seconds for the inference request.
    """
    visibility = (inference_service.labels or {}).get(Labels.Kserve.NETWORKING_KSERVE_IO)
    if visibility != Labels.Kserve.EXPOSED:
        pytest.fail(
            f"ISVC '{inference_service.name}' is not exposed (networking.kserve.io/visibility={visibility!r}). "
            "Set external_route=True when creating the ISVC and re-run pre-upgrade."
        )

    wait_for_isvc_inference_url(isvc=inference_service)

    verify_inference_response(
        inference_service=inference_service,
        inference_config=inference_config,
        inference_type=inference_type,
        protocol=Protocols.HTTPS,
        use_default_query=True,
        # Raw OpenShift Routes are not covered by the istio/knative CA that get_ca_bundle()
        # returns by default; skip TLS verify (curl --insecure) for managed-cluster routes.
        insecure=True,
        inference_timeout=inference_timeout,
    )


def verify_storage_uri_unchanged(isvc: InferenceService, expected_uri: str) -> None:
    """
    Verify that the storage URI has not changed.

    Args:
        isvc: InferenceService instance
        expected_uri: Expected storage URI

    Raises:
        ResourceMismatchError: If storage URI has changed
    """
    actual_uri = isvc.instance.spec.predictor.model.storageUri

    if actual_uri != expected_uri:
        raise ResourceMismatchError(
            f"Storage URI changed for InferenceService {isvc.name}. Expected '{expected_uri}', got '{actual_uri}'"
        )


def verify_metrics_configmap_exists(isvc: InferenceService) -> ConfigMap:
    """
    Verify that the metrics dashboard ConfigMap exists.

    Args:
        isvc: InferenceService instance

    Returns:
        ConfigMap: The metrics dashboard ConfigMap

    Raises:
        AssertionError: If ConfigMap does not exist or is not properly configured
    """
    metrics_cm_name = f"{isvc.name}-metrics-dashboard"
    metrics_cm = ConfigMap(
        client=isvc.client,
        name=metrics_cm_name,
        namespace=isvc.namespace,
    )

    if not metrics_cm.exists:
        raise AssertionError(
            f"Metrics dashboard ConfigMap '{metrics_cm_name}' not found in namespace '{isvc.namespace}'"
        )

    supported_value = metrics_cm.instance.data.get("supported")
    if supported_value != "true":
        raise AssertionError(
            f"Metrics dashboard ConfigMap '{metrics_cm_name}' has 'supported: {supported_value}'. "
            f"Expected 'supported: true' for metrics to be available."
        )

    return metrics_cm


def verify_metrics_retained(
    prometheus: Prometheus,
    query: str,
    min_value: int,
    timeout: int = 240,
) -> None:
    """
    Verify that metrics are retained and meet minimum threshold.

    Args:
        prometheus: Prometheus instance
        query: Prometheus query string
        min_value: Minimum expected value
        timeout: Timeout in seconds to wait for metrics (default 240)

    Raises:
        AssertionError: If metrics are not retained or below threshold
    """
    from timeout_sampler import TimeoutExpiredError, TimeoutSampler

    logger = structlog.get_logger(name=__name__)

    try:
        for sample in TimeoutSampler(
            wait_timeout=timeout,
            sleep=15,
            func=lambda: prometheus.query_sampler(query=query),
        ):
            if sample:
                metric_values = [value for metric_val in sample for value in metric_val.get("value", [])]
                if metric_values and len(metric_values) >= 2:
                    value = int(float(metric_values[1]))
                    if value >= min_value:
                        logger.info(f"Metrics value {value} meets minimum threshold {min_value}")
                        return
                    logger.info(f"Current metrics value: {value}, waiting for: {min_value}")
            else:
                logger.info(f"No metrics found yet for query: {query}")
    except TimeoutExpiredError:
        raise AssertionError(f"Timed out waiting for metrics. Query: {query}, minimum expected: {min_value}") from None


def get_metrics_value(prometheus: Prometheus, query: str) -> int | None:
    """
    Get the current value of a metrics query.

    Args:
        prometheus: Prometheus instance
        query: Prometheus query string

    Returns:
        int | None: The metrics value or None if not found
    """
    result = prometheus.query_sampler(query=query)

    if not result:
        return None

    metric_values = [value for metric_val in result for value in metric_val.get("value", [])]
    if not metric_values or len(metric_values) < 2:
        return None

    return int(float(metric_values[1]))


def verify_private_endpoint_url(isvc: InferenceService) -> None:
    """
    Verify that the InferenceService has an internal cluster URL (private endpoint).

    Args:
        isvc: InferenceService instance to verify

    Raises:
        AssertionError: If URL is not in internal cluster format
    """
    if not isvc.instance.status or not isvc.instance.status.address:
        raise AssertionError(f"InferenceService {isvc.name} does not have an address in status")

    url = isvc.instance.status.address.url
    namespace_suffix = f".{isvc.namespace}.svc.cluster.local"

    if not url or namespace_suffix not in url or not url.startswith(f"http://{isvc.name}"):
        raise AssertionError(
            f"InferenceService {isvc.name} does not have internal cluster URL. "
            f"Expected URL starting with 'http://{isvc.name}' and containing '{namespace_suffix}', got '{url}'"
        )


def verify_no_external_route(client: DynamicClient, isvc: InferenceService) -> None:
    """
    Verify that no external Route exists for the InferenceService.

    Args:
        client: DynamicClient instance
        isvc: InferenceService instance

    Raises:
        AssertionError: If an external Route exists for this InferenceService
    """
    routes = list(
        Route.get(
            client=client,
            namespace=isvc.namespace,
            label_selector=f"serving.kserve.io/inferenceservice={isvc.name}",
        )
    )

    if routes:
        route_names = [route.name for route in routes]
        raise AssertionError(
            f"External Route(s) found for private InferenceService {isvc.name}: {route_names}. "
            f"Private endpoints should not have external routes."
        )


def verify_isvc_internal_access(isvc: InferenceService) -> str:
    """
    Get the internal service URL for an InferenceService.

    Args:
        isvc: InferenceService instance

    Returns:
        str: The internal service URL

    Raises:
        AssertionError: If internal URL is not available
    """
    if not isvc.instance.status or not isvc.instance.status.address:
        raise AssertionError(f"InferenceService {isvc.name} does not have status.address")

    url = isvc.instance.status.address.url
    if not url:
        raise AssertionError(f"InferenceService {isvc.name} has empty URL in status.address")

    return url


def capture_isvc_baseline(client: DynamicClient, isvc: InferenceService) -> ISVCBaseline:
    """
    Capture baseline values for an InferenceService before upgrade.

    Captures observedGeneration, runtime generation, and per-container restart
    counts so post-upgrade assertions can compare against actual pre-upgrade
    state rather than hardcoded values.

    Args:
        client: DynamicClient instance
        isvc: InferenceService instance

    Returns:
        ISVCBaseline with isvc_observed_generation, runtime_generation, and pod_restart_counts
    """
    logger = structlog.get_logger(name=__name__)

    baseline: ISVCBaseline = {
        "isvc_observed_generation": isvc.instance.status.observedGeneration,
        "runtime_name": "",
        "runtime_generation": 0,
        "pod_restart_counts": {},
    }

    runtime = get_inference_serving_runtime(isvc=isvc)
    baseline["runtime_name"] = runtime.name
    baseline["runtime_generation"] = runtime.instance.metadata.generation

    pod_restart_counts: dict[str, dict[str, int]] = {}
    pods = get_pods_by_isvc_label(client=client, isvc=isvc)
    for pod in pods:
        if pod.instance.status.containerStatuses:
            pod_restart_counts[pod.name] = {
                container.name: container.restartCount for container in pod.instance.status.containerStatuses
            }

    baseline["pod_restart_counts"] = pod_restart_counts
    logger.info(f"Captured baseline for {isvc.name}: {baseline}")
    return baseline


def get_isvc_kueue_integration_stats(
    client: DynamicClient,
    isvc: InferenceService,
    runtime_name: str,
) -> dict[str, int]:
    """Get Kueue integration stats (running and gated pod counts) for a raw ISVC.

    Args:
        client: Kubernetes dynamic client.
        isvc: The InferenceService to inspect.
        runtime_name: ServingRuntime name used for pod label selection.

    Returns:
        Dict with ``running`` and ``gated`` pod counts.
    """
    pod_labels = [
        create_isvc_label_selector_str(
            isvc=isvc,
            resource_type="pod",
            runtime_name=runtime_name,
        )
    ]
    running, gated = check_gated_pods_and_running_pods(
        labels=pod_labels,
        namespace=isvc.namespace,
        admin_client=client,
    )
    return {"running": running, "gated": gated}


def capture_isvc_kueue_baseline(client: DynamicClient, isvc: InferenceService) -> ISVCKueueBaseline:
    """Capture pre-upgrade baseline for a Kueue-integrated raw InferenceService."""
    baseline = capture_isvc_baseline(client=client, isvc=isvc)
    runtime_name = baseline["runtime_name"]
    total_copies = read_isvc_total_copies(isvc=isvc)
    min_replicas = isvc.instance.spec.predictor.get("minReplicas", 1)
    kueue_baseline: ISVCKueueBaseline = {
        **baseline,
        "kueue_integration_stats": get_isvc_kueue_integration_stats(
            client=client,
            isvc=isvc,
            runtime_name=runtime_name,
        ),
        "total_copies": total_copies,
        "min_replicas": min_replicas,
    }
    structlog.get_logger(name=__name__).info(f"Captured Kueue baseline for {isvc.name}: {kueue_baseline}")
    return kueue_baseline


def _restore_kueue_dsc_state(
    admin_client: DynamicClient,
    dsc_resource: DataScienceCluster,
    namespace: str,
    kueue_dsc_state_cm_name: str = UPGRADE_KUEUE_DSC_STATE_CM_NAME,
) -> None:
    """Restore original Kueue managementState from saved ConfigMap."""
    state_cm = ConfigMap(client=admin_client, name=kueue_dsc_state_cm_name, namespace=namespace)
    if not state_cm.exists:
        pytest.fail(
            f"Kueue DSC state ConfigMap '{kueue_dsc_state_cm_name}' not found in namespace "
            f"'{namespace}'. Ensure pre-upgrade tests saved the original state."
        )

    original_state = state_cm.instance.data.get("original_management_state")
    if not original_state:
        pytest.fail(
            f"Kueue DSC state ConfigMap '{kueue_dsc_state_cm_name}' is missing required key "
            f"'original_management_state'. Cannot restore safely without discarding recovery state."
        )

    original_frameworks = state_cm.instance.data.get("original_kueue_frameworks")
    if original_frameworks is not None:
        frameworks = [framework for framework in original_frameworks.split(",") if framework]
        LOGGER.info(f"Restoring Kueue integrations frameworks to {frameworks}")
        kueue_crs = list(Kueue.get(client=admin_client))
        if kueue_crs:
            kueue_crs[0].update(
                resource_dict={
                    "metadata": {"name": kueue_crs[0].name},
                    "spec": {"config": {"integrations": {"frameworks": frameworks}}},
                }
            )

    LOGGER.info(f"Restoring Kueue managementState to '{original_state}' in DSC")
    dsc_resource.update(
        resource_dict={
            "metadata": {"name": dsc_resource.name},
            "spec": {"components": {DscComponents.KUEUE: {"managementState": original_state}}},
        }
    )
    state_cm.clean_up()


BATCH_JOB_FRAMEWORK = "BatchJob"


def _save_original_frameworks_to_cm(
    admin_client: DynamicClient,
    namespace: str,
    frameworks: list[str],
    kueue_dsc_state_cm_name: str = UPGRADE_KUEUE_DSC_STATE_CM_NAME,
) -> None:
    """Persist the original Kueue frameworks list to the upgrade state ConfigMap."""
    state_cm = ConfigMap(client=admin_client, name=kueue_dsc_state_cm_name, namespace=namespace)
    if state_cm.exists:
        LOGGER.info(f"Saving original Kueue frameworks {frameworks} to state ConfigMap")
        resource_dict = state_cm.instance.to_dict()
        resource_dict.setdefault("data", {})
        resource_dict["data"]["original_kueue_frameworks"] = ",".join(frameworks)
        state_cm.update(resource_dict=resource_dict)


def _get_kueue_frameworks(admin_client: DynamicClient) -> tuple[Kueue, list[str]]:
    """Return the Kueue CR and its current integrations frameworks list."""
    kueue_crs = list(Kueue.get(client=admin_client))
    if not kueue_crs:
        pytest.fail("No Kueue CR found — cannot configure BatchJob framework for upgrade test")

    kueue_cr = kueue_crs[0]
    spec = kueue_cr.instance.spec
    config = getattr(spec, "config", None)
    integrations = getattr(config, "integrations", None) if config else None
    frameworks = list(getattr(integrations, "frameworks", None) or []) if integrations else []
    return kueue_cr, frameworks


def _ensure_batch_job_framework(
    admin_client: DynamicClient,
    namespace: str,
    kueue_dsc_state_cm_name: str = UPGRADE_KUEUE_DSC_STATE_CM_NAME,
) -> None:
    """Ensure the Kueue CR includes BatchJob in its integrations frameworks list.

    RHOAI's default Kueue CR does not include BatchJob, so Kueue will not create
    Workloads for batch/v1 Jobs unless it is explicitly added. The original
    frameworks list is persisted to the upgrade state ConfigMap so teardown
    can restore it.
    """
    kueue_cr, frameworks = _get_kueue_frameworks(admin_client=admin_client)
    if BATCH_JOB_FRAMEWORK in frameworks:
        LOGGER.info("BatchJob already in Kueue integrations frameworks")
        return

    _save_original_frameworks_to_cm(
        admin_client=admin_client,
        namespace=namespace,
        frameworks=frameworks,
        kueue_dsc_state_cm_name=kueue_dsc_state_cm_name,
    )

    frameworks.append(BATCH_JOB_FRAMEWORK)
    LOGGER.info(f"Adding BatchJob to Kueue integrations frameworks: {frameworks}")
    kueue_cr.update(
        resource_dict={
            "metadata": {"name": kueue_cr.name},
            "spec": {"config": {"integrations": {"frameworks": frameworks}}},
        }
    )


def _ensure_kueue_available_for_upgrade(
    pytestconfig: pytest.Config,
    admin_client: DynamicClient,
    dsc_resource: DataScienceCluster,
    namespace: str,
    teardown_resources: bool,
) -> Generator[None, Any, Any]:
    """Ensure Kueue is Unmanaged and ready; save/restore DSC state via ConfigMap in ``namespace``."""
    kueue_dsc_state_cm_name = UPGRADE_KUEUE_DSC_STATE_CM_NAME

    if pytestconfig.option.post_upgrade:
        yield
        _restore_kueue_dsc_state(
            admin_client=admin_client,
            dsc_resource=dsc_resource,
            namespace=namespace,
            kueue_dsc_state_cm_name=kueue_dsc_state_cm_name,
        )
    else:
        if not is_kueue_operator_installed(admin_client):
            pytest.skip("Kueue operator is not installed, skipping Kueue upgrade tests")

        kueue_management_state = dsc_resource.instance.spec.components[DscComponents.KUEUE].managementState
        state_cm = ConfigMap(
            client=admin_client,
            name=kueue_dsc_state_cm_name,
            namespace=namespace,
            data={"original_management_state": kueue_management_state},
        )
        if state_cm.exists:
            pytest.fail(
                f"Unexpected existing Kueue DSC state ConfigMap '{kueue_dsc_state_cm_name}' in namespace "
                f"'{namespace}'. Clear stale upgrade state before pre-upgrade."
            )
        LOGGER.info(f"Saving original Kueue managementState '{kueue_management_state}' to ConfigMap")
        state_cm.deploy()

        if kueue_management_state != DscComponents.ManagementState.UNMANAGED:
            LOGGER.info(f"Patching Kueue from {kueue_management_state} to Unmanaged")
            ready_condition = get_dsc_ready_condition(dsc=dsc_resource)
            pre_patch_time = ready_condition.get("lastTransitionTime") if ready_condition else None
            dsc_resource.update(
                resource_dict={
                    "metadata": {"name": dsc_resource.name},
                    "spec": {
                        "components": {
                            DscComponents.KUEUE: {"managementState": DscComponents.ManagementState.UNMANAGED}
                        }
                    },
                }
            )
            wait_for_dsc_reconciliation(dsc=dsc_resource, baseline_time=pre_patch_time)
        else:
            LOGGER.info("Kueue already Unmanaged, no patch needed")

        wait_for_kueue_crds_available(client=admin_client)
        _ensure_batch_job_framework(admin_client=admin_client, namespace=namespace)
        yield

        if teardown_resources:
            _restore_kueue_dsc_state(
                admin_client=admin_client,
                dsc_resource=dsc_resource,
                namespace=namespace,
                kueue_dsc_state_cm_name=kueue_dsc_state_cm_name,
            )


def _create_kueue_upgrade_resources(
    pytestconfig: pytest.Config,
    admin_client: DynamicClient,
    namespace: str,
    local_queue_name: str,
    cluster_queue_name: str,
    resource_flavor_name: str,
    cpu_quota: int,
    memory_quota: str,
    teardown_resources: bool,
) -> Generator[LocalQueue, Any, Any]:
    """Create or look up Kueue resources for upgrade tests."""
    if pytestconfig.option.post_upgrade:
        local_queue = LocalQueue(
            client=admin_client,
            name=local_queue_name,
            cluster_queue=cluster_queue_name,
            namespace=namespace,
        )
        cluster_queue = ClusterQueue(client=admin_client, name=cluster_queue_name)
        resource_flavor = ResourceFlavor(client=admin_client, name=resource_flavor_name)
        missing_resources = [
            resource_label
            for resource_label, resource in (
                (f"LocalQueue '{local_queue_name}' in namespace '{namespace}'", local_queue),
                (f"ClusterQueue '{cluster_queue_name}'", cluster_queue),
                (f"ResourceFlavor '{resource_flavor_name}'", resource_flavor),
            )
            if not resource.exists
        ]
        if missing_resources:
            pytest.fail(
                "[POST-UPGRADE] Kueue resources missing after upgrade: "
                f"{'; '.join(missing_resources)}. "
                "Ensure pre-upgrade KServe+Kueue tests completed successfully."
            )
        yield local_queue
        if teardown_resources:
            local_queue.clean_up()
            cluster_queue.clean_up()
            resource_flavor.clean_up()
    else:
        local_queue = LocalQueue(
            client=admin_client,
            name=local_queue_name,
            cluster_queue=cluster_queue_name,
            namespace=namespace,
        )
        if local_queue.exists:
            pytest.fail(
                f"Unexpected existing LocalQueue '{local_queue_name}' in namespace '{namespace}'. "
                "Clear stale upgrade resources before pre-upgrade."
            )
        else:
            with (
                create_resource_flavor(
                    client=admin_client,
                    name=resource_flavor_name,
                    teardown=teardown_resources,
                ),
                create_cluster_queue(
                    client=admin_client,
                    name=cluster_queue_name,
                    resource_groups=kueue_resource_groups(
                        flavor_name=resource_flavor_name,
                        cpu_quota=cpu_quota,
                        memory_quota=memory_quota,
                    ),
                    teardown=teardown_resources,
                ),
                create_local_queue(
                    client=admin_client,
                    name=local_queue_name,
                    cluster_queue=cluster_queue_name,
                    namespace=namespace,
                    teardown=teardown_resources,
                ) as local_queue,
            ):
                yield local_queue


def capture_and_save_isvc_kueue_baseline(
    pytestconfig: pytest.Config,
    admin_client: DynamicClient,
    isvc: InferenceService,
) -> None:
    """Capture Kueue ISVC baseline and save ConfigMap in the ISVC namespace. No-op during post-upgrade."""
    if pytestconfig.option.post_upgrade:
        return

    baselines = {
        isvc.name: capture_isvc_kueue_baseline(client=admin_client, isvc=isvc),
    }
    save_baseline_to_configmap(
        client=admin_client,
        namespace=isvc.namespace,
        baselines=baselines,
    )


def kueue_resource_groups(
    flavor_name: str,
    cpu_quota: int,
    memory_quota: str,
) -> list[dict[str, Any]]:
    """Return Kueue ClusterQueue resource group spec for upgrade tests."""
    return [
        {
            "coveredResources": ["cpu", "memory"],
            "flavors": [
                {
                    "name": flavor_name,
                    "resources": [
                        {"name": "cpu", "nominalQuota": cpu_quota},
                        {"name": "memory", "nominalQuota": memory_quota},
                    ],
                }
            ],
        }
    ]


def save_baseline_to_configmap(
    client: DynamicClient,
    namespace: str,
    baselines: dict[str, ISVCBaseline],
    cm_name: str = UPGRADE_BASELINE_CM_NAME,
) -> ConfigMap:
    """
    Save captured baselines to a ConfigMap on the cluster.

    Args:
        client: DynamicClient instance
        namespace: Namespace where the ConfigMap will be created
        baselines: Dict mapping ISVC names to their baseline dicts

    Returns:
        The created ConfigMap
    """
    cm = ConfigMap(client=client, name=cm_name, namespace=namespace)
    if not cm.exists:
        cm = ConfigMap(
            client=client,
            name=cm_name,
            namespace=namespace,
            data={"baseline": json.dumps(baselines)},
        )
        cm.deploy()
        return cm

    # Optimistic retry loop to avoid dropping entries if concurrent writers update
    # the same baseline ConfigMap around the same time.
    last_conflict: Exception | None = None
    for _ in range(5):
        try:
            cm = ConfigMap(client=client, name=cm_name, namespace=namespace)
            if not cm.exists:
                cm = ConfigMap(
                    client=client,
                    name=cm_name,
                    namespace=namespace,
                    data={"baseline": json.dumps(baselines)},
                )
                cm.deploy()
                return cm

            cm_data = cm.instance.data or {}
            existing_data = json.loads(cm_data.get("baseline", "{}"))
            existing_data.update(baselines)
            resource_dict = cm.instance.to_dict()
            resource_dict.setdefault("data", {})
            resource_dict["data"]["baseline"] = json.dumps(existing_data)
            cm.update(resource_dict=resource_dict)
            return cm
        except Exception as exc:
            if "409" in str(exc) or "Conflict" in str(exc):
                last_conflict = exc
                continue
            raise

    raise AssertionError(
        f"Failed to update baseline ConfigMap '{cm_name}' due to repeated update conflicts."
    ) from last_conflict


def load_baseline_from_configmap(
    client: DynamicClient,
    namespace: str,
    cm_name: str = UPGRADE_BASELINE_CM_NAME,
) -> dict[str, ISVCBaseline]:
    """
    Load baselines from the ConfigMap on the cluster.

    Args:
        client: DynamicClient instance
        namespace: Namespace where the ConfigMap was created
        cm_name: Name of the ConfigMap to load from

    Returns:
        Dict mapping ISVC names to their baseline dicts

    Raises:
        AssertionError: If ConfigMap does not exist or has no baseline data
    """
    cm = ConfigMap(
        client=client,
        name=cm_name,
        namespace=namespace,
    )

    if not cm.exists:
        raise AssertionError(
            f"Baseline ConfigMap '{cm_name}' not found in namespace '{namespace}'. "
            f"Ensure pre-upgrade tests ran successfully."
        )

    cm_data = cm.instance.data or {}
    raw = cm_data.get("baseline")
    if not raw:
        raise AssertionError(f"Baseline ConfigMap '{cm_name}' has no 'baseline' key in data.")

    return json.loads(raw)


def save_auth_token_to_secret(
    client: DynamicClient,
    namespace: str,
    token: str,
) -> None:
    """
    Persist the pre-upgrade auth token into a Secret so the post-upgrade run
    can reuse the exact same token to prove that the pre-existing auth setup
    survives the upgrade.

    A Secret is used instead of a ConfigMap to avoid storing credentials in
    plaintext cluster metadata (CWE-312).

    Args:
        client: DynamicClient instance
        namespace: Namespace where the Secret will be created
        token: The bearer token to persist
    """
    secret = Secret(
        client=client,
        name=UPGRADE_AUTH_TOKEN_SECRET_NAME,
        namespace=namespace,
    )

    if secret.exists:
        resource_dict = secret.instance.to_dict()
        resource_dict.setdefault("stringData", {})
        resource_dict["stringData"]["auth_token"] = token
        secret.update(resource_dict=resource_dict)
    else:
        Secret(
            client=client,
            name=UPGRADE_AUTH_TOKEN_SECRET_NAME,
            namespace=namespace,
            type="Opaque",
            string_data={"auth_token": token},
        ).deploy()


def load_auth_token_from_secret(
    client: DynamicClient,
    namespace: str,
) -> str:
    """
    Load the pre-upgrade auth token from the Secret.

    Args:
        client: DynamicClient instance
        namespace: Namespace where the Secret lives

    Returns:
        The pre-upgrade bearer token

    Raises:
        AssertionError: If Secret or token key is missing
    """
    import base64

    secret = Secret(
        client=client,
        name=UPGRADE_AUTH_TOKEN_SECRET_NAME,
        namespace=namespace,
    )

    if not secret.exists:
        raise AssertionError(
            f"Auth token Secret '{UPGRADE_AUTH_TOKEN_SECRET_NAME}' not found in namespace '{namespace}'. "
            f"Ensure pre-upgrade tests ran successfully."
        )

    secret_data = secret.instance.data or {}
    encoded_token = secret_data.get("auth_token")
    if not encoded_token:
        raise AssertionError(
            f"Auth token Secret '{UPGRADE_AUTH_TOKEN_SECRET_NAME}' has no 'auth_token' key. "
            f"Ensure the pre-upgrade auth tests captured the token."
        )

    return base64.b64decode(encoded_token).decode()


def get_isvc_baseline(baselines: dict[str, ISVCBaseline], isvc_name: str) -> ISVCBaseline:
    """
    Retrieve the baseline for a specific ISVC, failing fast if missing.

    Args:
        baselines: Dict mapping ISVC names to their baseline dicts
        isvc_name: Name of the InferenceService

    Returns:
        The ISVCBaseline for the given ISVC

    Raises:
        AssertionError: If the baseline is missing for this ISVC
    """
    baseline = baselines.get(isvc_name)
    assert baseline is not None, (
        f"Missing baseline for InferenceService '{isvc_name}'. "
        f"Ensure pre-upgrade tests captured the baseline. Available: {sorted(baselines.keys())}"
    )
    return baseline


def verify_isvc_pods_not_restarted_against_baseline(
    client: DynamicClient,
    isvc: InferenceService,
    baseline_restart_counts: dict[str, dict[str, int]],
    *,
    allow_new_pods: bool = False,
) -> None:
    """
    Verify that pod restart counts have not increased since the pre-upgrade baseline.

    Args:
        client: DynamicClient instance
        isvc: InferenceService instance
        baseline_restart_counts: Pre-upgrade restart counts per pod per container
        allow_new_pods: When True, additional pods are permitted (e.g. Kueue-gated pods
            that were not in the baseline because they had no containerStatuses yet).

    Raises:
        PodContainersRestartError: If any baseline pod is missing or any container's
            restart count increased
    """
    pods = get_pods_by_isvc_label(client=client, isvc=isvc)
    increased_containers: dict[str, list[str]] = {}

    current_pod_names = {pod.name for pod in pods}
    baseline_pod_names = set(baseline_restart_counts.keys())
    missing_pods = baseline_pod_names - current_pod_names
    new_pods = current_pod_names - baseline_pod_names
    if missing_pods:
        raise PodContainersRestartError(
            f"Missing pods from baseline for {isvc.name}: {sorted(missing_pods)}. "
            f"Expected pods: {sorted(baseline_pod_names)}"
        )
    if new_pods and not allow_new_pods:
        raise PodContainersRestartError(
            f"Unexpected new pods appeared for {isvc.name}: {sorted(new_pods)}. "
            f"Baseline pods: {sorted(baseline_pod_names)}"
        )

    for pod in pods:
        if pod.name not in baseline_restart_counts:
            if allow_new_pods:
                statuses = pod.instance.status.containerStatuses or []
                for container in statuses:
                    if container.restartCount > 0:
                        increased_containers.setdefault(pod.name, []).append(
                            f"{container.name} (pre=0, post={container.restartCount})"
                        )
            continue
        statuses = pod.instance.status.containerStatuses or []
        pod_baseline = baseline_restart_counts[pod.name]
        if not statuses and pod_baseline:
            raise PodContainersRestartError(
                f"Container statuses missing after upgrade for pod {pod.name}; "
                f"baseline expected {sorted(pod_baseline.keys())}"
            )

        current_container_names = {container.name for container in statuses}
        missing_containers = set(pod_baseline.keys()) - current_container_names
        if missing_containers:
            raise PodContainersRestartError(
                f"Container set changed after upgrade for pod {pod.name}: "
                f"missing containers {sorted(missing_containers)}"
            )

        for container in statuses:
            if container.name not in pod_baseline:
                raise PodContainersRestartError(
                    f"Container set changed after upgrade for pod {pod.name}: new container '{container.name}'"
                )
            pre_count = pod_baseline[container.name]
            if container.restartCount > pre_count:
                increased_containers.setdefault(pod.name, []).append(
                    f"{container.name} (pre={pre_count}, post={container.restartCount})"
                )

    if increased_containers:
        raise PodContainersRestartError(f"Container restart counts increased after upgrade: {increased_containers}")


# ---------------------------------------------------------------------------
# Utils functions used by LLMInferenceService upgrade tests
# ---------------------------------------------------------------------------


class LLMISVCBaseline(TypedDict):
    namespace: str
    pre_upgrade_rhoai_version: str
    spec_generation: int
    url: str
    replicas: int
    model_uri: str
    kueue_integration_stats: dict[str, int]
    config_ref_names: list[str]
    config_ref_pins: dict[str, str]
    container_images: dict[str, dict[str, str]]
    restart_counts: dict[str, dict[str, int]]


def capture_llmisvc_baseline(
    client: DynamicClient,
    llmisvc: LLMInferenceService,
) -> LLMISVCBaseline:
    """Capture pre-upgrade state using the same getter functions that post-upgrade tests use."""
    from utilities.infra import get_product_version

    LOGGER.info(event=f"[BASELINE] Capturing baseline for LLMISVC '{llmisvc.name}' in ns '{llmisvc.namespace}'")

    baseline: LLMISVCBaseline = {
        "namespace": llmisvc.namespace,
        "pre_upgrade_rhoai_version": str(get_product_version(admin_client=client)),
        "spec_generation": get_llmisvc_generation(llmisvc=llmisvc),
        "url": get_llmisvc_url(llmisvc=llmisvc),
        "replicas": get_llmisvc_replicas(llmisvc=llmisvc),
        "model_uri": get_llmisvc_model_uri(llmisvc=llmisvc),
        "kueue_integration_stats": get_llmisvc_kueue_integration_stats(client=client, llmisvc=llmisvc),
        "config_ref_names": get_llmisvc_config_ref_names(llmisvc=llmisvc),
        "config_ref_pins": get_llmisvc_config_ref_pins(llmisvc=llmisvc),
        "container_images": get_llmisvc_container_images(client=client, llmisvc=llmisvc),
        "restart_counts": get_llmisvc_restart_counts(client=client, llmisvc=llmisvc),
    }

    LOGGER.info(event=f"[BASELINE] Captured baseline for '{llmisvc.name}'", baseline=baseline)
    return baseline


def _get_llmisvc_pods(client: DynamicClient, llmisvc: LLMInferenceService) -> list:
    """Fetch all pods associated with an LLMInferenceService.

    Args:
        client: Kubernetes dynamic client.
        llmisvc: The LLMInferenceService to get pods for.

    Returns:
        List of Pod objects (workload replicas + router-scheduler).
    """
    from ocp_resources.pod import Pod

    return list(
        Pod.get(
            client=client,
            namespace=llmisvc.namespace,
            label_selector=(
                f"{Pod.ApiGroup.APP_KUBERNETES_IO}/part-of=llminferenceservice,"
                f"{Pod.ApiGroup.APP_KUBERNETES_IO}/name={llmisvc.name}"
            ),
        )
    )


# --- Getter functions ---


def get_llmisvc_generation(llmisvc: LLMInferenceService) -> int:
    """Get status.observedGeneration from an LLMInferenceService.

    Uses observedGeneration (not metadata.generation) because it only changes
    when the controller has actually reconciled a new spec — a webhook or
    defaulting that bumps metadata.generation without a real spec change
    won't trigger a false positive.

    Returns:
        The last generation the controller reconciled.
    """
    return llmisvc.instance.status.observedGeneration


def get_llmisvc_url(llmisvc: LLMInferenceService) -> str:
    """Get the serving URL from an LLMInferenceService status.

    Used by capture_llmisvc_baseline (pre-upgrade) and post-upgrade tests.

    Returns:
        The URL string.
    """
    return llmisvc.instance.status.url


def get_llmisvc_replicas(llmisvc: LLMInferenceService) -> int:
    """Get spec.replicas from an LLMInferenceService.

    Used by capture_llmisvc_baseline (pre-upgrade) and post-upgrade tests.

    Returns:
        The replica count.
    """
    return llmisvc.instance.spec.replicas


def get_llmisvc_model_uri(llmisvc: LLMInferenceService) -> str:
    """Get the model URI from an LLMInferenceService spec.

    Used by capture_llmisvc_baseline (pre-upgrade) and post-upgrade tests.

    Returns:
        The model URI string.
    """
    return llmisvc.instance.spec.model.uri


def get_llmisvc_config_ref_pins(llmisvc: LLMInferenceService) -> dict[str, str]:
    """Get config ref annotation key-value pairs from LLMInferenceService status."""
    _CONFIG_REF_ANNOTATION_PREFIX = "serving.kserve.io/config-llm-"
    annotations = getattr(llmisvc.instance.status, "annotations", None) or {}
    return {key: value for key, value in annotations.items() if key.startswith(_CONFIG_REF_ANNOTATION_PREFIX) and value}


def get_llmisvc_config_ref_names(llmisvc: LLMInferenceService) -> list[str]:
    """Get LLMInferenceServiceConfig CR names from status annotations.

    Returns:
        Sorted list of config ref names (annotation values).
    """
    return sorted(get_llmisvc_config_ref_pins(llmisvc=llmisvc).values())


def get_llmisvc_container_images(client: DynamicClient, llmisvc: LLMInferenceService) -> dict[str, dict[str, str]]:
    """Get container images for all pods associated with an LLMInferenceService.

    Used by capture_llmisvc_baseline (pre-upgrade) and post-upgrade tests.

    Returns:
        Dict mapping pod name to {container_name: image} for each pod.
    """
    pods = _get_llmisvc_pods(client=client, llmisvc=llmisvc)
    return {pod.name: {container.name: container.image for container in pod.instance.spec.containers} for pod in pods}


def get_llmisvc_restart_counts(client: DynamicClient, llmisvc: LLMInferenceService) -> dict[str, dict[str, int]]:
    """Get container restart counts for all pods associated with an LLMInferenceService.

    Used by capture_llmisvc_baseline (pre-upgrade) and post-upgrade tests.

    Returns:
        Dict mapping pod name to {container_name: restart_count} for each pod.
    """
    pods = _get_llmisvc_pods(client=client, llmisvc=llmisvc)
    return {
        pod.name: {
            container.name: container.restartCount for container in (pod.instance.status.containerStatuses or [])
        }
        for pod in pods
    }


def get_llmisvc_kueue_integration_stats(client: DynamicClient, llmisvc: LLMInferenceService) -> dict[str, int]:
    """Get Kueue integration stats (running and gated pod counts) for an LLMInferenceService.

    Used by capture_llmisvc_baseline (pre-upgrade) and post-upgrade tests.

    Returns:
        Dict with "running" and "gated" counts.
    """
    from utilities.kueue_utils import check_gated_pods_and_running_pods

    selector_labels = [f"app.kubernetes.io/name={llmisvc.name}", "kserve.io/component=workload"]
    running, gated = check_gated_pods_and_running_pods(
        labels=selector_labels,
        namespace=llmisvc.namespace,
        admin_client=client,
    )
    return {"running": running, "gated": gated}


# --- Verify functions ---
# Used by post-upgrade tests to assert cluster state matches the pre-upgrade baseline.


def verify_llmisvc_exists(llmisvc: LLMInferenceService, baseline: dict) -> None:
    """Verify LLMInferenceService exists after upgrade.

    Steps:
        1. Assert the LLMInferenceService resource exists on the cluster.
        2. Log the pre-upgrade RHOAI version from baseline.

    Args:
        llmisvc: The LLMInferenceService to verify.
        baseline: Pre-upgrade baseline dict.

    Raises:
        AssertionError: If the LLMInferenceService does not exist.
    """
    assert llmisvc.exists, f"LLMInferenceService '{llmisvc.name}' not found after upgrade"
    pre_version = baseline.get("pre_upgrade_rhoai_version", "unknown")
    LOGGER.info(event=f"[POST-UPGRADE] PASS: '{llmisvc.name}' exists, pre_upgrade_rhoai_version={pre_version}")


def verify_llmisvc_generation_unchanged(llmisvc: LLMInferenceService, baseline: dict) -> None:
    """Verify observedGeneration has not changed during the upgrade.

    Steps:
        1. Get status.observedGeneration from the LLMInferenceService.
        2. Compare against the pre-upgrade baseline value.
        3. Assert generation has not changed.

    Args:
        llmisvc: The LLMInferenceService to verify.
        baseline: Pre-upgrade baseline dict.

    Raises:
        AssertionError: If generation has changed.
    """
    expected = baseline["spec_generation"]
    current = get_llmisvc_generation(llmisvc=llmisvc)
    LOGGER.info(event=f"[POST-UPGRADE] generation: expected={expected}, current={current}")
    assert current == expected, f"generation changed: {expected} -> {current}"


def verify_llmisvc_url_unchanged(llmisvc: LLMInferenceService, baseline: dict) -> None:
    """Verify the serving URL has not changed during the upgrade.

    Steps:
        1. Get the serving URL from the LLMInferenceService status.
        2. Compare against the pre-upgrade baseline URL.
        3. Assert the URL has not changed.

    Args:
        llmisvc: The LLMInferenceService to verify.
        baseline: Pre-upgrade baseline dict.

    Raises:
        AssertionError: If the URL has changed.
    """
    expected = baseline["url"]
    current = get_llmisvc_url(llmisvc=llmisvc)
    LOGGER.info(event=f"[POST-UPGRADE] url: expected={expected}, current={current}")
    if expected:
        assert current == expected, f"URL changed: {expected} -> {current}"


def verify_llmisvc_replicas_unchanged(llmisvc: LLMInferenceService, baseline: dict) -> None:
    """Verify spec.replicas has not changed during the upgrade.

    Steps:
        1. Get spec.replicas from the LLMInferenceService.
        2. Compare against the pre-upgrade baseline value.
        3. Assert replicas have not changed.

    Args:
        llmisvc: The LLMInferenceService to verify.
        baseline: Pre-upgrade baseline dict.

    Raises:
        AssertionError: If replicas have changed.
    """
    expected = baseline["replicas"]
    current = get_llmisvc_replicas(llmisvc=llmisvc)
    LOGGER.info(event=f"[POST-UPGRADE] replicas: expected={expected}, current={current}")
    assert current == expected, f"replicas changed: {expected} -> {current}"


def verify_llmisvc_model_uri_unchanged(llmisvc: LLMInferenceService, baseline: dict) -> None:
    """Verify the model URI has not changed during the upgrade.

    Steps:
        1. Get the model URI from the LLMInferenceService spec.
        2. Compare against the pre-upgrade baseline value.
        3. Assert the model URI has not changed.

    Skips if model_uri is absent from baseline and pre-upgrade was 3.3 (field not captured).

    Args:
        llmisvc: The LLMInferenceService to verify.
        baseline: Pre-upgrade baseline dict.

    Raises:
        AssertionError: If the model URI has changed.
    """
    import pytest

    pre_upgrade_rhoai_version = baseline.get("pre_upgrade_rhoai_version")
    expected = baseline.get("model_uri")
    if expected is None and (pre_upgrade_rhoai_version is None or pre_upgrade_rhoai_version.startswith("3.3")):
        reason = f"model_uri not in baseline — pre-upgrade was {pre_upgrade_rhoai_version}, field not captured"
        LOGGER.info(event=f"[POST-UPGRADE] SKIP: {reason}")
        pytest.skip(reason=reason)

    current = get_llmisvc_model_uri(llmisvc=llmisvc)
    LOGGER.info(event=f"[POST-UPGRADE] model_uri: expected={expected}, current={current}")
    assert current == expected, f"model URI changed: {expected} -> {current}"


def verify_llmisvc_container_images_unchanged(
    client: DynamicClient, llmisvc: LLMInferenceService, baseline: dict
) -> None:
    """Verify container images have not changed during the upgrade.

    Steps:
        1. Get all container images from the LLMInferenceService pods.
        2. Compare against the pre-upgrade baseline images.
        3. Assert container images have not changed.

    Args:
        client: Kubernetes dynamic client.
        llmisvc: The LLMInferenceService to verify.
        baseline: Pre-upgrade baseline dict.

    Raises:
        AssertionError: If container images have changed.
    """
    expected = baseline["container_images"]
    current = get_llmisvc_container_images(client=client, llmisvc=llmisvc)
    LOGGER.info(event=f"[POST-UPGRADE] container_images: expected={expected}, current={current}")
    assert current == expected, f"container images changed: {expected} -> {current}"


def verify_llmisvc_restart_counts_unchanged(
    client: DynamicClient, llmisvc: LLMInferenceService, baseline: dict
) -> None:
    """Verify no container has restarted during the upgrade.

    Steps:
        1. Get restart counts for all containers in the LLMInferenceService pods.
        2. Compare against the pre-upgrade baseline restart counts.
        3. Assert no container has restarted.

    Args:
        client: Kubernetes dynamic client.
        llmisvc: The LLMInferenceService to verify.
        baseline: Pre-upgrade baseline dict.

    Raises:
        AssertionError: If any container has restarted.
    """
    expected = baseline["restart_counts"]
    current = get_llmisvc_restart_counts(client=client, llmisvc=llmisvc)
    LOGGER.info(event=f"[POST-UPGRADE] restart_counts: expected={expected}, current={current}")
    assert current == expected, f"restart counts changed: {expected} -> {current}"


def verify_llmisvc_config_refs_unchanged(llmisvc: LLMInferenceService, baseline: dict) -> None:
    """Verify pre-upgrade configuration pins are preserved after upgrade.

    Additional post-upgrade pins are allowed (new product version may add pins).
    A missing or changed pre-upgrade pin fails the test.

    Falls back to name-set comparison when the baseline lacks config_ref_pins
    (pre-upgrade ran before this patch).
    """
    expected_pins = baseline.get("config_ref_pins")
    if expected_pins is not None:
        current_pins = get_llmisvc_config_ref_pins(llmisvc=llmisvc)

        pin_errors = {
            key: {"expected": value, "current": current_pins.get(key)}
            for key, value in expected_pins.items()
            if current_pins.get(key) != value
        }

        added_pins = {key: value for key, value in current_pins.items() if key not in expected_pins}

        LOGGER.info(
            event="[POST-UPGRADE] config_ref_pins",
            expected=expected_pins,
            current=current_pins,
            added=added_pins,
            errors=pin_errors,
        )

        assert not pin_errors, f"Configuration pins changed or missing after upgrade: {pin_errors}"
        return

    expected_names = set(baseline["config_ref_names"])
    current_names = set(get_llmisvc_config_ref_names(llmisvc=llmisvc))
    missing_names = expected_names - current_names

    LOGGER.info(
        event="[POST-UPGRADE] config_refs (legacy name comparison)",
        expected=sorted(expected_names),
        current=sorted(current_names),
        missing=sorted(missing_names),
    )

    assert not missing_names, f"Configuration ref names missing after upgrade: {sorted(missing_names)}"


def verify_llmisvc_gateway(gateway: Gateway) -> None:
    """Verify that the openshift-ai-inference Gateway exists and has Accepted and Programmed conditions.

    Steps:
        1. Assert the Gateway resource exists.
        2. Assert the Gateway has Accepted condition set to True.
        3. Assert the Gateway has Programmed condition set to True.

    Args:
        gateway: The Gateway instance to verify.

    Raises:
        AssertionError: If gateway does not exist, is not accepted, or is not programmed.
    """
    LOGGER.info(event=f"[POST-UPGRADE] Gateway check: '{gateway.name}' in ns '{gateway.namespace}'")
    assert gateway.exists, f"Gateway {gateway.name} does not exist in namespace {gateway.namespace}"

    conditions = gateway.instance.status.get("conditions", [])
    LOGGER.info(event=f"[POST-UPGRADE] Gateway conditions: {conditions}")
    is_accepted = any(
        condition.get("type") == "Accepted" and condition.get("status") == "True" for condition in conditions
    )
    is_programmed = any(
        condition.get("type") == "Programmed" and condition.get("status") == "True" for condition in conditions
    )
    LOGGER.info(event=f"[POST-UPGRADE] Gateway Accepted: {is_accepted}, Programmed: {is_programmed}")
    assert is_accepted, f"Gateway {gateway.name} is not Accepted. Conditions: {conditions}"
    assert is_programmed, f"Gateway {gateway.name} is not Programmed (not routing traffic). Conditions: {conditions}"
    LOGGER.info(event=f"[POST-UPGRADE] PASS: Gateway '{gateway.name}' is Accepted and Programmed")


def verify_llmisvc_config_refs_exist(
    client: DynamicClient,
    llmisvc: LLMInferenceService,
    baseline: dict,
) -> None:
    """Verify that LLMInferenceServiceConfig CRs referenced pre-upgrade still exist.

    Derives CR names from ``config_ref_pins`` values when available, falls back
    to ``config_ref_names`` for baselines captured before this patch.

    Args:
        client: Kubernetes dynamic client.
        llmisvc: The LLMInferenceService to verify.
        baseline: Pre-upgrade baseline dict.

    Raises:
        AssertionError: If any config CR is missing after upgrade.
    """
    import pytest
    from pytest_testconfig import config as py_config

    from utilities.resources.llm_inference_service_config import LLMInferenceServiceConfig

    LLMISVC_CONFIG_NAMESPACE = py_config["applications_namespace"]
    config_ref_pins = baseline.get("config_ref_pins")
    if config_ref_pins is not None:
        config_ref_names = sorted(config_ref_pins.values())
    else:
        config_ref_names = baseline["config_ref_names"]
    if not config_ref_names:
        pre_upgrade_rhoai_version = baseline.get("pre_upgrade_rhoai_version", "unknown")
        pytest.skip(reason=f"No config refs in baseline — pre-upgrade version was {pre_upgrade_rhoai_version}")
    LOGGER.info(
        event=f"[POST-UPGRADE] Config refs check for '{llmisvc.name}': "
        f"{len(config_ref_names)} ref(s) to verify in ns '{LLMISVC_CONFIG_NAMESPACE}': {config_ref_names}"
    )
    missing: list[str] = []
    for config_name in config_ref_names:
        config_cr = LLMInferenceServiceConfig(client=client, name=config_name, namespace=LLMISVC_CONFIG_NAMESPACE)
        if config_cr.exists:
            LOGGER.info(event=f"[POST-UPGRADE] LLMInferenceServiceConfig '{config_name}': found")
        else:
            LOGGER.warning(event=f"[POST-UPGRADE] LLMInferenceServiceConfig '{config_name}': MISSING")
            missing.append(config_name)
    assert not missing, f"LLMInferenceServiceConfig CRs missing after upgrade for '{llmisvc.name}': {missing}"
    LOGGER.info(event=f"[POST-UPGRADE] PASS: All {len(config_ref_names)} config ref(s) still exist")


def verify_llmisvc_controller_healthy(client: DynamicClient) -> None:
    """Verify llmisvc-controller-manager Deployment is Available.

    Steps:
        1. Get the llmisvc-controller-manager Deployment in the applications namespace.
        2. Assert the Available condition is True.

    Args:
        client: Kubernetes dynamic client.

    Raises:
        AssertionError: If the Deployment does not exist or is not Available.
    """
    from pytest_testconfig import config as py_config

    apps_namespace = py_config["applications_namespace"]
    LOGGER.info(event="[POST-UPGRADE] Checking llmisvc-controller-manager health")
    deploy = Deployment(client=client, name="llmisvc-controller-manager", namespace=apps_namespace)
    assert deploy.exists, "llmisvc-controller-manager Deployment not found"
    conditions = deploy.instance.status.conditions or []
    available = next((condition for condition in conditions if condition.type == "Available"), None)
    assert available, "llmisvc-controller-manager has no Available condition"
    LOGGER.info(event=f"[POST-UPGRADE] llmisvc-controller-manager Available: {available.status}")
    assert available.status == "True", (
        f"llmisvc-controller-manager not Available: status={available.status}, "
        f"reason={getattr(available, 'reason', 'N/A')}"
    )
    LOGGER.info(event="[POST-UPGRADE] PASS: llmisvc-controller-manager is Available")


def verify_llmisvc_inference_pool_exists(client: DynamicClient, llmisvc: LLMInferenceService) -> None:
    """Verify InferencePool exists and is owned by the LLMInferenceService.

    Steps:
        1. Look up the InferencePool resource by name convention ({llmisvc.name}-inference-pool).
        2. Assert it exists in the LLMInferenceService namespace.
        3. Assert it is owned by the LLMInferenceService via ownerReferences.

    Args:
        client: Kubernetes dynamic client.
        llmisvc: The LLMInferenceService to verify.

    Raises:
        AssertionError: If InferencePool does not exist or is not owned by the LLMInferenceService.
    """
    pool_name = f"{llmisvc.name}-inference-pool"
    LOGGER.info(event=f"[POST-UPGRADE] InferencePool check: '{pool_name}' in ns '{llmisvc.namespace}'")
    pool = InferencePool(client=client, name=pool_name, namespace=llmisvc.namespace)
    assert pool.exists, f"InferencePool '{pool_name}' not found in namespace '{llmisvc.namespace}'"
    LOGGER.info(event=f"[POST-UPGRADE] InferencePool '{pool_name}' exists")
    owner_refs = pool.instance.metadata.ownerReferences or []
    LOGGER.info(event=f"[POST-UPGRADE] InferencePool ownerReferences: {owner_refs}")
    owned = any(ref.name == llmisvc.name and ref.kind == "LLMInferenceService" for ref in owner_refs)
    assert owned, f"InferencePool '{pool_name}' is not owned by '{llmisvc.name}'. Owners: {owner_refs}"
    LOGGER.info(event=f"[POST-UPGRADE] PASS: InferencePool '{pool_name}' exists and is owned by '{llmisvc.name}'")


def verify_llmisvc_httproute_exists(client: DynamicClient, llmisvc: LLMInferenceService) -> None:
    """Verify HTTPRoute exists for the LLMInferenceService.

    Steps:
        1. List HTTPRoutes in the LLMInferenceService namespace.
        2. Find routes matching the LLMInferenceService name.
        3. Assert at least one matching HTTPRoute exists.

    Args:
        client: Kubernetes dynamic client.
        llmisvc: The LLMInferenceService to verify.

    Raises:
        AssertionError: If no matching HTTPRoute is found.
    """

    routes = list(
        HTTPRoute.get(
            client=client,
            namespace=llmisvc.namespace,
            label_selector=f"app.kubernetes.io/name={llmisvc.name},app.kubernetes.io/part-of=llminferenceservice",
        )
    )
    LOGGER.info(event=f"[POST-UPGRADE] HTTPRoute check for '{llmisvc.name}': found {len(routes)} route(s)")
    assert routes, f"No HTTPRoute found for '{llmisvc.name}' in namespace '{llmisvc.namespace}'"
    LOGGER.info(event=f"[POST-UPGRADE] HTTPRoute '{routes[0].name}' exists")
    LOGGER.info(event=f"[POST-UPGRADE] PASS: HTTPRoute exists for '{llmisvc.name}'")
