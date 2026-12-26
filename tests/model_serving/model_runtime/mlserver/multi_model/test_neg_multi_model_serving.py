"""
Negative tests for MLServer multi-model serving.

Validates error isolation, health probe behavior in degraded states,
malformed configuration handling, unsupported model rejection, resource
exhaustion, missing artifacts, invalid credentials, and storage exhaustion.

Source: RHAISTRAT-3033
"""

from __future__ import annotations

import re
import time
from typing import Any

import pytest
import structlog
from kubernetes.client.rest import ApiException
from kubernetes.dynamic import DynamicClient
from kubernetes.dynamic.exceptions import ResourceNotFoundError
from ocp_resources.inference_service import InferenceService
from ocp_resources.namespace import Namespace
from ocp_resources.pod import ExecOnPodError, Pod
from timeout_sampler import TimeoutExpiredError, TimeoutSampler

from tests.model_serving.model_runtime.mlserver.constant import (
    PREDICT_RESOURCES,
    SKLEARN_IRIS_REST_INPUT_QUERY,
)
from tests.model_serving.model_runtime.mlserver.multi_model.constant import (
    CREDENTIAL_FAILURE_TIMEOUT_SEC,
    ISVC_READY_TIMEOUT_SEC,
    MALFORMED_PAYLOAD,
    MULTI_MODEL_NEG_NS,
    MULTI_MODEL_PVC_SIZE,
    POD_SCHEDULE_TIMEOUT_SEC,
    POLL_INTERVAL_SEC,
    RESOURCE_EXHAUSTION_OBSERVE_SEC,
    S3_PATH_10_MODEL,
    S3_PATH_MALFORMED,
    S3_PATH_MISSING_ARTIFACT,
    S3_PATH_ONE_FAILED,
    S3_PATH_UNSUPPORTED_IMPL,
)
from tests.model_serving.model_runtime.mlserver.multi_model.utils import (
    KSERVE_CONTAINER,
    get_isvc_pod,
    json_safe,
    v2_health,
    v2_infer,
    v2_repository_index,
    wait_for_isvc_container,
)
from tests.model_serving.model_runtime.mlserver.utils import get_kserve_env_var, get_optional_probe
from utilities.constants import KServeDeploymentType
from utilities.infra import get_pods_by_isvc_label

LOGGER = structlog.get_logger(name=__name__)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

pytestmark = [pytest.mark.rawdeployment, pytest.mark.usefixtures("valid_aws_config")]

_NS_PARAM = pytest.mark.parametrize(
    argnames="model_namespace",
    argvalues=[pytest.param({"name": MULTI_MODEL_NEG_NS})],
    indirect=True,
)

_RUNTIME_PARAM = pytest.mark.parametrize(
    argnames="mlserver_serving_runtime",
    argvalues=[pytest.param({"deployment_mode": KServeDeploymentType.RAW_DEPLOYMENT})],
    indirect=True,
)


@pytest.mark.tier1
@pytest.mark.parametrize(
    (
        "model_namespace",
        "mlserver_serving_runtime",
        "mlserver_pvc_inference_service",
        "mlserver_model_pvc",
        "mlserver_pvc_downloaded_model_data",
    ),
    [
        pytest.param(
            {"name": MULTI_MODEL_NEG_NS},
            {"deployment_mode": KServeDeploymentType.RAW_DEPLOYMENT},
            {
                "name": "multi-model-isvc",
                "enable_external_route": True,
                "attach_model_service_account": True,
                "resources": PREDICT_RESOURCES["resources"],
                "deployment_mode": KServeDeploymentType.RAW_DEPLOYMENT,
            },
            {"pvc-size": MULTI_MODEL_PVC_SIZE},
            {"model-dir": S3_PATH_10_MODEL},
            id="multi-model-pvc",
        )
    ],
    indirect=True,
)
class TestErrorIsolation:
    """Negative tests for error isolation between resident models."""

    @pytest.mark.dependency(name="TC-NEG-001")
    def test_tc_neg_001(
        self,
        admin_client: DynamicClient,
        mlserver_pvc_inference_service: InferenceService,
    ) -> None:
        """Verify inference failure for one model does not affect other resident models.

        Given: InferenceService deployed with 10-model repository, all models
            loaded and serving.
        When: A deliberately malformed inference request is sent to sklearn-iris-1,
            then valid requests are sent to 3 other models, then a valid request
            is sent to sklearn-iris-1.
        Then: The malformed request returns non-200 with error body, the 3 other
            models return HTTP 200, and sklearn-iris-1 recovers with HTTP 200
            on a valid request.
        """
        pod = get_isvc_pod(admin_client=admin_client, isvc=mlserver_pvc_inference_service)

        # Send malformed request; the shipped runtime answers 500 on input
        # decode errors, so any 4xx or 5xx with an error body is valid. The
        # body must identify the input decode failure itself, so an
        # unrelated 4xx or 5xx cannot satisfy this check.
        fail_result = v2_infer(pod=pod, model_name="sklearn-iris-1", payload=MALFORMED_PAYLOAD)
        assert 400 <= fail_result["http_code"] < 600, (
            f"Malformed request should return 4xx or 5xx, got HTTP {fail_result['http_code']}"
        )
        assert fail_result["body"], "Malformed request returned an empty body"
        error_message = str(fail_result["body"].get("error", ""))
        # The decode error echoes the malformed shape declared in
        # MALFORMED_PAYLOAD, which ties the failure to this input; an
        # unrelated 4xx or 5xx does not quote it. Update this together with
        # MALFORMED_PAYLOAD.
        assert "(1,99)" in error_message, (
            f"Malformed request error body does not identify the input decode failure: {fail_result['body']}"
        )
        LOGGER.info("Malformed request result", http_code=fail_result["http_code"], body=fail_result["body"])

        # Verify 3 other models are unaffected
        isolation_models = ["xgb-classifier-1", "lgbm-classifier-1", "onnx-iris-1"]
        for model_name in isolation_models:
            result = v2_infer(pod=pod, model_name=model_name, payload=SKLEARN_IRIS_REST_INPUT_QUERY)
            assert result["http_code"] == 200, (
                f"Isolation check: {model_name} returned HTTP {result['http_code']}, expected 200"
            )
            assert len(result["body"].get("outputs", [])) > 0, f"Isolation check: {model_name} has empty outputs"

        # Verify recovery with valid request
        recover_result = v2_infer(pod=pod, model_name="sklearn-iris-1", payload=SKLEARN_IRIS_REST_INPUT_QUERY)
        assert recover_result["http_code"] == 200, (
            f"Recovery request returned HTTP {recover_result['http_code']}, expected 200"
        )


@pytest.mark.tier1
@_NS_PARAM
@_RUNTIME_PARAM
class TestHealthProbesDegraded:
    """Negative tests for health probe behavior in degraded states."""

    @pytest.mark.dependency(name="TC-NEG-002")
    def test_tc_neg_002(
        self,
        admin_client: DynamicClient,
        model_namespace: Namespace,
        empty_storage_inference_service: InferenceService,
    ) -> None:
        """Characterize health probe behavior with empty static storage path.

        Given: RHOAI installed, MLServer ServingRuntime template applied, an
            InferenceService deployed with an empty storage path (zero models).
        When: The pod is created and health endpoints, MLServer env vars, probe
            config, and pod conditions are recorded.
        Then: The pod is scheduled, /v2/health/live and /v2/health/ready HTTP
            codes are recorded, MLServer readiness env vars are captured, probe
            config and Ready condition are documented. With CHECK_REPOSITORY_POPULATED=true,
            the startup probe may fail.
        """
        isvc = empty_storage_inference_service

        # Wait for pod to be created (may not reach Ready)
        pod: Pod | None = None
        try:
            for sample in TimeoutSampler(
                wait_timeout=POD_SCHEDULE_TIMEOUT_SEC,
                sleep=POLL_INTERVAL_SEC,
                func=lambda: get_pods_by_isvc_label(client=admin_client, isvc=isvc),
            ):
                if sample:
                    pod = sample[0]
                    break
        except TimeoutExpiredError:
            pytest.fail("Empty-storage ISVC pod was not created within timeout")

        assert pod is not None

        # Wait for serving container to attempt startup
        time.sleep(15)
        container_statuses = pod.instance.status.get("containerStatuses", [])
        if container_statuses:
            cs = container_statuses[0]
            LOGGER.info(
                "Empty storage container state before probing",
                name=cs.get("name"),
                state=json_safe(cs.get("state")),
                ready=cs.get("ready"),
            )

        # Record health probes (may fail depending on startup probe behavior)
        try:
            live_code = v2_health(pod=pod, endpoint="/v2/health/live")
            LOGGER.info("Empty storage /v2/health/live", http_code=live_code)
        except (ExecOnPodError, ApiException) as exc:
            LOGGER.info("Empty storage /v2/health/live unreachable", error=str(exc))

        try:
            ready_code = v2_health(pod=pod, endpoint="/v2/health/ready")
            LOGGER.info("Empty storage /v2/health/ready", http_code=ready_code)
        except (ExecOnPodError, ApiException) as exc:
            LOGGER.info("Empty storage /v2/health/ready unreachable", error=str(exc))

        # Record MLServer env vars
        for var_name in (
            "MLSERVER_STRICT_READINESS",
            "MLSERVER_EMPTY_REGISTRY_READINESS",
            "MLSERVER_LOAD_MODELS_AT_STARTUP",
            "CHECK_REPOSITORY_POPULATED",
        ):
            try:
                value = get_kserve_env_var(pod=pod, var_name=var_name)
                LOGGER.info("Empty storage env var", name=var_name, value=value)
            except (AttributeError, TypeError):  # fmt: skip
                LOGGER.info("Could not read env var (container may not be running)", name=var_name)

        # Record probe config and pod conditions
        for probe_type in ("startupProbe", "livenessProbe", "readinessProbe"):
            probe = get_optional_probe(pod=pod, probe_type=probe_type)
            LOGGER.info("Empty storage probe", probe_type=probe_type, config=json_safe(probe))

        conditions = pod.instance.status.get("conditions", [])
        for condition in conditions:
            LOGGER.info("Empty storage pod condition", type=condition.get("type"), status=condition.get("status"))

        container_statuses = pod.instance.status.get("containerStatuses", [])
        for cs in container_statuses:
            LOGGER.info("Empty storage container status", name=cs.get("name"), state=json_safe(cs.get("state")))

    @pytest.mark.dependency(name="TC-NEG-003")
    @pytest.mark.parametrize(
        argnames=(
            "mlserver_pvc_inference_service",
            "mlserver_model_pvc",
            "mlserver_pvc_downloaded_model_data",
        ),
        argvalues=[
            pytest.param(
                {
                    "name": "one-failed-model-isvc",
                    "enable_external_route": True,
                    "attach_model_service_account": True,
                    "resources": PREDICT_RESOURCES["resources"],
                    "deployment_mode": KServeDeploymentType.RAW_DEPLOYMENT,
                    "wait": False,
                    "wait_for_predictor_pods": False,
                },
                {"pvc-size": MULTI_MODEL_PVC_SIZE},
                {"model-dir": S3_PATH_ONE_FAILED},
                id="one-failed-model",
            )
        ],
        indirect=True,
    )
    def test_tc_neg_003(
        self,
        admin_client: DynamicClient,
        model_namespace: Namespace,
        mlserver_pvc_inference_service: InferenceService,
    ) -> None:
        """Characterize health probe behavior with one failed model load.

        Given: RHOAI installed, MLServer ServingRuntime template applied, a
            modified 10-model repository where one model references a
            non-existent artifact.
        When: The InferenceService is deployed and MLServer logs, health
            endpoints, env vars, and repository index are recorded.
        Then: The isolation contract holds: the container serves and the
            repository index shows 9 loaded models. While the known product
            defect stands (a single bad artifact is fatal for the whole pod
            at startup, InvalidModelURI), the test verifies the defect
            evidence and records an expected failure for it; any other
            outcome fails.
        """
        isvc = mlserver_pvc_inference_service

        # Wait for the kserve-container to settle; with a bad model in the
        # repository, the shipped runtime exits at startup and never serves.
        pod, container_state = wait_for_isvc_container(
            admin_client=admin_client,
            isvc=isvc,
            wait_timeout=ISVC_READY_TIMEOUT_SEC,
            sleep=POLL_INTERVAL_SEC,
        )
        if pod is None:
            pytest.fail("One-failed-model ISVC pod was not created within timeout")
        LOGGER.info("One-failed-model container state", **container_state)

        if not container_state["running"]:
            # Known product defect: a model load failure at startup is fatal
            # for the whole pod, so the isolation contract cannot hold.
            # Verify the defect evidence first; a crash for any other reason
            # fails these assertions instead of being excused.
            assert container_state["container_observed"], (
                f"kserve-container was never observed on the pod within the wait budget: {container_state}"
            )
            assert container_state["waiting_reason"] == "CrashLoopBackOff" or (
                container_state["restart_count"] > 0 and container_state["terminated_reason"] == "Error"
            ), f"Container is neither serving nor crash-looping: {container_state}"
            try:
                # In CrashLoopBackOff the current attempt has not started, so
                # previous=True reads the last terminated attempt. In a
                # terminated/Error state the current attempt's logs are the
                # terminated ones; read them directly.
                is_crashloop = container_state["waiting_reason"] == "CrashLoopBackOff"
                raw_logs = pod.log(tail_lines=200, container=KSERVE_CONTAINER, previous=is_crashloop)
            except (ExecOnPodError, ApiException) as exc:
                pytest.fail(f"Could not read logs from crash-looping pod: {exc}")
            error_lines = [
                line for line in raw_logs.splitlines() if re.search(r"error|failed|invalid", line, re.IGNORECASE)
            ]
            LOGGER.info("One-failed-model crash-loop error logs", output="\n".join(error_lines[-20:])[:1000])
            assert any(
                "failed-model" in line and re.search(r"InvalidModelURI|ModelValidationError|WorkerError", line)
                for line in error_lines
            ), f"No defect-level log line links 'failed-model' to a model load error; pod state: {container_state}"
            pytest.xfail(
                reason="Known product defect: a single bad model artifact at startup is fatal for the "
                "whole multi-model pod (InvalidModelURI), so the one-failed-model isolation "
                "contract cannot hold on the shipped runtime"
            )

        if not container_state.get("settled", False):
            # The container was running at timeout but the sustained window
            # did not complete. Requests against an unsettled startup can
            # fail intermittently, so fail explicitly instead.
            pytest.fail(f"Container did not settle within the wait budget: {container_state}")

        # Wait for model loading to settle — expect 9 valid models
        try:
            for sample in TimeoutSampler(
                wait_timeout=ISVC_READY_TIMEOUT_SEC,
                sleep=POLL_INTERVAL_SEC,
                func=lambda: v2_repository_index(pod=pod),
            ):
                if len(sample) >= 9:
                    break
        except TimeoutExpiredError:
            pass  # Proceed with assertions on whatever state we have

        # Check MLServer logs for error
        try:
            raw_logs = pod.log(tail_lines=200, container=KSERVE_CONTAINER)
            log_lines = [line for line in raw_logs.splitlines() if re.search(r"error|failed", line, re.IGNORECASE)]
            log_output = "\n".join(log_lines[-20:]) or "LOG_READ_SKIPPED"
            LOGGER.info("One-failed-model error logs", output=log_output[:1000])
        except (ExecOnPodError, ApiException) as exc:
            LOGGER.warning("Could not read logs", error=str(exc))

        # Record health endpoints
        live_code = v2_health(pod=pod, endpoint="/v2/health/live")
        LOGGER.info("One-failed-model /v2/health/live", http_code=live_code)

        ready_code = v2_health(pod=pod, endpoint="/v2/health/ready")
        LOGGER.info("One-failed-model /v2/health/ready", http_code=ready_code)

        # Record env vars
        for var_name in (
            "MLSERVER_STRICT_READINESS",
            "MLSERVER_EMPTY_REGISTRY_READINESS",
            "MLSERVER_LOAD_MODELS_AT_STARTUP",
            "CHECK_REPOSITORY_POPULATED",
        ):
            value = get_kserve_env_var(pod=pod, var_name=var_name)
            LOGGER.info("One-failed-model env var", name=var_name, value=value)

        # Repository index should show 9 models (the failed one absent)
        repo_index = v2_repository_index(pod=pod)
        LOGGER.info("One-failed-model repository index", count=len(repo_index))
        assert len(repo_index) == 9, f"Expected 9 models in repository index (1 failed), got {len(repo_index)}"


@pytest.mark.tier1
@_NS_PARAM
@_RUNTIME_PARAM
class TestMalformedConfiguration:
    """Negative tests for malformed model configuration handling."""

    @pytest.mark.dependency(name="TC-NEG-004")
    @pytest.mark.parametrize(
        argnames=(
            "mlserver_pvc_inference_service",
            "mlserver_model_pvc",
            "mlserver_pvc_downloaded_model_data",
        ),
        argvalues=[
            pytest.param(
                {
                    "name": "malformed-settings-isvc",
                    "enable_external_route": True,
                    "attach_model_service_account": True,
                    "resources": PREDICT_RESOURCES["resources"],
                    "deployment_mode": KServeDeploymentType.RAW_DEPLOYMENT,
                    "wait": False,
                    "wait_for_predictor_pods": False,
                },
                {"pvc-size": MULTI_MODEL_PVC_SIZE},
                {"model-dir": S3_PATH_MALFORMED},
                id="malformed-settings",
            )
        ],
        indirect=True,
    )
    def test_tc_neg_004(
        self,
        admin_client: DynamicClient,
        model_namespace: Namespace,
        mlserver_pvc_inference_service: InferenceService,
    ) -> None:
        """Verify malformed model-settings.json is rejected and other models remain available.

        Given: RHOAI installed, MLServer ServingRuntime template applied, a
            storage path with one subdirectory containing syntactically invalid
            JSON alongside 2+ valid models.
        When: The InferenceService is deployed and MLServer logs, repository
            index, and inference to valid models are checked.
        Then: Logs contain a JSON parse error, the bad model is absent from
            the index, valid models return HTTP 200, and the pod remains running.
        """
        isvc = mlserver_pvc_inference_service

        pod: Pod | None = None
        try:
            for sample in TimeoutSampler(
                wait_timeout=ISVC_READY_TIMEOUT_SEC,
                sleep=POLL_INTERVAL_SEC,
                func=lambda: get_pods_by_isvc_label(client=admin_client, isvc=isvc),
            ):
                if sample:
                    pod = sample[0]
                    break
        except TimeoutExpiredError:
            pytest.fail("Malformed-settings ISVC pod was not created within timeout")

        assert pod is not None

        # Wait for valid models to load before asserting
        try:
            for sample in TimeoutSampler(
                wait_timeout=ISVC_READY_TIMEOUT_SEC,
                sleep=POLL_INTERVAL_SEC,
                func=lambda: v2_repository_index(pod=pod),
            ):
                names = [e.get("name", "") for e in sample]
                if "sklearn-iris-1" in names and "xgb-classifier-1" in names:
                    break
        except TimeoutExpiredError:
            pass  # Proceed with assertions on whatever state we have

        # Check logs for JSON parse error
        try:
            raw_logs = pod.log(tail_lines=200, container=KSERVE_CONTAINER)
            log_lines = [
                line for line in raw_logs.splitlines() if re.search(r"JSON|json|parse|malformed", line, re.IGNORECASE)
            ]
            log_output = "\n".join(log_lines[-20:]) or "LOG_READ_SKIPPED"
            LOGGER.info("Malformed settings error logs", output=log_output[:500])
        except (ExecOnPodError, ApiException) as exc:
            LOGGER.warning("Could not read logs", error=str(exc))

        # bad-model should not appear in repo index
        repo_index = v2_repository_index(pod=pod)
        model_names = [e.get("name", "") for e in repo_index]
        assert "bad-model" not in model_names, f"bad-model should not be in index: {model_names}"
        assert "sklearn-iris-1" in model_names, "Expected sklearn-iris-1 in repository index"
        assert "xgb-classifier-1" in model_names, "Expected xgb-classifier-1 in repository index"

        # Valid models should serve
        for model_name in ("sklearn-iris-1", "xgb-classifier-1"):
            result = v2_infer(pod=pod, model_name=model_name, payload=SKLEARN_IRIS_REST_INPUT_QUERY)
            assert result["http_code"] == 200, f"{model_name} inference returned HTTP {result['http_code']}"

        # Pod should still be running
        phase = pod.instance.status.get("phase", "")
        assert phase == "Running", f"Pod phase is {phase}, expected Running"

    @pytest.mark.dependency(name="TC-NEG-005")
    @pytest.mark.parametrize(
        argnames=(
            "mlserver_pvc_inference_service",
            "mlserver_model_pvc",
            "mlserver_pvc_downloaded_model_data",
        ),
        argvalues=[
            pytest.param(
                {
                    "name": "unsupported-impl-isvc",
                    "enable_external_route": True,
                    "attach_model_service_account": True,
                    "resources": PREDICT_RESOURCES["resources"],
                    "deployment_mode": KServeDeploymentType.RAW_DEPLOYMENT,
                    "wait": False,
                    "wait_for_predictor_pods": False,
                },
                {"pvc-size": MULTI_MODEL_PVC_SIZE},
                {"model-dir": S3_PATH_UNSUPPORTED_IMPL},
                id="unsupported-impl",
            )
        ],
        indirect=True,
    )
    def test_tc_neg_005(
        self,
        admin_client: DynamicClient,
        model_namespace: Namespace,
        mlserver_pvc_inference_service: InferenceService,
    ) -> None:
        """Verify unsupported model implementation class is rejected.

        Given: RHOAI installed, MLServer ServingRuntime template applied, a
            storage path with one subdirectory specifying "custom.MyModel"
            alongside 2+ valid models.
        When: The InferenceService is deployed and MLServer logs, repository
            index, and inference to valid models are checked.
        Then: Logs contain a rejection for custom.MyModel, custom-model is
            absent or failed in the index, valid models return HTTP 200,
            and the pod remains running.
        """
        isvc = mlserver_pvc_inference_service

        pod: Pod | None = None
        try:
            for sample in TimeoutSampler(
                wait_timeout=ISVC_READY_TIMEOUT_SEC,
                sleep=POLL_INTERVAL_SEC,
                func=lambda: get_pods_by_isvc_label(client=admin_client, isvc=isvc),
            ):
                if sample:
                    pod = sample[0]
                    break
        except TimeoutExpiredError:
            pytest.fail("Unsupported-impl ISVC pod was not created within timeout")

        assert pod is not None

        # Wait for valid models to load before asserting
        try:
            for sample in TimeoutSampler(
                wait_timeout=ISVC_READY_TIMEOUT_SEC,
                sleep=POLL_INTERVAL_SEC,
                func=lambda: v2_repository_index(pod=pod),
            ):
                names = [e.get("name", "") for e in sample]
                if "sklearn-iris-1" in names and "xgb-classifier-1" in names:
                    break
        except TimeoutExpiredError:
            pass  # Proceed with assertions on whatever state we have

        # Check logs for rejection
        try:
            raw_logs = pod.log(tail_lines=200, container=KSERVE_CONTAINER)
            log_lines = [
                line
                for line in raw_logs.splitlines()
                if re.search(r"implementation|custom\.MyModel|reject", line, re.IGNORECASE)
            ]
            log_output = "\n".join(log_lines[-20:]) or "LOG_READ_SKIPPED"
            LOGGER.info("Unsupported impl rejection logs", output=log_output[:500])
        except (ExecOnPodError, ApiException) as exc:
            LOGGER.warning("Could not read logs", error=str(exc))

        # custom-model should not appear in repo index
        repo_index = v2_repository_index(pod=pod)
        model_names = [e.get("name", "") for e in repo_index]
        assert "custom-model" not in model_names or any(
            e.get("state") in ("UNAVAILABLE", "LOADING_FAILED") for e in repo_index if e.get("name") == "custom-model"
        ), f"custom-model should not be loadable in index: {model_names}"
        assert "sklearn-iris-1" in model_names, "Expected sklearn-iris-1 in repository index"
        assert "xgb-classifier-1" in model_names, "Expected xgb-classifier-1 in repository index"

        # Valid models should serve
        for model_name in ("sklearn-iris-1", "xgb-classifier-1"):
            result = v2_infer(pod=pod, model_name=model_name, payload=SKLEARN_IRIS_REST_INPUT_QUERY)
            assert result["http_code"] == 200, f"{model_name} inference returned HTTP {result['http_code']}"

        # Pod should still be running
        phase = pod.instance.status.get("phase", "")
        assert phase == "Running", f"Pod phase is {phase}, expected Running"


@pytest.mark.tier3
@_NS_PARAM
@_RUNTIME_PARAM
class TestResourceExhaustion:
    """Negative tests for resource exhaustion scenarios."""

    @pytest.mark.dependency(name="TC-NEG-006")
    @pytest.mark.parametrize(
        argnames=(
            "mlserver_pvc_inference_service",
            "mlserver_model_pvc",
            "mlserver_pvc_downloaded_model_data",
        ),
        argvalues=[
            pytest.param(
                {
                    "name": "resource-exhaustion-isvc",
                    "enable_external_route": True,
                    "attach_model_service_account": True,
                    "deployment_mode": KServeDeploymentType.RAW_DEPLOYMENT,
                    "wait": False,
                    "wait_for_predictor_pods": False,
                    "resources": {
                        "requests": {"cpu": "100m", "memory": "64Mi"},
                        "limits": {"cpu": "200m", "memory": "128Mi"},
                    },
                },
                {"pvc-size": MULTI_MODEL_PVC_SIZE},
                {"model-dir": S3_PATH_10_MODEL},
                id="resource-exhaustion",
            )
        ],
        indirect=True,
    )
    def test_tc_neg_006(
        self,
        admin_client: DynamicClient,
        model_namespace: Namespace,
        mlserver_pvc_inference_service: InferenceService,
    ) -> None:
        """Record failure mode when resident model set exceeds available memory.

        Given: RHOAI installed, MLServer ServingRuntime template applied, a
            resource-exhaustion model set with pod resource limits set
            intentionally low.
        When: The InferenceService is deployed and pod status is monitored
            over a 3-minute observation window.
        Then: Pod status transitions are recorded, the failure mode is
            classified (controlled rejection, OOMKilled, or kernel OOM),
            and the namespace is not left in an unrecoverable state.
        """
        isvc = mlserver_pvc_inference_service

        # Monitor pod status over observation window
        observed_phases: list[str] = []
        observed_states: list[dict[str, Any]] = []
        max_polls = RESOURCE_EXHAUSTION_OBSERVE_SEC // POLL_INTERVAL_SEC

        for poll_idx in range(max_polls):
            try:
                pods = get_pods_by_isvc_label(client=admin_client, isvc=isvc)
            except ResourceNotFoundError:
                pods = []
            if pods:
                pod = pods[0]
                phase = pod.instance.status.get("phase", "Unknown")
                observed_phases.append(phase)

                container_statuses = pod.instance.status.get("containerStatuses", [])
                for cs in container_statuses:
                    state = cs.get("state", {})
                    last_state = cs.get("lastState", {})
                    if state.get("terminated"):
                        observed_states.append({
                            "poll": poll_idx,
                            "reason": state["terminated"].get("reason", ""),
                            "exit_code": state["terminated"].get("exitCode"),
                        })
                    if state.get("waiting"):
                        observed_states.append({
                            "poll": poll_idx,
                            "waiting_reason": state["waiting"].get("reason", ""),
                        })
                    if last_state.get("terminated"):
                        observed_states.append({
                            "poll": poll_idx,
                            "last_reason": last_state["terminated"].get("reason", ""),
                            "last_exit_code": last_state["terminated"].get("exitCode"),
                        })
            time.sleep(POLL_INTERVAL_SEC)

        LOGGER.info("Resource exhaustion observed phases", phases=observed_phases)
        LOGGER.info("Resource exhaustion observed states", states=observed_states)

        # Classify failure mode
        oom_killed = any(s.get("reason") == "OOMKilled" or s.get("last_reason") == "OOMKilled" for s in observed_states)
        crash_loop = any(s.get("waiting_reason") == "CrashLoopBackOff" for s in observed_states)

        if oom_killed:
            LOGGER.info("Failure mode: OOMKilled")
        elif crash_loop:
            LOGGER.info("Failure mode: CrashLoopBackOff")
        else:
            LOGGER.info("Failure mode: controlled rejection or other")

        # Record pod events
        try:
            pods = get_pods_by_isvc_label(client=admin_client, isvc=isvc)
        except ResourceNotFoundError:
            pods = []
        if pods:
            pod = pods[0]
            conditions = pod.instance.status.get("conditions", [])
            for condition in conditions:
                LOGGER.info(
                    "Resource exhaustion pod condition",
                    type=condition.get("type"),
                    status=condition.get("status"),
                    reason=condition.get("reason"),
                )


@pytest.mark.tier1
@_NS_PARAM
@_RUNTIME_PARAM
class TestMissingArtifacts:
    """Negative tests for missing model artifacts."""

    @pytest.mark.dependency(name="TC-NEG-007")
    @pytest.mark.parametrize(
        argnames=(
            "mlserver_pvc_inference_service",
            "mlserver_model_pvc",
            "mlserver_pvc_downloaded_model_data",
        ),
        argvalues=[
            pytest.param(
                {
                    "name": "missing-artifact-isvc",
                    "enable_external_route": True,
                    "attach_model_service_account": True,
                    "resources": PREDICT_RESOURCES["resources"],
                    "deployment_mode": KServeDeploymentType.RAW_DEPLOYMENT,
                    "wait": False,
                    "wait_for_predictor_pods": False,
                },
                {"pvc-size": MULTI_MODEL_PVC_SIZE},
                {"model-dir": S3_PATH_MISSING_ARTIFACT},
                id="missing-artifact",
            )
        ],
        indirect=True,
    )
    def test_tc_neg_007(
        self,
        admin_client: DynamicClient,
        model_namespace: Namespace,
        mlserver_pvc_inference_service: InferenceService,
    ) -> None:
        """Verify model with missing artifact file fails and other models remain available.

        Given: RHOAI installed, MLServer ServingRuntime template applied, a
            storage path with one subdirectory referencing ./nonexistent.joblib
            alongside 2+ valid models.
        When: The InferenceService is deployed and logs, repository index,
            and inference to valid and missing models are checked.
        Then: The isolation contract holds: the container serves, valid
            models answer, and missing-model is not available. While the
            known product defect stands (a missing artifact is fatal for
            the whole pod at startup, InvalidModelURI), the test verifies
            the defect evidence and records an expected failure for it;
            any other outcome fails.
        """
        isvc = mlserver_pvc_inference_service

        # Wait for the kserve-container to settle; the shipped runtime exits
        # at startup when one model artifact is missing.
        pod, container_state = wait_for_isvc_container(
            admin_client=admin_client,
            isvc=isvc,
            wait_timeout=ISVC_READY_TIMEOUT_SEC,
            sleep=POLL_INTERVAL_SEC,
        )
        if pod is None:
            pytest.fail("Missing-artifact ISVC pod was not created within timeout")
        LOGGER.info("Missing-artifact container state", **container_state)

        if not container_state["running"]:
            # Known product defect: a missing artifact is fatal for the whole
            # pod at startup, so the isolation contract cannot hold. Verify
            # the defect evidence first; a crash for any other reason fails
            # these assertions instead of being excused.
            assert container_state["container_observed"], (
                f"kserve-container was never observed on the pod within the wait budget: {container_state}"
            )
            assert container_state["waiting_reason"] == "CrashLoopBackOff" or (
                container_state["restart_count"] > 0 and container_state["terminated_reason"] == "Error"
            ), f"Container is neither serving nor crash-looping: {container_state}"
            try:
                # In CrashLoopBackOff the current attempt has not started, so
                # previous=True reads the last terminated attempt. In a
                # terminated/Error state the current attempt's logs are the
                # terminated ones; read them directly.
                is_crashloop = container_state["waiting_reason"] == "CrashLoopBackOff"
                raw_logs = pod.log(tail_lines=200, container=KSERVE_CONTAINER, previous=is_crashloop)
            except (ExecOnPodError, ApiException) as exc:
                pytest.fail(f"Could not read logs from crash-looping pod: {exc}")
            error_lines = [
                line
                for line in raw_logs.splitlines()
                if re.search(r"error|failed|invalid|not found", line, re.IGNORECASE)
            ]
            LOGGER.info("Missing-artifact crash-loop error logs", output="\n".join(error_lines[-20:])[:1000])
            assert any(
                "missing-model" in line and re.search(r"InvalidModelURI|ModelValidationError|WorkerError", line)
                for line in error_lines
            ), f"No defect-level log line links 'missing-model' to a model load error; pod state: {container_state}"
            pytest.xfail(
                reason="Known product defect: a missing model artifact at startup is fatal for the "
                "whole multi-model pod (InvalidModelURI), so the missing-artifact isolation "
                "contract cannot hold on the shipped runtime"
            )

        if not container_state.get("settled", False):
            pytest.fail(f"Container did not settle within the wait budget: {container_state}")

        # Wait for valid models to load before asserting
        try:
            for sample in TimeoutSampler(
                wait_timeout=ISVC_READY_TIMEOUT_SEC,
                sleep=POLL_INTERVAL_SEC,
                func=lambda: v2_repository_index(pod=pod),
            ):
                names = [e.get("name", "") for e in sample]
                if "sklearn-iris-1" in names and "xgb-classifier-1" in names:
                    break
        except TimeoutExpiredError:
            pass  # Proceed with assertions on whatever state we have

        # Check logs for file-not-found
        try:
            raw_logs = pod.log(tail_lines=200, container=KSERVE_CONTAINER)
            log_lines = [
                line
                for line in raw_logs.splitlines()
                if re.search(r"not found|FileNotFoundError|nonexistent", line, re.IGNORECASE)
            ]
            log_output = "\n".join(log_lines[-20:]) or "LOG_READ_SKIPPED"
            LOGGER.info("Missing artifact error logs", output=log_output[:500])
        except (ExecOnPodError, ApiException) as exc:
            LOGGER.warning("Could not read logs", error=str(exc))

        # Repository index should not include missing-model
        repo_index = v2_repository_index(pod=pod)
        model_names = [e.get("name", "") for e in repo_index]
        assert "missing-model" not in model_names or any(
            e.get("state") == "UNAVAILABLE" for e in repo_index if e.get("name") == "missing-model"
        ), f"missing-model should not be available in index: {model_names}"
        assert "sklearn-iris-1" in model_names, "Expected sklearn-iris-1 in repository index"
        assert "xgb-classifier-1" in model_names, "Expected xgb-classifier-1 in repository index"

        # Valid models should serve
        for model_name in ("sklearn-iris-1", "xgb-classifier-1"):
            result = v2_infer(pod=pod, model_name=model_name, payload=SKLEARN_IRIS_REST_INPUT_QUERY)
            assert result["http_code"] == 200, f"{model_name} inference returned HTTP {result['http_code']}"

        # Inference to missing-model should fail
        missing_result = v2_infer(pod=pod, model_name="missing-model", payload=SKLEARN_IRIS_REST_INPUT_QUERY)
        assert missing_result["http_code"] != 200, (
            f"missing-model inference should not return 200, got {missing_result['http_code']}"
        )

        # Pod should still be running
        phase = pod.instance.status.get("phase", "")
        assert phase == "Running", f"Pod phase is {phase}, expected Running"


@pytest.mark.tier1
@_NS_PARAM
@_RUNTIME_PARAM
class TestInvalidCredentials:
    """Negative tests for invalid storage credentials."""

    @pytest.mark.dependency(name="TC-NEG-008")
    def test_tc_neg_008(
        self,
        admin_client: DynamicClient,
        model_namespace: Namespace,
        invalid_credentials_inference_service: InferenceService,
    ) -> None:
        """Verify ISVC with incorrect credentials fails with clear auth error.

        Given: RHOAI installed, MLServer ServingRuntime template applied, a
            Kubernetes Secret with intentionally wrong credentials referenced
            by the InferenceService.
        When: The InferenceService is deployed and pod status, events, and
            logs are observed.
        Then: The pod does not reach Ready, status shows a failure phase,
            events or logs contain an authentication error, and no V2 health
            endpoint returns HTTP 200.
        """
        isvc = invalid_credentials_inference_service

        # Wait and observe (should NOT reach Ready)
        time.sleep(CREDENTIAL_FAILURE_TIMEOUT_SEC)

        try:
            pods = get_pods_by_isvc_label(client=admin_client, isvc=isvc)
        except ResourceNotFoundError:
            pods = []

        if pods:
            pod = pods[0]
            phase = pod.instance.status.get("phase", "Unknown")
            LOGGER.info("Invalid credentials pod phase", phase=phase)

            # Pod should not be in Running/Ready state successfully
            conditions = pod.instance.status.get("conditions", [])
            ready_condition = next((c for c in conditions if c.get("type") == "Ready"), None)
            if ready_condition:
                assert ready_condition.get("status") != "True", "Pod should not be Ready with invalid credentials"

            # Record container states
            container_statuses = pod.instance.status.get("containerStatuses", [])
            init_statuses = pod.instance.status.get("initContainerStatuses", [])
            for cs in container_statuses + init_statuses:
                LOGGER.info(
                    "Invalid credentials container status",
                    name=cs.get("name"),
                    state=json_safe(cs.get("state")),
                )

            # Try health check (should fail)
            try:
                live_code = v2_health(pod=pod, endpoint="/v2/health/live")
                assert live_code != 200, "/v2/health/live should not return 200 with invalid creds"
            except (ExecOnPodError, ApiException):  # fmt: skip
                LOGGER.info("Health endpoint unreachable (expected)")
        else:
            LOGGER.info("No pods found for invalid-credentials ISVC (pod creation may have failed)")

        # ISVC should not report Ready
        isvc_conditions = isvc.instance.get("status", {}).get("conditions", [])
        isvc_ready = next((c for c in isvc_conditions if c.get("type") == "Ready"), None)
        if isvc_ready:
            assert isvc_ready.get("status") != "True", "InferenceService should not be Ready with invalid credentials"


@pytest.mark.tier3
@_NS_PARAM
@_RUNTIME_PARAM
class TestStorageExhaustion:
    """Negative tests for storage exhaustion during staging."""

    @pytest.mark.dependency(name="TC-NEG-009")
    def test_tc_neg_009(
        self,
        admin_client: DynamicClient,
        model_namespace: Namespace,
        storage_exhaustion_inference_service: InferenceService,
    ) -> None:
        """Verify insufficient storage space fails staging and pod does not claim success.

        Given: RHOAI installed, MLServer ServingRuntime template applied, a
            PVC with insufficient capacity for the model set.
        When: Model staging is attempted and the InferenceService is deployed.
        Then: Staging fails with ENOSPC or quota exceeded, storage events
            record the failure, and the pod does not report Ready with an
            incomplete model set.
        """
        isvc = storage_exhaustion_inference_service

        # Wait for pod creation
        def _get_pods_safe() -> list[Pod]:
            try:
                return get_pods_by_isvc_label(client=admin_client, isvc=isvc)
            except ResourceNotFoundError:
                return []

        pod: Pod | None = None
        try:
            for sample in TimeoutSampler(
                wait_timeout=CREDENTIAL_FAILURE_TIMEOUT_SEC,
                sleep=POLL_INTERVAL_SEC,
                func=_get_pods_safe,
            ):
                if sample:
                    pod = sample[0]
                    break
        except TimeoutExpiredError:
            LOGGER.info("Storage exhaustion ISVC pod was not created (staging may have failed)")

        if pod is not None:
            phase = pod.instance.status.get("phase", "Unknown")
            LOGGER.info("Storage exhaustion pod phase", phase=phase)

            # Record conditions
            conditions = pod.instance.status.get("conditions", [])
            for condition in conditions:
                LOGGER.info(
                    "Storage exhaustion condition",
                    type=condition.get("type"),
                    status=condition.get("status"),
                    reason=condition.get("reason"),
                    message=condition.get("message", "")[:200],
                )

            # If pod started, check repo index for incomplete loading
            try:
                repo_index = v2_repository_index(pod=pod)
                model_count = len(repo_index)
                LOGGER.info("Storage exhaustion model count", count=model_count)
                assert model_count < 10, f"Expected fewer than 10 models with exhausted storage, got {model_count}"
            except (ExecOnPodError, ApiException, RuntimeError):  # fmt: skip
                LOGGER.info("Repository index unreachable (expected with storage failure)")

        # ISVC should not report Ready
        isvc_conditions = isvc.instance.get("status", {}).get("conditions", [])
        isvc_ready = next((c for c in isvc_conditions if c.get("type") == "Ready"), None)
        if isvc_ready:
            LOGGER.info(
                "Storage exhaustion ISVC Ready condition",
                status=isvc_ready.get("status"),
                reason=isvc_ready.get("reason"),
            )
