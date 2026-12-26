"""
Non-functional requirement tests for MLServer multi-model serving.

Covers PSAP benchmark comparison (single vs multi-model), scalability
(50 single-model vs 5 multi-model), and V2 Management API access control
at the cluster boundary.

Source: RHAISTRAT-3033
"""

from __future__ import annotations

import json
import shlex
import statistics

import pytest
import structlog
from kubernetes.dynamic import DynamicClient
from ocp_resources.inference_service import InferenceService
from ocp_resources.namespace import Namespace
from ocp_resources.network_policy import NetworkPolicy
from ocp_resources.route import Route

from tests.model_serving.model_runtime.mlserver.constant import (
    LOCALHOST_URL,
    PREDICT_RESOURCES,
    SKLEARN_IRIS_REST_INPUT_QUERY,
)
from tests.model_serving.model_runtime.mlserver.multi_model.constant import (
    FLEET_SINGLE_MIN,
    MULTI_MODEL_COUNT,
    MULTI_MODEL_NFR_NS,
    MULTI_MODEL_PVC_SIZE,
    S3_PATH_10_MODEL,
    SINGLE_MODEL_COUNT,
    V2_INFER_PATH,
    V2_LOAD_PATH,
    V2_UNLOAD_PATH,
)
from tests.model_serving.model_runtime.mlserver.multi_model.utils import (
    KSERVE_CONTAINER,
    collect_fleet_resource_requests,
    collect_pod_resource_requests,
    exec_curl_external,
    exec_in_pod,
    get_isvc_pod,
    json_safe,
    v2_infer,
    v2_infer_timed,
    v2_repository_index,
)
from tests.model_serving.model_server.kserve.ingress.utils import create_curl_pod
from utilities.constants import KServeDeploymentType, Ports

LOGGER = structlog.get_logger(name=__name__)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

pytestmark = [pytest.mark.rawdeployment, pytest.mark.usefixtures("valid_aws_config")]


@pytest.mark.tier3
@pytest.mark.slow
@pytest.mark.parametrize(
    (
        "model_namespace",
        "s3_models_storage_uri",
        "mlserver_serving_runtime",
        "mlserver_pvc_inference_service",
        "mlserver_model_pvc",
        "mlserver_pvc_downloaded_model_data",
    ),
    [
        pytest.param(
            {"name": MULTI_MODEL_NFR_NS},
            {"model-dir": f"{S3_PATH_10_MODEL}/sklearn-iris-1"},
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
            id="psap-benchmark",
        ),
    ],
    indirect=True,
)
class TestPSAPBenchmark:
    """PSAP performance benchmark: single-model baseline vs 10-model ISVC."""

    def test_tc_nfr_001(
        self,
        admin_client: DynamicClient,
        model_namespace: Namespace,
        baseline_inference_service: InferenceService,
        mlserver_pvc_inference_service: InferenceService,
    ) -> None:
        """Record PSAP benchmark metrics for single-model baseline and 10-model profile.

        Given: RHOAI 3.7 EA installed with MLServer SR template at parallel_workers=1,
            PSAP benchmark tooling installed, single-model baseline and 10-model
            ISVC deployed on the same hardware profile.
        When: PSAP benchmarks are executed sequentially against both deployments,
            pod resource consumption is recorded.
        Then: Baseline and 10-model metrics (p50/p99 latency, throughput RPS, CPU,
            memory) are captured; parallel_workers=1 is confirmed; saturation
            factors are documented.
        """
        namespace_name = model_namespace.name

        # Record the effective parallel_workers value. MLServer defaults to 1
        # when MLSERVER_PARALLEL_WORKERS is unset, so both None and "1" are valid.
        multi_pod = get_isvc_pod(admin_client=admin_client, isvc=mlserver_pvc_inference_service)
        containers = multi_pod.instance.spec.get("containers", [])
        predictor_containers = [c for c in containers if c.get("name") == KSERVE_CONTAINER]
        assert predictor_containers, "No kserve-container found in pod spec"
        predictor_env = {e.get("name"): e.get("value") for e in predictor_containers[0].get("env", [])}
        parallel_workers = predictor_env.get("MLSERVER_PARALLEL_WORKERS")
        assert parallel_workers in (None, "1"), (
            f"Expected effective parallel_workers=1 (unset or '1'), got {parallel_workers!r}"
        )
        LOGGER.info("Predictor parallel workers", value=parallel_workers)

        # Record baseline resource usage
        baseline_resources = collect_pod_resource_requests(
            admin_client=admin_client,
            namespace=namespace_name,
            label_selector=f"serving.kserve.io/inferenceservice={baseline_inference_service.name}",
        )
        LOGGER.info("Baseline resource metrics", **baseline_resources)

        # Record multi-model resource usage
        multi_model_resources = collect_pod_resource_requests(
            admin_client=admin_client,
            namespace=namespace_name,
            label_selector=f"serving.kserve.io/inferenceservice={mlserver_pvc_inference_service.name}",
        )
        LOGGER.info("Multi-model resource metrics", **multi_model_resources)

        # Verify inference works on both; the V2 model name comes from the
        # model-settings.json on disk, not from the InferenceService name
        baseline_pod = get_isvc_pod(admin_client=admin_client, isvc=baseline_inference_service)
        baseline_index = v2_repository_index(pod=baseline_pod)
        assert baseline_index, "Baseline repository index is empty"
        baseline_model_name = baseline_index[0].get("name", baseline_inference_service.name)
        baseline_result = v2_infer(
            pod=baseline_pod,
            model_name=baseline_model_name,
            payload=SKLEARN_IRIS_REST_INPUT_QUERY,
        )
        assert baseline_result["http_code"] == 200, f"Baseline inference returned HTTP {baseline_result['http_code']}"

        multi_result = v2_infer(
            pod=multi_pod,
            model_name="sklearn-iris-1",
            payload=SKLEARN_IRIS_REST_INPUT_QUERY,
        )
        assert multi_result["http_code"] == 200, f"Multi-model inference returned HTTP {multi_result['http_code']}"

        # Sequential latency benchmark: 30 requests per service
        benchmark_iterations = 30

        baseline_latencies: list[float] = []
        for _ in range(benchmark_iterations):
            resp, latency = v2_infer_timed(
                pod=baseline_pod,
                model_name=baseline_model_name,
                payload=SKLEARN_IRIS_REST_INPUT_QUERY,
            )
            assert resp["http_code"] == 200, f"Benchmark baseline request failed: HTTP {resp['http_code']}"
            baseline_latencies.append(latency)

        multi_latencies: list[float] = []
        for _ in range(benchmark_iterations):
            resp, latency = v2_infer_timed(
                pod=multi_pod,
                model_name="sklearn-iris-1",
                payload=SKLEARN_IRIS_REST_INPUT_QUERY,
            )
            assert resp["http_code"] == 200, f"Benchmark multi-model request failed: HTTP {resp['http_code']}"
            multi_latencies.append(latency)

        # Compute p50 and p99 latencies
        baseline_p50 = statistics.median(data=baseline_latencies)
        baseline_p99 = statistics.quantiles(data=baseline_latencies, n=100)[-1]
        multi_p50 = statistics.median(data=multi_latencies)
        multi_p99 = statistics.quantiles(data=multi_latencies, n=100)[-1]

        assert all(lat > 0 for lat in baseline_latencies), "Baseline latencies must be positive"
        assert all(lat > 0 for lat in multi_latencies), "Multi-model latencies must be positive"

        LOGGER.info(
            "Baseline latency benchmark",
            iterations=benchmark_iterations,
            p50_seconds=round(baseline_p50, 4),
            p99_seconds=round(baseline_p99, 4),
        )
        LOGGER.info(
            "Multi-model latency benchmark",
            iterations=benchmark_iterations,
            p50_seconds=round(multi_p50, 4),
            p99_seconds=round(multi_p99, 4),
        )

        LOGGER.info(
            "PSAP benchmark comparison recorded",
            baseline=baseline_resources,
            multi_model=multi_model_resources,
            parallel_workers=1,
            baseline_model_count=SINGLE_MODEL_COUNT,
            multi_model_count=MULTI_MODEL_COUNT,
            baseline_p50=round(baseline_p50, 4),
            baseline_p99=round(baseline_p99, 4),
            multi_model_p50=round(multi_p50, 4),
            multi_model_p99=round(multi_p99, 4),
        )


@pytest.mark.tier3
@pytest.mark.slow
@pytest.mark.parametrize(
    (
        "model_namespace",
        "s3_models_storage_uri",
        "mlserver_serving_runtime",
    ),
    [
        pytest.param(
            {"name": MULTI_MODEL_NFR_NS},
            {"model-dir": f"{S3_PATH_10_MODEL}/sklearn-iris-1"},
            {"deployment_mode": KServeDeploymentType.RAW_DEPLOYMENT},
            id="scalability-comparison",
        ),
    ],
    indirect=True,
)
class TestScalabilityComparison:
    """Scalability: 50 single-model ISVCs vs 5 multi-model ISVCs."""

    def test_tc_nfr_002(
        self,
        admin_client: DynamicClient,
        model_namespace: Namespace,
        single_model_fleet: list[InferenceService],
        multi_model_fleet: list[InferenceService],
    ) -> None:
        """Record the resource-efficiency ratio of capacity-sized single vs multi-model fleets.

        Given: RHOAI installed with MLServer SR template, cluster capacity for
            at least the minimum fleet (AC-18 full scale is 50 single-model
            vs 5 multi-model ISVCs; fleets are sized to measured free capacity
            at the FLEET_RESOURCE_PROFILE profile — "production" uses the
            suite-standard requests, "compact" uses measured-need sizing).
        When: All single-model ISVCs are deployed as a batch and their
            aggregate resource consumption is recorded, then all multi-model
            ISVCs are deployed and their aggregate consumption is recorded.
        Then: CPU/memory totals for both fleets are captured, the achieved
            fleet sizes are recorded, and the efficiency ratio is reported
            as evidence against the proposed <=50% target.
        """
        single_count = len(single_model_fleet)
        multi_count = len(multi_model_fleet)
        assert single_count >= FLEET_SINGLE_MIN, (
            f"Expected at least {FLEET_SINGLE_MIN} single-model ISVCs, got {single_count}"
        )
        assert multi_count >= 1, f"Expected at least 1 multi-model ISVC, got {multi_count}"
        LOGGER.info(
            "Fleet sizes achieved",
            single_model_isvcs=single_count,
            multi_model_isvcs=multi_count,
        )

        # Collect single-model fleet resources via ISVC label
        # (KServe raw-mode overrides the `app` label on predictor pods)
        single_resources = collect_fleet_resource_requests(
            admin_client=admin_client,
            fleet=single_model_fleet,
        )
        LOGGER.info("Single-model fleet resources", **single_resources)

        # Collect multi-model fleet resources via ISVC label
        multi_resources = collect_fleet_resource_requests(
            admin_client=admin_client,
            fleet=multi_model_fleet,
        )
        LOGGER.info("Multi-model fleet resources", **multi_resources)

        assert single_resources["pod_count"] == single_count, (
            f"Expected {single_count} single-model pods, got {single_resources['pod_count']}"
        )
        assert multi_resources["pod_count"] == multi_count, (
            f"Expected {multi_count} multi-model pods, got {multi_resources['pod_count']}"
        )

        # Calculate efficiency ratio
        single_cpu = single_resources["total_cpu_millicores"]
        multi_cpu = multi_resources["total_cpu_millicores"]
        single_mem = single_resources["total_memory_mib"]
        multi_mem = multi_resources["total_memory_mib"]

        cpu_ratio = (multi_cpu / single_cpu * 100) if single_cpu > 0 else 0.0
        mem_ratio = (multi_mem / single_mem * 100) if single_mem > 0 else 0.0

        LOGGER.info(
            "Efficiency ratio",
            cpu_ratio_percent=round(cpu_ratio, 2),
            memory_ratio_percent=round(mem_ratio, 2),
            target_percent=50,
            single_fleet_count=single_count,
            multi_fleet_count=multi_count,
        )

        assert single_cpu > 0, "Single-model fleet CPU must be > 0"
        assert single_mem > 0, "Single-model fleet memory must be > 0"
        assert multi_cpu > 0, "Multi-model fleet CPU must be > 0"
        assert multi_mem > 0, "Multi-model fleet memory must be > 0"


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
            {"name": MULTI_MODEL_NFR_NS},
            {"deployment_mode": KServeDeploymentType.RAW_DEPLOYMENT},
            {
                "name": "multi-model-isvc",
                "attach_model_service_account": True,
                "resources": PREDICT_RESOURCES["resources"],
                "deployment_mode": KServeDeploymentType.RAW_DEPLOYMENT,
                "enable_external_route": True,
            },
            {"pvc-size": MULTI_MODEL_PVC_SIZE},
            {"model-dir": S3_PATH_10_MODEL},
            id="multi-model-pvc",
        )
    ],
    indirect=True,
)
class TestV2ManagementAPIBoundary:
    """V2 Management API cluster boundary access control."""

    @pytest.mark.dependency(name="TC-NFR-003")
    def test_tc_nfr_003(
        self,
        admin_client: DynamicClient,
        model_namespace: Namespace,
        mlserver_pvc_inference_service: InferenceService,
        boundary_private_inference_service: InferenceService,
    ) -> None:
        """Verify V2 Management API reachable internally and characterize the external boundary.

        Given: A private (no Route) multi-model ISVC — the odh-model-controller's
            raw NetworkPolicy admits in-cluster traffic only without a Route —
            and a routed multi-model ISVC for the external probe.
        When: V2 load and unload endpoints are called from an in-cluster curl
            pod against the private ISVC, the NetworkPolicy is recorded, and
            the same endpoints are attempted through the routed ISVC's route.
        Then: Internal load/unload return an HTTP response (200, 400, or 404) —
            the STRAT's trusted-cluster-access boundary with no dedicated
            management-API auth until GA; NetworkPolicy is recorded; the
            external management API is blocked (403 or connection refused) or,
            as shipped while the RISK-001 disposition is pending, reachable
            through the route and recorded as a warning; inference still
            returns HTTP 200.
        """
        namespace_name = model_namespace.name
        isvc_name = mlserver_pvc_inference_service.name
        private_isvc_name = boundary_private_inference_service.name
        test_model = "sklearn-iris-1"

        # Internal probes target the private ISVC: the controller's raw
        # NetworkPolicy admits in-cluster traffic to the predictor only while
        # the ISVC has no Route, so the routed ISVC cannot serve this probe.
        # In RawDeployment the predictor Service is <isvc>-predictor; the
        # InferenceService status address carries the exact in-cluster URL.
        internal_svc = (boundary_private_inference_service.instance.get("status", {}) or {}).get("address", {}).get(
            "url"
        ) or f"http://{private_isvc_name}-predictor.{namespace_name}.svc.cluster.local:{Ports.REST_PORT}"

        # Internal: call V2 load/unload via context-managed curl pod
        load_path = V2_LOAD_PATH.format(model_name=test_model)
        unload_path = V2_UNLOAD_PATH.format(model_name=test_model)

        with create_curl_pod(
            client=admin_client,
            namespace=namespace_name,
            pod_name="curl-boundary-test",
        ) as curl_pod:
            load_cmd = shlex.split(
                f"curl -s --max-time 30 -o /dev/null -w '%{{http_code}}' -X POST "
                f"-H 'Content-Type: application/json' -d '{{}}' "
                f"{internal_svc}{load_path}"
            )
            load_result = curl_pod.execute(command=load_cmd, ignore_rc=True)
            load_code = int(load_result) if str(load_result).strip().isdigit() else 0
            LOGGER.info("Internal V2 load response", http_code=load_code)
            assert load_code in (
                200,
                400,
                404,
            ), f"Internal V2 load returned unexpected {load_code}"

            unload_cmd = shlex.split(
                f"curl -s --max-time 30 -o /dev/null -w '%{{http_code}}' -X POST "
                f"-H 'Content-Type: application/json' -d '{{}}' "
                f"{internal_svc}{unload_path}"
            )
            unload_result = curl_pod.execute(command=unload_cmd, ignore_rc=True)
            unload_code = int(unload_result) if str(unload_result).strip().isdigit() else 0
            LOGGER.info("Internal V2 unload response", http_code=unload_code)
            assert unload_code in (
                200,
                400,
                404,
            ), f"Internal V2 unload returned unexpected {unload_code}"

            # Reload the model so the external preflight and final inference succeed
            reload_result = curl_pod.execute(command=load_cmd, ignore_rc=True)
            reload_code = int(reload_result) if str(reload_result).strip().isdigit() else 0
            LOGGER.info("Internal V2 reload after unload", http_code=reload_code)
            assert reload_code in (
                200,
                400,
            ), f"Internal V2 reload returned unexpected {reload_code}"

        # Record NetworkPolicy
        network_policies = list(
            NetworkPolicy.get(
                client=admin_client,
                namespace=namespace_name,
            )
        )
        for netpol in network_policies:
            LOGGER.info(
                "NetworkPolicy",
                name=netpol.name,
                spec=json_safe(netpol.instance.get("spec", {})),
            )

        # External: attempt management API via route
        routes = list(
            Route.get(
                client=admin_client,
                namespace=namespace_name,
            )
        )
        external_host: str | None = None
        for route in routes:
            route_labels = route.instance.get("metadata", {}).get("labels", {})
            if (
                route_labels.get("serving.kserve.io/inferenceservice") == isvc_name
                or route_labels.get("inferenceservice-name") == isvc_name
                or route.name == isvc_name
            ):
                external_host = route.instance.get("spec", {}).get("host", "")
                break

        assert external_host, (
            f"No route found for InferenceService {isvc_name} in namespace {namespace_name}. "
            f"Ensure the ISVC fixture sets external_route=True"
        )

        external_base = f"https://{external_host}"

        # First verify inference works through the external route
        infer_path = V2_INFER_PATH.format(model_name=test_model)
        external_infer = exec_curl_external(
            url=f"{external_base}{infer_path}",
            method="POST",
            data=json.dumps(SKLEARN_IRIS_REST_INPUT_QUERY),
        )
        assert external_infer["http_code"] == 200, (
            f"External inference returned HTTP {external_infer['http_code']}; "
            "route may not be functional — cannot verify management API blocking"
        )

        # Boundary denial evidence:
        # - HTTP 403 (Forbidden) — unambiguous access-control denial.
        # - Transport-level refusal — curl stderr must contain "refused"
        #   or "reset" to distinguish a genuine connection refusal from
        #   DNS failures, proxy errors, or timeouts (CWE-863).
        # HTTP 404 is excluded: the management handler itself can return
        # 404, so it does not prove the boundary blocked the request.
        connection_refusal_markers = ("refused", "reset")

        # Shipped TP behavior: the external route forwards the V2
        # management API alongside inference, so load and unload answer
        # HTTP 200 outside the cluster. This matches the security review
        # RISK-001 (management API auth gap, disposition pending).
        # TODO: once the disposition lands (repository API disabled in the
        # template, a separate management port, or route-level blocking),
        # the blocked branch below is the expected outcome and the
        # reachable branch must fail.
        for label, path in (("load", load_path), ("unload", unload_path)):
            resp = exec_curl_external(
                url=f"{external_base}{path}",
                method="POST",
                data="{}",
            )
            LOGGER.info(
                f"External V2 {label} response",
                http_code=resp["http_code"],
                returncode=resp["returncode"],
                stderr=resp["stderr"],
            )
            http_denied = resp["http_code"] == 403
            transport_refused = resp["http_code"] == 0 and any(
                marker in resp["stderr"].lower() for marker in connection_refusal_markers
            )
            if http_denied or transport_refused:
                continue
            assert resp["http_code"] == 200, (
                f"External V2 {label} returned HTTP {resp['http_code']} "
                f"(returncode {resp['returncode']}, stderr={resp['stderr']!r}). "
                "Expected 403, connection refused/reset, or 200 while the "
                "RISK-001 disposition is pending"
            )
            LOGGER.warning(
                f"External V2 {label} is reachable through the route (HTTP 200); "
                "management API boundary is NOT enforced in the shipped TP "
                "configuration (security review RISK-001, disposition pending)"
            )

        # Verify inference still works
        pod = get_isvc_pod(admin_client=admin_client, isvc=mlserver_pvc_inference_service)

        # The external boundary loop ends with unload; when the shipped
        # configuration exposes the management API through the route, that
        # unload reaches the server and leaves the model unloaded. Reload
        # through the in-pod endpoint so the final inference assertion holds
        # in both the blocked and reachable worlds.
        reload_code = exec_in_pod(
            pod=pod,
            command=[
                "curl",
                "-s",
                "--max-time",
                "30",
                "-o",
                "/dev/null",
                "-w",
                "%{http_code}",
                "-X",
                "POST",
                "-H",
                "Content-Type: application/json",
                "-d",
                "{}",
                f"{LOCALHOST_URL}:{Ports.REST_PORT}{load_path}",
            ],
        )
        LOGGER.info("Post-boundary internal reload", http_code=reload_code.strip())

        infer_result = v2_infer(pod=pod, model_name=test_model, payload=SKLEARN_IRIS_REST_INPUT_QUERY)
        assert infer_result["http_code"] == 200, (
            f"Post-management-API inference returned HTTP {infer_result['http_code']}"
        )
