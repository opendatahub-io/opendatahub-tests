"""
Pytest fixtures for MLServer multi-model serving tests.

Provides the fixtures that cannot be expressed as parameters over the shared
MLServer fixtures. Everything else reuses ``mlserver_serving_runtime``,
``mlserver_inference_service``, ``mlserver_model_service_account``,
``mlserver_model_pvc``, and ``mlserver_pvc_downloaded_model_data``.

The upgrade scenario keeps its own pre/post-upgrade aware chain, for the
same reason ``mlserver/upgrade/conftest.py`` keeps its own: the shared
fixtures recreate resources and always tear them down, which would remove
the deployment under test at the pre-upgrade teardown and re-create it
post-upgrade instead of inspecting the upgraded original.

Source: RHAISTRAT-3033
"""

from __future__ import annotations

import contextlib
import copy
from collections.abc import Generator
from typing import Any, TypedDict

import pytest
import structlog
from kubernetes.client.rest import ApiException
from kubernetes.dynamic import DynamicClient
from ocp_resources.inference_service import InferenceService
from ocp_resources.namespace import Namespace
from ocp_resources.node import Node
from ocp_resources.persistent_volume_claim import PersistentVolumeClaim
from ocp_resources.secret import Secret
from ocp_resources.service_account import ServiceAccount
from ocp_resources.serving_runtime import ServingRuntime
from timeout_sampler import TimeoutExpiredError

from tests.model_serving.model_runtime.mlserver.constant import PREDICT_RESOURCES
from tests.model_serving.model_runtime.mlserver.multi_model.constant import (
    EXPECTED_MODEL_COUNT,
    FLEET_COMPACT_MULTI_RESOURCES,
    FLEET_COMPACT_SINGLE_RESOURCES,
    FLEET_MULTI_LABEL,
    FLEET_MULTI_LABEL_SELECTOR,
    FLEET_RESOURCE_PROFILE,
    FLEET_SINGLE_LABEL,
    FLEET_SINGLE_LABEL_SELECTOR,
    MULTI_MODEL_PVC_SIZE,
    S3_PATH_10_MODEL,
    STORAGE_EXHAUSTION_PVC_SIZE,
)
from tests.model_serving.model_runtime.mlserver.multi_model.utils import (
    get_fleet_sizes,
    load_baseline_from_configmap,
    record_pod_image,
    record_static_profile_env,
    v2_repository_index,
    wait_for_fleet_ready,
)
from tests.model_serving.model_server.upgrade.utils import save_baseline_to_configmap
from utilities.constants import (
    KServeDeploymentType,
    ModelFormat,
    ModelInferenceRuntime,
    RuntimeTemplates,
)
from utilities.general import download_model_data
from utilities.inference_utils import create_isvc
from utilities.infra import get_pods_by_isvc_label, s3_endpoint_secret
from utilities.serving_runtime import (
    ServingRuntimeFromTemplate,
    match_runtime_image_override,
)

LOGGER = structlog.get_logger(name=__name__)


# ---------------------------------------------------------------------------
# InferenceService fixtures — Negative
# ---------------------------------------------------------------------------


@pytest.fixture(scope="class")
def empty_storage_inference_service(
    admin_client: DynamicClient,
    model_namespace: Namespace,
    mlserver_serving_runtime: ServingRuntime,
    mlserver_model_service_account: ServiceAccount,
) -> Generator[InferenceService]:
    """ISVC with an empty storage path, zero models (TC-NEG-002)."""
    with (
        PersistentVolumeClaim(
            name="empty-storage-pvc",
            namespace=model_namespace.name,
            client=admin_client,
            size="1Gi",
            accessmodes="ReadWriteOnce",
        ) as pvc,
        create_isvc(
            client=admin_client,
            name="empty-storage-isvc",
            namespace=model_namespace.name,
            runtime=mlserver_serving_runtime.name,
            storage_uri=f"pvc://{pvc.name}/",
            model_format=mlserver_serving_runtime.instance.spec.supportedModelFormats[0].name,
            model_service_account=mlserver_model_service_account.name,
            deployment_mode=KServeDeploymentType.RAW_DEPLOYMENT,
            external_route=True,
            resources=copy.deepcopy(PREDICT_RESOURCES["resources"]),
            wait=False,
            wait_for_predictor_pods=False,
        ) as isvc,
    ):
        yield isvc


@pytest.fixture(scope="class")
def invalid_credentials_inference_service(
    admin_client: DynamicClient,
    model_namespace: Namespace,
    mlserver_serving_runtime: ServingRuntime,
    models_s3_bucket_name: str,
    models_s3_bucket_region: str,
    models_s3_bucket_endpoint: str,
) -> Generator[InferenceService]:
    """ISVC with intentionally wrong S3 credentials (TC-NEG-008)."""
    with (
        s3_endpoint_secret(
            client=admin_client,
            name="bad-credentials-secret",
            namespace=model_namespace.name,
            aws_access_key="INVALID_KEY_ID",
            aws_secret_access_key="INVALID_SECRET_KEY",  # pragma: allowlist secret
            aws_s3_bucket=models_s3_bucket_name,
            aws_s3_region=models_s3_bucket_region,
            aws_s3_endpoint=models_s3_bucket_endpoint,
        ) as bad_secret,
        ServiceAccount(
            client=admin_client,
            namespace=model_namespace.name,
            name="bad-credentials-sa",
            secrets=[{"name": bad_secret.name}],
        ) as bad_sa,
        create_isvc(
            client=admin_client,
            name="invalid-creds-isvc",
            namespace=model_namespace.name,
            runtime=mlserver_serving_runtime.name,
            storage_uri=f"s3://{models_s3_bucket_name}/{S3_PATH_10_MODEL}/",
            model_format=ModelFormat.SKLEARN,
            model_service_account=bad_sa.name,
            deployment_mode=KServeDeploymentType.RAW_DEPLOYMENT,
            external_route=True,
            resources=copy.deepcopy(PREDICT_RESOURCES["resources"]),
            wait=False,
            wait_for_predictor_pods=False,
        ) as isvc,
    ):
        yield isvc


@pytest.fixture(scope="class")
def storage_exhaustion_inference_service(
    admin_client: DynamicClient,
    model_namespace: Namespace,
    mlserver_serving_runtime: ServingRuntime,
    mlserver_model_service_account: ServiceAccount,
    kserve_s3_secret: Secret,
    models_s3_bucket_name: str,
    models_s3_bucket_endpoint: str,
    models_s3_bucket_region: str,
) -> Generator[InferenceService]:
    """ISVC with an undersized PVC to trigger ENOSPC (TC-NEG-009)."""
    with PersistentVolumeClaim(
        name="undersized-pvc",
        namespace=model_namespace.name,
        client=admin_client,
        size=STORAGE_EXHAUSTION_PVC_SIZE,
        accessmodes="ReadWriteOnce",
    ) as pvc:
        try:
            model_path = download_model_data(
                client=admin_client,
                model_namespace=model_namespace.name,
                credentials_secret_name=kserve_s3_secret.name,
                model_pvc_name=pvc.name,
                bucket_name=models_s3_bucket_name,
                aws_endpoint_url=models_s3_bucket_endpoint,
                aws_default_region=models_s3_bucket_region,
                model_path=S3_PATH_10_MODEL,
                use_sub_path=True,
                restricted_scc_init=True,
            )
            storage_uri = f"pvc://{pvc.name}/{model_path}"
        except (TimeoutExpiredError, ApiException, OSError) as exc:
            LOGGER.info("Storage exhaustion staging failed as expected", error=str(exc))
            storage_uri = f"pvc://{pvc.name}/"

        with create_isvc(
            client=admin_client,
            name="storage-exhaustion-isvc",
            namespace=model_namespace.name,
            runtime=mlserver_serving_runtime.name,
            storage_uri=storage_uri,
            model_format=mlserver_serving_runtime.instance.spec.supportedModelFormats[0].name,
            model_service_account=mlserver_model_service_account.name,
            deployment_mode=KServeDeploymentType.RAW_DEPLOYMENT,
            external_route=True,
            resources=copy.deepcopy(PREDICT_RESOURCES["resources"]),
            wait=False,
            wait_for_predictor_pods=False,
        ) as isvc:
            yield isvc


# ---------------------------------------------------------------------------
# InferenceService fixtures — NFR
# ---------------------------------------------------------------------------


@pytest.fixture(scope="class")
def boundary_private_inference_service(
    admin_client: DynamicClient,
    model_namespace: Namespace,
    mlserver_serving_runtime: ServingRuntime,
    models_s3_bucket_name: str,
    mlserver_model_service_account: ServiceAccount,
) -> Generator[InferenceService]:
    """Private (no Route) multi-model ISVC for the internal management-API probe.

    The odh-model-controller's raw-deployment NetworkPolicy admits in-cluster
    traffic to the predictor only while the ISVC has no Route; the routed ISVC
    used for the external probe cannot also serve the internal probe. S3
    storage lets this ISVC stage its own resident set (no shared PVC), and
    without a Route the trusted-cluster-access rule applies — the STRAT's TP
    posture: the management endpoint stays within the trusted cluster access
    boundary, with no dedicated management-API auth until GA.
    """
    with create_isvc(
        client=admin_client,
        name="boundary-private-isvc",
        namespace=model_namespace.name,
        runtime=mlserver_serving_runtime.name,
        storage_uri=f"s3://{models_s3_bucket_name}/{S3_PATH_10_MODEL}/",
        model_format=mlserver_serving_runtime.instance.spec.supportedModelFormats[0].name,
        model_service_account=mlserver_model_service_account.name,
        deployment_mode=KServeDeploymentType.RAW_DEPLOYMENT,
        resources=copy.deepcopy(PREDICT_RESOURCES["resources"]),
        wait_for_predictor_pods=True,
    ) as isvc:
        yield isvc


@pytest.fixture(scope="class")
def baseline_inference_service(
    admin_client: DynamicClient,
    model_namespace: Namespace,
    mlserver_serving_runtime: ServingRuntime,
    s3_models_storage_uri: str,
    mlserver_model_service_account: ServiceAccount,
) -> Generator[InferenceService]:
    """Single-model baseline for PSAP benchmark comparison (TC-NFR-001).

    This stays local because TC-NFR-001 needs the baseline and the multi-model
    ISVC in the same test, and a pytest fixture cannot be instantiated twice
    with different parameters.
    """
    with create_isvc(
        client=admin_client,
        name="baseline-isvc",
        namespace=model_namespace.name,
        runtime=mlserver_serving_runtime.name,
        storage_uri=s3_models_storage_uri,
        model_format=ModelFormat.SKLEARN,
        model_service_account=mlserver_model_service_account.name,
        deployment_mode=KServeDeploymentType.RAW_DEPLOYMENT,
        external_route=True,
        resources=copy.deepcopy(PREDICT_RESOURCES["resources"]),
        wait_for_predictor_pods=True,
    ) as isvc:
        yield isvc


def _resolve_fleet_resources() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Resolve (single, multi) fleet resources for the active profile.

    "production" uses the suite-standard PREDICT_RESOURCES so the efficiency
    evidence represents standard deployments; "compact" uses measured-need
    sizing for capacity-constrained clusters. Invalid profiles fail loudly.
    """
    if FLEET_RESOURCE_PROFILE == "production":
        return PREDICT_RESOURCES["resources"], PREDICT_RESOURCES["resources"]
    if FLEET_RESOURCE_PROFILE == "compact":
        return FLEET_COMPACT_SINGLE_RESOURCES, FLEET_COMPACT_MULTI_RESOURCES
    pytest.fail(f"Invalid FLEET_RESOURCE_PROFILE '{FLEET_RESOURCE_PROFILE}': expected 'production' or 'compact'.")


@pytest.fixture(scope="class")
def fleet_resources() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Fleet (single, multi) resources for the active profile; resolved once."""
    return _resolve_fleet_resources()


@pytest.fixture(scope="class")
def fleet_sizes(
    admin_client: DynamicClient,
    nodes: list[Node],
    fleet_resources: tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]],
) -> tuple[int, int]:
    """Deployable (single, multi) fleet sizes from measured free capacity.

    Reuses the session-scoped ``nodes`` fixture (the same convention as
    ``gpu_count_on_cluster``); computed once before any fleet ISVC exists so
    both fleets share one capacity budget. Fails loudly when the cluster
    cannot host the minimum fleet.
    """
    single_resources, multi_resources = fleet_resources
    return get_fleet_sizes(
        admin_client=admin_client,
        nodes=nodes,
        single_resources=single_resources,
        multi_resources=multi_resources,
        resource_profile=FLEET_RESOURCE_PROFILE,
    )


@pytest.fixture(scope="class")
def single_model_fleet(
    admin_client: DynamicClient,
    model_namespace: Namespace,
    mlserver_serving_runtime: ServingRuntime,
    s3_models_storage_uri: str,
    mlserver_model_service_account: ServiceAccount,
    fleet_sizes: tuple[int, int],
    fleet_resources: tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]],
) -> Generator[list[InferenceService]]:
    """Fleet of single-model ISVCs sized to cluster capacity (TC-NFR-002).

    All ISVCs are created without per-ISVC waits and awaited as a batch via
    ``wait_for_fleet_ready``, so wall time tracks the slowest ISVC rather
    than the sum of all startups; readiness failures fail loudly with full
    fleet state instead of hanging per ISVC.
    """
    single_count, _multi_count = fleet_sizes
    single_resources, _multi_resources = fleet_resources
    with contextlib.ExitStack() as stack:
        fleet: list[InferenceService] = []
        for i in range(single_count):
            isvc = stack.enter_context(
                cm=create_isvc(
                    client=admin_client,
                    name=f"single-bench-{i:03d}",
                    namespace=model_namespace.name,
                    runtime=mlserver_serving_runtime.name,
                    storage_uri=s3_models_storage_uri,
                    model_format=ModelFormat.SKLEARN,
                    model_service_account=mlserver_model_service_account.name,
                    deployment_mode=KServeDeploymentType.RAW_DEPLOYMENT,
                    external_route=True,
                    resources=copy.deepcopy(single_resources),
                    labels=copy.deepcopy(FLEET_SINGLE_LABEL),
                    wait=False,
                    wait_for_predictor_pods=False,
                )
            )
            fleet.append(isvc)
        wait_for_fleet_ready(
            admin_client=admin_client,
            namespace=model_namespace.name,
            label_selector=FLEET_SINGLE_LABEL_SELECTOR,
            planned_count=single_count,
        )
        yield fleet


@pytest.fixture(scope="class")
def multi_model_fleet(
    admin_client: DynamicClient,
    model_namespace: Namespace,
    mlserver_serving_runtime: ServingRuntime,
    models_s3_bucket_name: str,
    mlserver_model_service_account: ServiceAccount,
    fleet_sizes: tuple[int, int],
    fleet_resources: tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]],
) -> Generator[list[InferenceService]]:
    """Fleet of multi-model ISVCs sized to cluster capacity (TC-NFR-002).

    Each ISVC stages the 10-model resident set from S3 via its own
    storage-initializer — the same KServe storage choice as the single-model
    fleet, so the efficiency comparison is apples-to-apples and pods schedule
    freely across nodes. The STRAT defines the PVC path for a single serving
    replica mounting as a reader (validated by TC-E2E-001..007); fleet-scale
    shared-RWO access is outside those assumptions.
    """
    _single_count, multi_count = fleet_sizes
    _single_resources, multi_resources = fleet_resources
    storage_uri = f"s3://{models_s3_bucket_name}/{S3_PATH_10_MODEL}/"
    with contextlib.ExitStack() as stack:
        fleet: list[InferenceService] = []
        for i in range(multi_count):
            isvc = stack.enter_context(
                cm=create_isvc(
                    client=admin_client,
                    name=f"multi-bench-{i:03d}",
                    namespace=model_namespace.name,
                    runtime=mlserver_serving_runtime.name,
                    storage_uri=storage_uri,
                    model_format=mlserver_serving_runtime.instance.spec.supportedModelFormats[0].name,
                    model_service_account=mlserver_model_service_account.name,
                    deployment_mode=KServeDeploymentType.RAW_DEPLOYMENT,
                    external_route=True,
                    resources=copy.deepcopy(multi_resources),
                    labels=copy.deepcopy(FLEET_MULTI_LABEL),
                    wait=False,
                    wait_for_predictor_pods=False,
                )
            )
            fleet.append(isvc)
        wait_for_fleet_ready(
            admin_client=admin_client,
            namespace=model_namespace.name,
            label_selector=FLEET_MULTI_LABEL_SELECTOR,
            planned_count=multi_count,
        )

        # STRAT-mandated inventory check: every multi-bench ISVC must hold
        # the full 10-model resident set. Uses the V2 repository index —
        # never GET /v2/models — per the STRAT's inventory guidance.
        for isvc in fleet:
            isvc_pod = get_pods_by_isvc_label(client=admin_client, isvc=isvc)[0]
            repo_index = v2_repository_index(pod=isvc_pod)
            index_count = len(repo_index)
            LOGGER.info(
                "Multi-bench repository index",
                isvc=isvc.name,
                model_count=index_count,
            )
            assert index_count == EXPECTED_MODEL_COUNT, (
                f"{isvc.name} registered {index_count} models, "
                f"expected {EXPECTED_MODEL_COUNT}: {sorted(entry.get('name', '') for entry in repo_index)}"
            )
        yield fleet


# ---------------------------------------------------------------------------
# Upgrade fixtures
# ---------------------------------------------------------------------------


def _capture_serving_runtime_snapshot(runtime: ServingRuntime) -> dict[str, Any]:
    """Capture ServingRuntime spec and annotations for baseline comparison."""
    instance = runtime.instance.to_dict()
    spec = instance.get("spec", {})
    annotations = instance.get("metadata", {}).get("annotations", {})
    return {
        "name": runtime.name,
        "namespace": runtime.namespace,
        "spec": spec,
        "annotations": annotations,
    }


@pytest.fixture(scope="class")
def pre_upgrade_serving_runtime_snapshot(
    pytestconfig: pytest.Config,
    admin_client: DynamicClient,
    multi_model_upgrade_serving_runtime: ServingRuntime,
    model_namespace: Namespace,
) -> dict[str, Any]:
    """ServingRuntime spec snapshot for pre/post upgrade comparison.

    Pre-upgrade: captures the live ServingRuntime state and saves it to a ConfigMap.
    Post-upgrade: loads the previously saved snapshot from the ConfigMap.
    """
    if getattr(pytestconfig.option, "post_upgrade", False):
        baselines = load_baseline_from_configmap(
            client=admin_client,
            namespace=model_namespace.name,
        )
        snapshot = baselines.get("serving_runtime_snapshot")
        assert snapshot is not None, (
            f"Missing 'serving_runtime_snapshot' key in baseline ConfigMap for namespace "
            f"'{model_namespace.name}'. Ensure pre-upgrade tests ran successfully."
        )
        return snapshot

    snapshot = _capture_serving_runtime_snapshot(runtime=multi_model_upgrade_serving_runtime)
    save_baseline_to_configmap(
        client=admin_client,
        namespace=model_namespace.name,
        baselines={"serving_runtime_snapshot": snapshot},
    )
    return snapshot


# ---------------------------------------------------------------------------
# Upgrade fixtures (TC-UPG-001/002)
#
# Pre/post-upgrade aware, kept local for the same reason
# mlserver/upgrade/conftest.py keeps its own chain: the shared fixtures
# recreate resources and always tear them down. Pre-upgrade runs must keep
# the deployment in place (teardown=teardown_resources is False), and
# post-upgrade runs must retrieve the upgraded resources without
# recreating them or re-downloading the models. The ServingRuntime in
# particular must never be re-created post-upgrade, or the platform
# upgrade being verified would be overwritten by the template.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="class")
def upgrade_s3_secret(
    pytestconfig: pytest.Config,
    admin_client: DynamicClient,
    model_namespace: Namespace,
    aws_access_key_id: str,
    aws_secret_access_key: str,
    models_s3_bucket_name: str,
    models_s3_bucket_region: str,
    models_s3_bucket_endpoint: str,
    teardown_resources: bool,
) -> Generator[Secret]:
    """S3 access Secret for the upgrade chain.

    Post-upgrade: retrieves the secret left in place by the pre-upgrade run.
    """
    if getattr(pytestconfig.option, "post_upgrade", False):
        yield Secret(
            client=admin_client,
            namespace=model_namespace.name,
            name="models-bucket-secret",
        )
    else:
        with s3_endpoint_secret(
            client=admin_client,
            name="models-bucket-secret",
            namespace=model_namespace.name,
            aws_access_key=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            aws_s3_bucket=models_s3_bucket_name,
            aws_s3_endpoint=models_s3_bucket_endpoint,
            aws_s3_region=models_s3_bucket_region,
            teardown=teardown_resources,
        ) as secret:
            yield secret


@pytest.fixture(scope="class")
def upgrade_model_service_account(
    pytestconfig: pytest.Config,
    admin_client: DynamicClient,
    upgrade_s3_secret: Secret,
    teardown_resources: bool,
) -> Generator[ServiceAccount]:
    """ServiceAccount for the upgrade InferenceService, linked to the S3 secret.

    Post-upgrade: retrieves the existing ServiceAccount without recreating it.
    """
    if getattr(pytestconfig.option, "post_upgrade", False):
        yield ServiceAccount(
            client=admin_client,
            namespace=upgrade_s3_secret.namespace,
            name="multi-model-sa",
        )
    else:
        with ServiceAccount(
            client=admin_client,
            namespace=upgrade_s3_secret.namespace,
            name="multi-model-sa",
            secrets=[{"name": upgrade_s3_secret.name}],
            teardown=teardown_resources,
        ) as sa:
            yield sa


@pytest.fixture(scope="class")
def multi_model_upgrade_serving_runtime(
    pytestconfig: pytest.Config,
    admin_client: DynamicClient,
    model_namespace: Namespace,
    mlserver_runtime_image: str | None,
    teardown_resources: bool,
) -> Generator[ServingRuntime]:
    """MLServer ServingRuntime from the CPU template for the upgrade tests.

    Post-upgrade: retrieves the ServingRuntime left by the pre-upgrade run
    without recreating it, so the upgraded spec is the one under test.
    """
    if getattr(pytestconfig.option, "post_upgrade", False):
        runtime = ServingRuntime(
            client=admin_client,
            name=ModelInferenceRuntime.MLSERVER_RUNTIME,
            namespace=model_namespace.name,
        )
        yield runtime
        runtime.clean_up()
    else:
        with ServingRuntimeFromTemplate(
            client=admin_client,
            name=ModelInferenceRuntime.MLSERVER_RUNTIME,
            namespace=model_namespace.name,
            template_name=RuntimeTemplates.MLSERVER,
            deployment_type=KServeDeploymentType.RAW_DEPLOYMENT,
            runtime_image=match_runtime_image_override(mlserver_runtime_image, cuda_template=False),
            teardown=teardown_resources,
        ) as runtime:
            yield runtime


@pytest.fixture(scope="class")
def upgrade_model_pvc(
    pytestconfig: pytest.Config,
    admin_client: DynamicClient,
    model_namespace: Namespace,
    teardown_resources: bool,
) -> Generator[PersistentVolumeClaim]:
    """PVC for the 10-model repository in the upgrade scenario.

    Post-upgrade: retrieves the existing PVC without recreating it.
    """
    if getattr(pytestconfig.option, "post_upgrade", False):
        yield PersistentVolumeClaim(
            client=admin_client,
            name="multi-model-pvc",
            namespace=model_namespace.name,
        )
    else:
        with PersistentVolumeClaim(
            client=admin_client,
            name="multi-model-pvc",
            namespace=model_namespace.name,
            size=MULTI_MODEL_PVC_SIZE,
            accessmodes="ReadWriteOnce",
            teardown=teardown_resources,
        ) as pvc:
            yield pvc


@pytest.fixture(scope="class")
def upgrade_staged_model_data(
    pytestconfig: pytest.Config,
    admin_client: DynamicClient,
    model_namespace: Namespace,
    upgrade_model_pvc: PersistentVolumeClaim,
    upgrade_s3_secret: Secret,
    models_s3_bucket_name: str,
    models_s3_bucket_endpoint: str,
    models_s3_bucket_region: str,
) -> str:
    """Stage the 10-model repository onto the upgrade PVC.

    Post-upgrade: returns the model path without re-downloading.
    """
    if getattr(pytestconfig.option, "post_upgrade", False):
        return S3_PATH_10_MODEL

    return download_model_data(
        client=admin_client,
        model_namespace=model_namespace.name,
        credentials_secret_name=upgrade_s3_secret.name,
        model_pvc_name=upgrade_model_pvc.name,
        bucket_name=models_s3_bucket_name,
        aws_endpoint_url=models_s3_bucket_endpoint,
        aws_default_region=models_s3_bucket_region,
        model_path=S3_PATH_10_MODEL,
        use_sub_path=True,
        restricted_scc_init=True,
    )


@pytest.fixture(scope="class")
def multi_model_upgrade_inference_service(
    pytestconfig: pytest.Config,
    admin_client: DynamicClient,
    model_namespace: Namespace,
    multi_model_upgrade_serving_runtime: ServingRuntime,
    upgrade_model_pvc: PersistentVolumeClaim,
    upgrade_staged_model_data: str,
    upgrade_model_service_account: ServiceAccount,
    teardown_resources: bool,
) -> Generator[InferenceService]:
    """10-model InferenceService using PVC storage for the upgrade scenario.

    After deployment, records the pod image reference (RHAI-49122) and the
    static-profile environment defaults.

    Post-upgrade: retrieves the existing InferenceService by name without
    recreating it, so the upgraded deployment is the one under test.
    """
    if getattr(pytestconfig.option, "post_upgrade", False):
        isvc = InferenceService(
            client=admin_client,
            name="multi-model-isvc",
            namespace=model_namespace.name,
        )
        yield isvc
        isvc.clean_up()
    else:
        storage_uri = f"pvc://{upgrade_model_pvc.name}/{upgrade_staged_model_data}"

        with create_isvc(
            client=admin_client,
            name="multi-model-isvc",
            namespace=model_namespace.name,
            runtime=multi_model_upgrade_serving_runtime.name,
            storage_uri=storage_uri,
            model_format=multi_model_upgrade_serving_runtime.instance.spec.supportedModelFormats[0].name,
            model_service_account=upgrade_model_service_account.name,
            deployment_mode=KServeDeploymentType.RAW_DEPLOYMENT,
            resources=copy.deepcopy(PREDICT_RESOURCES["resources"]),
            external_route=True,
            wait_for_predictor_pods=True,
            teardown=teardown_resources,
        ) as isvc:
            deployment_snapshot = _capture_deployment_snapshot(
                pods=get_pods_by_isvc_label(client=admin_client, isvc=isvc)
            )
            if deployment_snapshot is not None:
                LOGGER.info(
                    "Upgrade InferenceService deployment snapshot",
                    **deployment_snapshot["image_info"],
                )
                LOGGER.info(
                    "Upgrade InferenceService env defaults",
                    env=deployment_snapshot["env_info"],
                )
                save_baseline_to_configmap(
                    client=admin_client,
                    namespace=model_namespace.name,
                    baselines={"deployment_snapshot": deployment_snapshot},
                )
            yield isvc


class UpgradeDeploymentSnapshot(TypedDict):
    """Deployment facts recorded before the upgrade, as a named contract.

    ``image_info`` carries the container image reference and digest
    (RHAI-49122 traceability), ``env_info`` the static-profile environment
    defaults, and ``pod_name`` the predictor pod the fields were read from.
    Persisted in the baseline ConfigMap so the post-upgrade run can consume
    it without re-deriving anything.
    """

    image_info: dict[str, str]
    env_info: dict[str, str | None]
    pod_name: str


def _capture_deployment_snapshot(pods: list) -> UpgradeDeploymentSnapshot | None:
    """Capture the deployment snapshot from the first predictor pod."""
    if not pods:
        return None
    pod = pods[0]
    return {
        "image_info": record_pod_image(pod),
        "env_info": record_static_profile_env(pod),
        "pod_name": pod.name,
    }


@pytest.fixture(scope="class")
def upgrade_deployment_snapshot(
    pytestconfig: pytest.Config,
    admin_client: DynamicClient,
    model_namespace: Namespace,
) -> dict[str, Any] | None:
    """Deployment snapshot for the upgrade InferenceService.

    Pre-upgrade: the ``multi_model_upgrade_inference_service`` fixture captures and
    persists the snapshot to the baseline ConfigMap; this fixture returns
    None until a pre-upgrade test consumes it.

    Post-upgrade: loads the persisted snapshot from the baseline ConfigMap
    so tests get the pre-upgrade image, env and pod as a named structure
    without re-deriving them from the upgraded deployment.
    """
    if getattr(pytestconfig.option, "post_upgrade", False):
        baselines = load_baseline_from_configmap(
            client=admin_client,
            namespace=model_namespace.name,
        )
        return baselines.get("deployment_snapshot")
    return None
