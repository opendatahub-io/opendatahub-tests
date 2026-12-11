"""
Pytest fixtures for MLServer multi-model serving tests.

Provides the fixtures that cannot be expressed as parameters over the shared
MLServer fixtures. Everything else reuses ``mlserver_serving_runtime``,
``mlserver_inference_service``, ``mlserver_model_service_account``,
``mlserver_model_pvc``, and ``mlserver_pvc_downloaded_model_data``.

Source: RHAISTRAT-3033
"""

from __future__ import annotations

import contextlib
import copy
from collections.abc import Generator
from typing import Any

import pytest
import structlog
from kubernetes.client.rest import ApiException
from kubernetes.dynamic import DynamicClient
from ocp_resources.inference_service import InferenceService
from ocp_resources.namespace import Namespace
from ocp_resources.persistent_volume_claim import PersistentVolumeClaim
from ocp_resources.secret import Secret
from ocp_resources.service_account import ServiceAccount
from ocp_resources.serving_runtime import ServingRuntime
from timeout_sampler import TimeoutExpiredError

from tests.model_serving.model_runtime.mlserver.constant import PREDICT_RESOURCES
from tests.model_serving.model_runtime.mlserver.multi_model.constant import (
    S3_PATH_10_MODEL,
    STORAGE_EXHAUSTION_PVC_SIZE,
)
from tests.model_serving.model_server.upgrade.utils import (
    load_baseline_from_configmap,
    save_baseline_to_configmap,
)
from utilities.constants import KServeDeploymentType, ModelFormat
from utilities.general import download_model_data
from utilities.inference_utils import create_isvc
from utilities.infra import s3_endpoint_secret

LOGGER = structlog.get_logger(name=__name__)


# ---------------------------------------------------------------------------
# Traceability
# ---------------------------------------------------------------------------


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
            resources=copy.deepcopy(PREDICT_RESOURCES["resources"]),
            wait=False,
            wait_for_predictor_pods=False,
        ) as isvc:
            yield isvc


# ---------------------------------------------------------------------------
# InferenceService fixtures — NFR
# ---------------------------------------------------------------------------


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
        resources=copy.deepcopy(PREDICT_RESOURCES["resources"]),
        wait_for_predictor_pods=True,
    ) as isvc:
        yield isvc


@pytest.fixture(scope="class")
def single_model_fleet(
    admin_client: DynamicClient,
    model_namespace: Namespace,
    mlserver_serving_runtime: ServingRuntime,
    s3_models_storage_uri: str,
    mlserver_model_service_account: ServiceAccount,
) -> Generator[list[InferenceService]]:
    """Fleet of 50 single-model ISVCs for scalability comparison (TC-NFR-002)."""
    with contextlib.ExitStack() as stack:
        fleet: list[InferenceService] = []
        for i in range(50):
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
                    resources=copy.deepcopy(PREDICT_RESOURCES["resources"]),
                    labels={"app": "single-model-bench"},
                    wait_for_predictor_pods=True,
                )
            )
            fleet.append(isvc)
        yield fleet


@pytest.fixture(scope="class")
def multi_model_fleet(
    admin_client: DynamicClient,
    model_namespace: Namespace,
    mlserver_serving_runtime: ServingRuntime,
    mlserver_model_pvc: PersistentVolumeClaim,
    mlserver_pvc_downloaded_model_data: str,
    mlserver_model_service_account: ServiceAccount,
) -> Generator[list[InferenceService]]:
    """Fleet of 5 multi-model ISVCs for scalability comparison (TC-NFR-002).

    The fleet shares one RWO PVC. This works on single-node clusters or where
    the PVC is ReadWriteOnce. On multi-node clusters the scheduler may place
    predictors on different nodes, causing mount failures. Use an RWX storage
    class or node affinity in that case.
    """
    storage_uri = f"pvc://{mlserver_model_pvc.name}/{mlserver_pvc_downloaded_model_data}"
    with contextlib.ExitStack() as stack:
        fleet: list[InferenceService] = []
        for i in range(5):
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
                    resources=copy.deepcopy(PREDICT_RESOURCES["resources"]),
                    labels={"app": "multi-model-bench"},
                    wait_for_predictor_pods=True,
                )
            )
            fleet.append(isvc)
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
    mlserver_serving_runtime: ServingRuntime,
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

    snapshot = _capture_serving_runtime_snapshot(runtime=mlserver_serving_runtime)
    save_baseline_to_configmap(
        client=admin_client,
        namespace=model_namespace.name,
        baselines={"serving_runtime_snapshot": snapshot},
    )
    return snapshot
