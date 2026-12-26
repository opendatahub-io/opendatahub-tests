"""
Pytest fixtures for MLServer model serving runtime tests.

This module provides fixtures for:
- Setting up MLServer serving runtimes using pre-installed templates
- Creating inference services and related Kubernetes resources
- Managing S3 secrets and service accounts
- Providing test utilities like snapshots and pod resources
"""

import copy
import os
from collections.abc import Generator
from typing import Any, cast

import pytest
import structlog
from kubernetes.client.rest import ApiException
from kubernetes.dynamic import DynamicClient
from ocp_resources.cluster_version import ClusterVersion
from ocp_resources.inference_service import InferenceService
from ocp_resources.namespace import Namespace
from ocp_resources.persistent_volume_claim import PersistentVolumeClaim
from ocp_resources.pod import Pod
from ocp_resources.resource import get_client
from ocp_resources.secret import Secret
from ocp_resources.service_account import ServiceAccount
from ocp_resources.serving_runtime import ServingRuntime
from semver import Version
from syrupy.extensions.json import JSONSnapshotExtension
from timeout_sampler import TimeoutExpiredError

from tests.model_serving.model_runtime.mlserver.constant import (
    MLSERVER_ACCELERATOR_IDENTIFIER,
    MLSERVER_MODELCAR_MIN_OCP_VERSION,
    MLSERVER_RUNTIME_NAME_MAP,
    MLSERVER_TEMPLATE_MAP,
    PREDICT_RESOURCES,
)
from utilities.constants import (
    KServeDeploymentType,
    Labels,
    ModelInferenceRuntime,
    RuntimeTemplates,
)
from utilities.general import download_model_data
from utilities.inference_utils import create_isvc
from utilities.infra import get_pods_by_isvc_label
from utilities.serving_runtime import (
    ServingRuntimeFromTemplate,
    match_runtime_image_override,
)

LOGGER = structlog.get_logger(name=__name__)


@pytest.fixture(scope="session")
def skip_if_no_gpu_for_mlserver(supported_accelerator_type: str | None) -> None:
    """Fail if no GPU accelerator configured for MLServer GPU tests."""
    if not supported_accelerator_type or supported_accelerator_type.lower() != "nvidia":
        pytest.fail(f"MLServer GPU tests require nvidia accelerator, got: {supported_accelerator_type}")


def _get_completed_ocp_version() -> Version | None:
    """Return the OCP version of the latest completed update, or None on failure."""
    kubeconfig = os.environ.get("KUBECONFIG", os.path.expanduser("~/.kube/config"))
    if not os.path.exists(kubeconfig):
        return None

    try:
        client = get_client()
        cluster_version = ClusterVersion(client=client, name="version", ensure_exists=True)
        for entry in cluster_version.instance.status.history or []:
            if entry.state == "Completed":
                return Version.parse(version=str(entry.version))
    except ValueError, TypeError, AttributeError, OSError, ApiException, TimeoutExpiredError:
        LOGGER.warning("Could not determine OCP version during collection, keeping model car tests")

    return None


def pytest_collection_modifyitems(items: list[pytest.Item], config: pytest.Config) -> None:
    """Deselect model car tests on OCP < 4.20 (ImageVolume not supported)."""
    model_car_items = [item for item in items if "/model_car/" in str(item.path)]
    if not model_car_items:
        return

    ocp_version = _get_completed_ocp_version()
    LOGGER.info(f"OCP version: {ocp_version}, min required for model car: {MLSERVER_MODELCAR_MIN_OCP_VERSION}")
    if ocp_version is None or ocp_version >= MLSERVER_MODELCAR_MIN_OCP_VERSION:
        return
    config.hook.pytest_deselected(items=model_car_items)
    items[:] = [item for item in items if item not in model_car_items]


@pytest.fixture(scope="class")
def mlserver_serving_runtime(
    request: pytest.FixtureRequest,
    admin_client: DynamicClient,
    model_namespace: Namespace,
    supported_accelerator_type: str | None,
    mlserver_runtime_image: str | None,
) -> Generator[ServingRuntime]:
    """Provides a ServingRuntime, selecting CPU or CUDA template based on params.

    Uses CUDA template only when request.param contains 'gpu': True.
    Otherwise uses the CPU template regardless of --supported-accelerator-type.

    Args:
        request: Pytest fixture request containing deployment parameters.
        admin_client: Kubernetes dynamic client.
        model_namespace: Kubernetes namespace for model deployment.
        supported_accelerator_type: Accelerator type from CLI (e.g., 'nvidia').
        mlserver_runtime_image: Optional container image override for the runtime.

    Yields:
        ServingRuntime: An instance of the MLServer ServingRuntime (CPU or CUDA).
    """
    params = request.param if hasattr(request, "param") and isinstance(request.param, dict) else {}
    use_gpu = params.get("gpu", False)

    if use_gpu:
        accelerator = (supported_accelerator_type or "").lower()
        template_name = MLSERVER_TEMPLATE_MAP.get(accelerator, RuntimeTemplates.MLSERVER_CUDA)
        runtime_name = MLSERVER_RUNTIME_NAME_MAP.get(accelerator, ModelInferenceRuntime.MLSERVER_CUDA_RUNTIME)
    else:
        template_name = RuntimeTemplates.MLSERVER
        runtime_name = ModelInferenceRuntime.MLSERVER_RUNTIME

    with ServingRuntimeFromTemplate(
        client=admin_client,
        name=runtime_name,
        namespace=model_namespace.name,
        template_name=template_name,
        deployment_type=request.param["deployment_mode"],
        runtime_image=match_runtime_image_override(mlserver_runtime_image, cuda_template=use_gpu),
    ) as model_runtime:
        yield model_runtime


@pytest.fixture(scope="class")
def mlserver_inference_service(
    request: pytest.FixtureRequest,
    admin_client: DynamicClient,
    model_namespace: Namespace,
    mlserver_serving_runtime: ServingRuntime,
    supported_accelerator_type: str | None,
    s3_models_storage_uri: str,
    mlserver_model_service_account: ServiceAccount,
) -> Generator[InferenceService]:
    """Creates a configured InferenceService with dynamic accelerator-aware GPU resources.

    Supports optional GPU allocation via gpu_count param. When gpu_count > 0 and
    supported_accelerator_type is set, the appropriate GPU identifier and resource
    limits are applied to the ISVC container spec.

    Args:
        request: Pytest fixture request containing test parameters.
        admin_client: Kubernetes dynamic client.
        model_namespace: Kubernetes namespace for model deployment.
        mlserver_serving_runtime: The MLServer ServingRuntime instance.
        supported_accelerator_type: Accelerator type from CLI (e.g., 'nvidia').
        s3_models_storage_uri: URI for the S3 storage location of models.
        mlserver_model_service_account: Service account for the model.

    Yields:
        InferenceService: A configured InferenceService resource.
    """
    params = request.param
    storage_uri = params.get("storage_uri") or s3_models_storage_uri

    service_config = {
        "client": admin_client,
        "name": params.get("name"),
        "namespace": model_namespace.name,
        "runtime": mlserver_serving_runtime.name,
        "storage_uri": storage_uri,
        "model_format": params.get(
            "model_format", mlserver_serving_runtime.instance.spec.supportedModelFormats[0].name
        ),
        "model_service_account": mlserver_model_service_account.name,
        "deployment_mode": params.get("deployment_mode", KServeDeploymentType.STANDARD),
        "external_route": params.get("enable_external_route", False),
        "enable_auth": params.get("enable_auth", False),
    }

    gpu_count = params.get("gpu_count", 0)
    timeout = params.get("timeout")
    # get_deployment_config_dict and BASE_RAW_DEPLOYMENT_CONFIG emit the
    # hyphenated key; honor it so the configured value is not dropped, with
    # an explicit min_replicas value taking precedence, including zero.
    min_replicas = params.get("min_replicas", params.get("min-replicas"))

    if params.get("resources"):
        resources = copy.deepcopy(params["resources"])
    else:
        resources = copy.deepcopy(cast(dict[str, dict[str, str]], PREDICT_RESOURCES["resources"]))
    if gpu_count > 0:
        accelerator = (supported_accelerator_type or "").lower()
        identifier = MLSERVER_ACCELERATOR_IDENTIFIER.get(accelerator, Labels.Nvidia.NVIDIA_COM_GPU)
        resources["requests"][identifier] = gpu_count
        resources["limits"][identifier] = gpu_count

    service_config["resources"] = resources
    service_config["volumes"] = copy.deepcopy(PREDICT_RESOURCES["volumes"])
    service_config["volumes_mounts"] = copy.deepcopy(PREDICT_RESOURCES["volume_mounts"])

    if params.get("labels"):
        service_config["labels"] = copy.deepcopy(params["labels"])

    if params.get("model_env_variables"):
        service_config["model_env_variables"] = copy.deepcopy(params["model_env_variables"])

    if timeout:
        service_config["timeout"] = timeout

    if min_replicas is not None:
        service_config["min_replicas"] = min_replicas

    service_config["wait"] = params.get("wait", True)
    service_config["wait_for_predictor_pods"] = params.get("wait_for_predictor_pods", True)

    with create_isvc(**service_config) as isvc:
        yield isvc


@pytest.fixture(scope="class")
def mlserver_model_service_account(admin_client: DynamicClient, kserve_s3_secret: Secret) -> Generator[ServiceAccount]:
    """
    Creates and yields a ServiceAccount linked to the provided S3 secret for MLServer models.

    Args:
        admin_client (DynamicClient): Kubernetes dynamic client.
        kserve_s3_secret (Secret): The Kubernetes secret containing S3 credentials.

    Yields:
        ServiceAccount: A ServiceAccount configured with access to the S3 secret.
    """
    with ServiceAccount(
        client=admin_client,
        namespace=kserve_s3_secret.namespace,
        name="mlserver-models-bucket-sa",
        secrets=[{"name": kserve_s3_secret.name}],
    ) as sa:
        yield sa


@pytest.fixture(scope="class")
def mlserver_model_pvc(
    request: pytest.FixtureRequest,
    admin_client: DynamicClient,
    model_namespace: Namespace,
) -> Generator[PersistentVolumeClaim, Any, Any]:
    """Create a PersistentVolumeClaim for storing MLServer model data.

    Args:
        request: Pytest request with parameters:
            - pvc-size: Size of the PVC (e.g., "5Gi")
            - access-modes: Access mode (default: "ReadWriteOnce")
            - storage-class-name: Optional storage class
        admin_client: Kubernetes admin client
        model_namespace: Namespace for the PVC

    Yields:
        PersistentVolumeClaim: Created PVC resource
    """
    pvc_kwargs: dict[str, Any] = {
        "name": "mlserver-model-pvc",
        "namespace": model_namespace.name,
        "client": admin_client,
        "size": request.param["pvc-size"],
        "accessmodes": request.param.get("access-modes", "ReadWriteOnce"),
    }
    if storage_class_name := request.param.get("storage-class-name"):
        pvc_kwargs["storage_class"] = storage_class_name

    with PersistentVolumeClaim(**pvc_kwargs) as pvc:
        yield pvc


@pytest.fixture(scope="class")
def mlserver_pvc_downloaded_model_data(
    request: pytest.FixtureRequest,
    admin_client: DynamicClient,
    model_namespace: Namespace,
    mlserver_model_pvc: PersistentVolumeClaim,
    kserve_s3_secret: Secret,
    models_s3_bucket_name: str,
    models_s3_bucket_endpoint: str,
    models_s3_bucket_region: str,
) -> str:
    """Download MLServer model data from S3 bucket into the PVC.

    Args:
        request: Pytest request with parameters:
            - model-dir: Path in S3 bucket (e.g., "sklearn")
        admin_client: Kubernetes admin client
        model_namespace: Namespace for the download job
        mlserver_model_pvc: PVC to download into
        kserve_s3_secret: Secret containing S3 credentials in the model namespace
        models_s3_bucket_name: S3 bucket name
        models_s3_bucket_endpoint: S3 endpoint URL
        models_s3_bucket_region: S3 region

    Returns:
        str: Model path within the PVC (used in storage_uri)
    """
    return download_model_data(
        client=admin_client,
        model_namespace=model_namespace.name,
        credentials_secret_name=kserve_s3_secret.name,
        model_pvc_name=mlserver_model_pvc.name,
        bucket_name=models_s3_bucket_name,
        aws_endpoint_url=models_s3_bucket_endpoint,
        aws_default_region=models_s3_bucket_region,
        model_path=request.param["model-dir"],
        use_sub_path=True,
        restricted_scc_init=True,
    )


@pytest.fixture(scope="class")
def mlserver_pvc_inference_service(
    request: pytest.FixtureRequest,
    admin_client: DynamicClient,
    model_namespace: Namespace,
    mlserver_serving_runtime: ServingRuntime,
    mlserver_model_pvc: PersistentVolumeClaim,
    mlserver_pvc_downloaded_model_data: str,
    supported_accelerator_type: str | None,
) -> Generator[InferenceService, Any, Any]:
    """Create an MLServer InferenceService using PVC storage.

    Preserves the deployment shape this fixture had in ``pvc/conftest.py``:
    predictor resources and the bucket service account are opt-in via
    params, so the pvc suite keeps its original behavior.

    Args:
        request: Pytest request with parameters:
            - name: InferenceService name
            - deployment_mode: Deployment mode (default: STANDARD)
            - enable_external_route: Expose the ISVC through a route
            - resources: Optional predictor resource requests/limits; when
              unset no resources are set, unless gpu_count requires them
            - gpu_count: Optional GPU count (default: 0); when > 0 the
              resources default to PREDICT_RESOURCES plus the GPU allocation
            - attach_model_service_account: Attach the bucket service
              account to the predictor (default: False)
            - labels: Optional labels
            - model_env_variables: Optional model container env variables
            - wait: Wait for the ISVC to become ready
            - wait_for_predictor_pods: Wait for predictor pods
            - timeout: Optional timeout in seconds
            - min_replicas / min-replicas: Optional minimum replicas (both
              spellings accepted, min_replicas takes precedence)
        admin_client: Kubernetes dynamic client
        model_namespace: Namespace for the InferenceService
        mlserver_serving_runtime: MLServer runtime
        mlserver_model_pvc: PVC containing the model
        mlserver_pvc_downloaded_model_data: Model path within the PVC
        supported_accelerator_type: Accelerator type from CLI (e.g., 'nvidia')

    Yields:
        InferenceService: Created InferenceService resource
    """
    params = request.param
    deployment_mode = params.get("deployment_mode", KServeDeploymentType.STANDARD)
    storage_uri = f"pvc://{mlserver_model_pvc.name}/{mlserver_pvc_downloaded_model_data}"

    resources: dict[str, dict[str, str]] | None = None
    if params.get("resources"):
        resources = copy.deepcopy(cast(dict[str, dict[str, str]], params["resources"]))

    gpu_count = params.get("gpu_count", 0)
    if gpu_count > 0:
        resources = resources or copy.deepcopy(cast(dict[str, dict[str, str]], PREDICT_RESOURCES["resources"]))
        accelerator = (supported_accelerator_type or "").lower()
        identifier = MLSERVER_ACCELERATOR_IDENTIFIER.get(accelerator, Labels.Nvidia.NVIDIA_COM_GPU)
        resources["requests"][identifier] = gpu_count
        resources["limits"][identifier] = gpu_count

    isvc_kwargs: dict[str, Any] = {
        "client": admin_client,
        "name": params["name"],
        "namespace": model_namespace.name,
        "runtime": mlserver_serving_runtime.name,
        "storage_uri": storage_uri,
        "model_format": params.get(
            "model_format", mlserver_serving_runtime.instance.spec.supportedModelFormats[0].name
        ),
        "deployment_mode": deployment_mode,
        "external_route": params.get("enable_external_route", False),
        "wait": params.get("wait", True),
        "wait_for_predictor_pods": params.get("wait_for_predictor_pods", True),
    }

    if resources is not None:
        isvc_kwargs["resources"] = resources

    if params.get("attach_model_service_account", False):
        isvc_kwargs["model_service_account"] = request.getfixturevalue(argname="mlserver_model_service_account").name

    if params.get("labels"):
        isvc_kwargs["labels"] = copy.deepcopy(params["labels"])

    if params.get("model_env_variables"):
        isvc_kwargs["model_env_variables"] = copy.deepcopy(params["model_env_variables"])

    if timeout := params.get("timeout"):
        isvc_kwargs["timeout"] = timeout

    if (min_replicas := params.get("min_replicas", params.get("min-replicas"))) is not None:
        isvc_kwargs["min_replicas"] = min_replicas

    with create_isvc(**isvc_kwargs) as isvc:
        yield isvc


@pytest.fixture(scope="class")
def mlserver_model_car_inference_service(
    request: pytest.FixtureRequest,
    admin_client: DynamicClient,
    model_namespace: Namespace,
    mlserver_serving_runtime: ServingRuntime,
) -> Generator[InferenceService]:
    """
    Create InferenceService for MLServer model car (OCI image) testing.

    Args:
        request: Pytest fixture request with parameters.
        admin_client: Kubernetes dynamic client.
        model_namespace: Namespace for deployment.
        mlserver_serving_runtime: MLServer ServingRuntime instance.

    Yields:
        InferenceService: Configured ISVC using OCI storage.
    """
    params = request.param
    storage_uri = params.get("storage-uri")
    if not storage_uri:
        raise ValueError("storage-uri is required in params")

    deployment_mode = params.get("deployment_mode", KServeDeploymentType.STANDARD)
    model_format = params.get("model-format")
    if not model_format:
        raise ValueError("model-format is required in params")

    with create_isvc(
        client=admin_client,
        name=f"{model_format}-modelcar",
        namespace=model_namespace.name,
        runtime=mlserver_serving_runtime.name,
        storage_uri=storage_uri,
        model_format=model_format,
        deployment_mode=deployment_mode,
        external_route=params.get("enable_external_route", False),
        wait_for_predictor_pods=params.get("wait_for_predictor_pods", False),
        model_env_variables=params.get("model_env_variables"),
    ) as isvc:
        yield isvc


@pytest.fixture
def mlserver_response_snapshot(snapshot: Any) -> Any:
    """
    Provides a snapshot fixture configured to use JSONSnapshotExtension for MLServer responses.

    Args:
        snapshot (Any): The base snapshot fixture.

    Returns:
        Any: Snapshot fixture extended with JSONSnapshotExtension.
    """
    return snapshot.use_extension(extension_class=JSONSnapshotExtension)


@pytest.fixture
def mlserver_pod_resource(
    admin_client: DynamicClient,
    mlserver_inference_service: InferenceService,
) -> Pod:
    """
    Retrieves the first Kubernetes Pod associated with the given MLServer InferenceService.

    Args:
        admin_client (DynamicClient): Kubernetes dynamic client.
        mlserver_inference_service (InferenceService): The MLServer InferenceService resource.

    Returns:
        Pod: The first Pod found for the InferenceService.

    Raises:
        RuntimeError: If no pods are found for the specified InferenceService.
    """
    pods = get_pods_by_isvc_label(client=admin_client, isvc=mlserver_inference_service)
    if not pods:
        raise RuntimeError(f"No pods found for InferenceService {mlserver_inference_service.name}")
    return pods[0]
