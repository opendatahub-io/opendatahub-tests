from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import pytest
from _pytest.fixtures import FixtureRequest
from kubernetes.dynamic import DynamicClient
from ocp_resources.namespace import Namespace
from ocp_resources.resource import get_client
from ocp_resources.secret import Secret

from tests.model_serving.model_server.utils import is_arm64_cluster, is_power_cluster

# Directories or files (relative to the repo root) that cannot run on Power (ppc64le) clusters.
# Add an entry here to skip more tests on Power.
POWER_UNSUPPORTED_PATHS: tuple[str, ...] = (
    "tests/model_serving/model_runtime/openvino",
    "tests/model_serving/model_runtime/mlserver/gpu",
)


def _power_cluster_detected() -> bool:
    """Return True when the cluster workers are Power (ppc64le); False if the cluster is unreachable."""
    try:
        return is_power_cluster(client=get_client())
    except Exception:  # noqa: BLE001
        return False


def pytest_collection_modifyitems(items: list[pytest.Item], config: pytest.Config) -> None:
    """Skip tests under ``POWER_UNSUPPORTED_PATHS`` when the cluster workers are Power (ppc64le)."""
    if config.option.collectonly or config.option.setupplan:
        return

    unsupported_paths = [config.rootpath / relative_path for relative_path in POWER_UNSUPPORTED_PATHS]
    matching_items = [item for item in items if any(item.path.is_relative_to(path) for path in unsupported_paths)]
    if not matching_items or not _power_cluster_detected():
        return

    skip_marker = pytest.mark.skip(reason="ppc64le cluster detected; test runtime is not supported on Power")
    for item in matching_items:
        item.add_marker(marker=skip_marker)


@pytest.fixture(scope="session")
def skip_if_arm64_cluster_detected(admin_client: DynamicClient) -> None:
    """
    Skip tests whose runtime images are not built for arm64 clusters.

    Detects the worker node architecture of the cluster under test and skips
    when every worker node reports ``arm64``. Runtimes such as vLLM CPU and
    OpenVINO Model Server publish amd64-only images, so tests deploying them
    cannot run on arm clusters.

    Args:
        admin_client (DynamicClient): Kubernetes dynamic client.
    """
    if is_arm64_cluster(client=admin_client):
        pytest.skip(reason="arm64 cluster detected; test runtime is not supported on arm")


@pytest.fixture(scope="session")
def root_dir(pytestconfig: pytest.Config) -> Any:
    """
    Provides the root directory path of the pytest project for the entire test session.

    Args:
        pytestconfig (pytest.Config): The pytest configuration object.

    Returns:
        Any: The root path of the pytest project.
    """
    return pytestconfig.rootpath


@pytest.fixture(scope="class")
def protocol(request: FixtureRequest) -> str:
    """
    Provides the protocol type parameter for the test class.

    Args:
        request (pytest.FixtureRequest): The pytest fixture request object.

    Returns:
        str: The protocol type specified in the test parameter.
    """
    return request.param["protocol_type"]


@pytest.fixture(scope="session")
def s3_models_storage_uri(request: FixtureRequest, models_s3_bucket_name: str) -> str:
    """
    Build S3 model URI from fixture params.

    Supports:
    - relative model paths via ``model-dir`` + default/global bucket
    - optional per-test bucket override via ``bucket-name``
    - fully-qualified S3 URIs in ``model-dir`` (e.g. ``s3://bucket/prefix``)
    """
    model_dir = request.param["model-dir"].strip()

    if model_dir.startswith("s3://"):
        return f"{model_dir.rstrip('/')}/"

    bucket_name = request.param.get("bucket-name", models_s3_bucket_name).strip()
    normalized_model_dir = model_dir.strip("/")
    return f"s3://{bucket_name}/{normalized_model_dir}/"


@pytest.fixture(scope="class")
def kserve_s3_secret(
    admin_client: DynamicClient,
    model_namespace: Namespace,
    aws_access_key_id: str,
    aws_secret_access_key: str,
    models_s3_bucket_region: str,
    models_s3_bucket_endpoint: str,
) -> Secret:
    """
    Creates and yields a Kubernetes Secret configured for S3 access in KServe.

    Args:
        admin_client (DynamicClient): Kubernetes dynamic client.
        model_namespace (Namespace): Namespace where the secret will be created.
        aws_access_key_id (str): AWS access key ID.
        aws_secret_access_key (str): AWS secret access key.
        models_s3_bucket_region (str): AWS S3 bucket region.
        models_s3_bucket_endpoint (str): AWS S3 bucket endpoint URL.

    Yields:
        Secret: A Kubernetes Secret configured with the provided AWS credentials and S3 endpoint.
    """
    with kserve_s3_endpoint_secret(
        admin_client=admin_client,
        name="models-bucket-secret",
        namespace=model_namespace.name,
        aws_access_key=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        aws_s3_region=models_s3_bucket_region,
        aws_s3_endpoint=models_s3_bucket_endpoint,
    ) as secret:
        yield secret


@contextmanager
def kserve_s3_endpoint_secret(
    admin_client: DynamicClient,
    name: str,
    namespace: str,
    aws_access_key: str,
    aws_secret_access_key: str,
    aws_s3_endpoint: str,
    aws_s3_region: str,
) -> Generator[Secret, Any, Any]:
    """
    Context manager that creates a temporary Kubernetes Secret for KServe
    to access an S3-compatible storage endpoint.

    Args:
        admin_client (DynamicClient): Kubernetes dynamic client for resource operations.
        name (str): Name of the Secret resource.
        namespace (str): Kubernetes namespace in which to create the Secret.
        aws_access_key (str): AWS access key ID for authentication.
        aws_secret_access_key (str): AWS secret access key for authentication.
        aws_s3_endpoint (str): S3 endpoint URL (e.g., https://s3.example.com).
        aws_s3_region (str): AWS region for the S3 service.

    Yields:
        Secret: The created Kubernetes Secret object within the context.
    """
    with Secret(
        client=admin_client,
        name=name,
        namespace=namespace,
        annotations={
            "serving.kserve.io/s3-endpoint": (aws_s3_endpoint.replace("https://", "").replace("http://", "")),
            "serving.kserve.io/s3-region": aws_s3_region,
            "serving.kserve.io/s3-useanoncredential": "false",
            "serving.kserve.io/s3-verifyssl": "0",
            "serving.kserve.io/s3-usehttps": "1",
        },
        string_data={
            "AWS_ACCESS_KEY_ID": aws_access_key,
            "AWS_SECRET_ACCESS_KEY": aws_secret_access_key,
        },
        wait_for_resource=True,
    ) as secret:
        yield secret
