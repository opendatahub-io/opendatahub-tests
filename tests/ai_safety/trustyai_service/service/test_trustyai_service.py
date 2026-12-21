import pytest
from kubernetes.dynamic import DynamicClient
from ocp_resources.custom_resource_definition import CustomResourceDefinition
from ocp_resources.deployment import Deployment
from ocp_resources.namespace import Namespace
from ocp_resources.trustyai_service import TrustyAIService
from timeout_sampler import retry

from tests.ai_safety.trustyai_service.constants import (
    DRIFT_BASE_DATA_PATH,
    TRUSTYAI_DB_MIGRATION_PATCH,
)
from tests.ai_safety.trustyai_service.trustyai_service_utils import (
    verify_upload_data_to_trustyai_service,
    TrustyAIServiceMetrics,
    verify_trustyai_service_metric_scheduling_request,
)
from tests.ai_safety.trustyai_service.utils import (
    validate_trustyai_service_db_conn_failure,
    validate_trustyai_service_images,
)
from tests.ai_safety.trustyai_service.service.utils import (
    wait_for_trustyai_db_migration_complete_log,
    patch_trustyai_service_cr,
)
from utilities.constants import MinIo, Timeout, TRUSTYAI_SERVICE_NAME


@pytest.mark.smoke
@pytest.mark.ai_safety
def test_trustyaiservice_crd_exists(
    admin_client: DynamicClient,
) -> None:
    """Verify TrustyAIService CRD exists on the cluster."""
    crd_name = "trustyaiservices.trustyai.opendatahub.io"

    crd_resource = CustomResourceDefinition(
        client=admin_client,
        name=crd_name,
        ensure_exists=True,
    )

    assert crd_resource.exists, f"CRD {crd_name} does not exist on the cluster"


@pytest.mark.parametrize(
    "model_namespace",
    [
        pytest.param(
            {"name": "test-trustyai-service-invalid-db-cert"},
        )
    ],
    indirect=True,
)
def test_trustyai_service_with_invalid_db_cert(
    admin_client,
    current_client_token,
    model_namespace: Namespace,
    trustyai_service_with_invalid_db_cert,
):
    """Test to make sure TrustyAIService pod fails when incorrect database TLS certificate is used."""
    validate_trustyai_service_db_conn_failure(
        client=admin_client,
        namespace=model_namespace,
        label_selector=f"app.kubernetes.io/instance={trustyai_service_with_invalid_db_cert.name}",
    )


@pytest.mark.parametrize(
    "model_namespace, trustyai_service",
    [
        pytest.param(
            {"name": "test-validate-trustyai-service-images"},
            {"storage": "pvc"},
        )
    ],
    indirect=True,
)
@pytest.mark.tier1
def test_validate_trustyai_service_image(
    admin_client,
    model_namespace: Namespace,
    related_images_refs: set[str],
    trustyai_service: TrustyAIService,
    trustyai_operator_configmap,
):
    return validate_trustyai_service_images(
        client=admin_client,
        related_images_refs=related_images_refs,
        model_namespace=model_namespace,
        label_selector=f"app.kubernetes.io/instance={trustyai_service.name}",
        trustyai_operator_configmap=trustyai_operator_configmap,
    )


@pytest.mark.parametrize(
    "model_namespace, minio_pod, minio_data_connection, trustyai_service",
    [
        pytest.param(
            {"name": "test-trustyai-db-migration"},
            MinIo.PodConfig.MODEL_MESH_MINIO_CONFIG,
            {"bucket": MinIo.Buckets.MODELMESH_EXAMPLE_MODELS},
            {"storage": "pvc"},
        )
    ],
    indirect=True,
)
@pytest.mark.usefixtures("minio_pod")
@pytest.mark.rawdeployment
def test_trustyai_service_db_migration(
    admin_client,
    current_client_token,
    mariadb,
    trustyai_db_ca_secret,
    trustyai_service,
    gaussian_credit_model,
) -> None:
    """Verify if TrustyAI DB Migration works as expected.
    This test initializes TrustyAI Service with PVC Storage at first with a database on standby but the service is not
    configured to use it.
    Data is uploaded to the PVC, then the TrustyAI CR is patched to trigger a migration from PVC to DB storage.
    config.
    Then waits for the migration success entry in the container logs and patches the service again to remove PVC config.
    Finally, a metric is scheduled and checked if the service works as expected post migration.

    Args:
        admin_client: DynamicClient
        current_client_token: RedactedString
        mariadb: MariaDB
        trustyai_db_ca_secret: None
        trustyai_service: TrustyAIService
        gaussian_credit_model: Generator[InferenceService, Any, Any]

    Returns:
        None
    """
    verify_upload_data_to_trustyai_service(
        client=admin_client,
        trustyai_service=trustyai_service,
        token=current_client_token,
        data_path=f"{DRIFT_BASE_DATA_PATH}/training_data.json",
    )

    trustyai_db_migration_patched_service = patch_trustyai_service_cr(
        trustyai_service=trustyai_service, patches=TRUSTYAI_DB_MIGRATION_PATCH
    )

    wait_for_trustyai_db_migration_complete_log(
        client=admin_client,
        trustyai_service=trustyai_db_migration_patched_service,
    )

    trustyai_deployment = Deployment(
        client=admin_client,
        name=TRUSTYAI_SERVICE_NAME,
        namespace=trustyai_db_migration_patched_service.namespace,
    )
    trustyai_deployment.wait_for_replicas(timeout=Timeout.TIMEOUT_10MIN)

    @retry(wait_timeout=60, sleep=5)
    def _wait_for_route_ready():
        from tests.ai_safety.trustyai_service.trustyai_service_utils import TrustyAIServiceClient

        tas_client = TrustyAIServiceClient(
            token=current_client_token,
            service=trustyai_db_migration_patched_service,
            client=admin_client,
        )
        response = tas_client.get_model_metadata()
        assert response.headers.get("content-type", "").startswith("application/json"), (
            f"Route not ready, got content-type: {response.headers.get('content-type')}"
        )
        return True

    _wait_for_route_ready()

    verify_trustyai_service_metric_scheduling_request(
        client=admin_client,
        trustyai_service=trustyai_db_migration_patched_service,
        token=current_client_token,
        metric_name=TrustyAIServiceMetrics.Drift.MEANSHIFT,
        json_data={
            "modelId": gaussian_credit_model.name,
            "referenceTag": "TRAINING",
        },
    )
