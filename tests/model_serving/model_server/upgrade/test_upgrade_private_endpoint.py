import pytest
import structlog
from kubernetes.dynamic import DynamicClient
from ocp_resources.inference_service import InferenceService
from ocp_resources.namespace import Namespace

from tests.model_serving.model_server.upgrade.utils import (
    capture_isvc_baseline,
    get_upgrade_isvc_inference_config,
    load_resource_baseline,
    save_baseline_to_configmap,
    verify_inference_generation,
    verify_isvc_internal_access,
    verify_isvc_pods_not_restarted_against_baseline,
    verify_no_external_route,
    verify_private_endpoint_url,
    verify_serving_runtime_generation,
    verify_upgrade_baseline_exists,
)
from tests.model_serving.model_server.utils import verify_inference_response
from utilities.constants import Protocols
from utilities.inference_utils import Inference

pytestmark = [pytest.mark.rawdeployment, pytest.mark.usefixtures("valid_aws_config")]

LOGGER = structlog.get_logger(name=__name__)
PRIVATE_ENDPOINT_UPGRADE_NAMESPACE = "upgrade-pvt-ep"


@pytest.mark.pre_upgrade
@pytest.mark.parametrize("model_server_upgrade_namespace", [PRIVATE_ENDPOINT_UPGRADE_NAMESPACE], indirect=True)
class TestPreUpgradePrivateEndpoint:
    """Pre-upgrade tests for private endpoint (internal-only) model serving."""

    @pytest.mark.dependency(name="private_endpoint_isvc_created")
    def test_private_endpoint_pre_upgrade_exists(self, private_endpoint_inference_service_fixture):
        """Verify private endpoint InferenceService exists before upgrade"""
        assert private_endpoint_inference_service_fixture.exists, (
            f"InferenceService {private_endpoint_inference_service_fixture.name} does not exist"
        )

    @pytest.mark.dependency(depends=["private_endpoint_isvc_created"])
    def test_private_endpoint_pre_upgrade_internal_url(self, private_endpoint_inference_service_fixture):
        """Verify InferenceService has internal cluster URL format before upgrade"""
        verify_private_endpoint_url(isvc=private_endpoint_inference_service_fixture)

    @pytest.mark.dependency(depends=["private_endpoint_isvc_created"])
    def test_private_endpoint_pre_upgrade_no_external_route(
        self,
        admin_client,
        private_endpoint_inference_service_fixture,
    ):
        """Verify no external Route exists for private InferenceService before upgrade"""
        verify_no_external_route(client=admin_client, isvc=private_endpoint_inference_service_fixture)

    @pytest.mark.dependency(depends=["private_endpoint_isvc_created"])
    def test_private_endpoint_pre_upgrade_inference(self, private_endpoint_inference_service_fixture):
        """Verify internal model inference before upgrade"""
        verify_inference_response(
            inference_service=private_endpoint_inference_service_fixture,
            inference_config=get_upgrade_isvc_inference_config(
                inference_service=private_endpoint_inference_service_fixture
            ),
            inference_type=Inference.INFER,
            protocol=Protocols.HTTP,
            use_default_query=True,
        )

    @pytest.mark.dependency(depends=["private_endpoint_isvc_created"])
    def test_save_private_endpoint_baseline(
        self,
        admin_client: DynamicClient,
        private_endpoint_inference_service_fixture: InferenceService,
    ) -> None:
        """Capture baseline for private endpoint ISVC and save to ConfigMap."""
        baseline = capture_isvc_baseline(client=admin_client, isvc=private_endpoint_inference_service_fixture)
        cm = save_baseline_to_configmap(
            client=admin_client,
            namespace=private_endpoint_inference_service_fixture.namespace,
            baselines={private_endpoint_inference_service_fixture.name: baseline},
        )
        assert cm.exists, f"Baseline ConfigMap '{cm.name}' not created in namespace '{cm.namespace}'"
        LOGGER.info(
            event=f"[PRE-UPGRADE] Baseline saved for '{private_endpoint_inference_service_fixture.name}'", cm=cm.name
        )


@pytest.mark.post_upgrade
@pytest.mark.parametrize("model_server_upgrade_namespace", [PRIVATE_ENDPOINT_UPGRADE_NAMESPACE], indirect=True)
class TestPostUpgradePrivateEndpoint:
    """Post-upgrade tests for private endpoint (internal-only) model serving."""

    def test_baseline_exists_post_upgrade(
        self, admin_client: DynamicClient, model_server_upgrade_namespace: Namespace
    ) -> None:
        """Verify the private endpoint baseline ConfigMap survived the upgrade."""
        verify_upgrade_baseline_exists(client=admin_client, namespace=model_server_upgrade_namespace.name)

    @pytest.mark.dependency(name="private_endpoint_post_exists")
    def test_private_endpoint_post_upgrade_exists(self, private_endpoint_inference_service_fixture):
        """Verify private endpoint InferenceService exists after upgrade"""
        assert private_endpoint_inference_service_fixture.exists, (
            f"InferenceService {private_endpoint_inference_service_fixture.name} does not exist after upgrade"
        )

    @pytest.mark.dependency(depends=["private_endpoint_post_exists"])
    def test_private_endpoint_post_upgrade_internal_url_preserved(self, private_endpoint_inference_service_fixture):
        """Verify internal cluster URL format is preserved after upgrade"""
        verify_private_endpoint_url(isvc=private_endpoint_inference_service_fixture)

    @pytest.mark.dependency(depends=["private_endpoint_post_exists"])
    def test_private_endpoint_post_upgrade_still_no_external_route(
        self,
        admin_client,
        private_endpoint_inference_service_fixture,
    ):
        """Verify no external Route was accidentally created during upgrade"""
        verify_no_external_route(client=admin_client, isvc=private_endpoint_inference_service_fixture)

    @pytest.mark.dependency(depends=["private_endpoint_post_exists"])
    def test_private_endpoint_post_upgrade_not_modified(
        self, admin_client: DynamicClient, private_endpoint_inference_service_fixture
    ):
        """Verify InferenceService is not modified during upgrade"""
        baseline = load_resource_baseline(
            client=admin_client,
            namespace=private_endpoint_inference_service_fixture.namespace,
            resource_name=private_endpoint_inference_service_fixture.name,
        )
        verify_inference_generation(
            isvc=private_endpoint_inference_service_fixture,
            expected_generation=baseline["isvc_observed_generation"],
        )

    @pytest.mark.dependency(depends=["private_endpoint_post_exists"])
    def test_private_endpoint_post_upgrade_runtime_not_modified(
        self, admin_client: DynamicClient, private_endpoint_inference_service_fixture
    ):
        """Verify ServingRuntime is not modified during upgrade"""
        baseline = load_resource_baseline(
            client=admin_client,
            namespace=private_endpoint_inference_service_fixture.namespace,
            resource_name=private_endpoint_inference_service_fixture.name,
        )
        verify_serving_runtime_generation(
            isvc=private_endpoint_inference_service_fixture,
            expected_generation=baseline["runtime_generation"],
        )

    @pytest.mark.dependency(depends=["private_endpoint_post_exists"])
    def test_private_endpoint_post_upgrade_inference(self, private_endpoint_inference_service_fixture):
        """Verify internal model inference after upgrade"""
        verify_inference_response(
            inference_service=private_endpoint_inference_service_fixture,
            inference_config=get_upgrade_isvc_inference_config(
                inference_service=private_endpoint_inference_service_fixture
            ),
            inference_type=Inference.INFER,
            protocol=Protocols.HTTP,
            use_default_query=True,
        )

    @pytest.mark.dependency(depends=["private_endpoint_post_exists"])
    def test_private_endpoint_post_upgrade_internal_url_accessible(self, private_endpoint_inference_service_fixture):
        """Verify internal URL is accessible and properly formatted after upgrade"""
        internal_url = verify_isvc_internal_access(isvc=private_endpoint_inference_service_fixture)
        assert "svc.cluster.local" in internal_url, (
            f"Internal URL '{internal_url}' does not contain 'svc.cluster.local'"
        )

    @pytest.mark.dependency(depends=["private_endpoint_post_exists"])
    def test_private_endpoint_post_upgrade_pods_not_restarted(
        self,
        admin_client: DynamicClient,
        private_endpoint_inference_service_fixture,
    ):
        """Verify InferenceService pods have not restarted beyond pre-upgrade baseline"""
        baseline = load_resource_baseline(
            client=admin_client,
            namespace=private_endpoint_inference_service_fixture.namespace,
            resource_name=private_endpoint_inference_service_fixture.name,
        )
        verify_isvc_pods_not_restarted_against_baseline(
            client=admin_client,
            isvc=private_endpoint_inference_service_fixture,
            baseline_restart_counts=baseline["pod_restart_counts"],
        )
