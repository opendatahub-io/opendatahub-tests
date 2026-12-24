import pytest
import structlog
from kubernetes.dynamic import DynamicClient
from ocp_resources.inference_service import InferenceService
from ocp_resources.namespace import Namespace

from tests.model_serving.model_server.upgrade.utils import (
    capture_isvc_baseline,
    get_upgrade_isvc_inference_config,
    get_upgrade_modelcar_storage_uri,
    load_resource_baseline,
    save_baseline_to_configmap,
    verify_inference_generation,
    verify_isvc_pods_not_restarted_against_baseline,
    verify_model_status_loaded,
    verify_serving_runtime_generation,
    verify_storage_uri_unchanged,
    verify_upgrade_baseline_exists,
)
from tests.model_serving.model_server.utils import verify_inference_response
from utilities.constants import Protocols
from utilities.inference_utils import Inference

pytestmark = pytest.mark.rawdeployment

LOGGER = structlog.get_logger(name=__name__)
MODEL_CAR_UPGRADE_NAMESPACE = "upgrade-model-car"


@pytest.mark.pre_upgrade
@pytest.mark.parametrize("model_server_upgrade_namespace", [MODEL_CAR_UPGRADE_NAMESPACE], indirect=True)
class TestPreUpgradeModelCarServer:
    """Pre-upgrade tests for Model Car (OCI image) based model serving."""

    @pytest.mark.dependency(name="model_car_exists")
    def test_model_car_pre_upgrade_exists(self, model_car_inference_service_fixture):
        """Verify Model Car InferenceService exists before upgrade"""
        assert model_car_inference_service_fixture.exists, (
            f"InferenceService {model_car_inference_service_fixture.name} does not exist"
        )

    @pytest.mark.dependency(depends=["model_car_exists"])
    def test_model_car_pre_upgrade_model_loaded(self, model_car_inference_service_fixture):
        """Verify Model Car model is in Loaded state before upgrade"""
        verify_model_status_loaded(isvc=model_car_inference_service_fixture)

    @pytest.mark.dependency(depends=["model_car_exists"])
    def test_model_car_pre_upgrade_inference(self, model_car_inference_service_fixture):
        """Verify Model Car inference before upgrade"""
        verify_inference_response(
            inference_service=model_car_inference_service_fixture,
            inference_config=get_upgrade_isvc_inference_config(inference_service=model_car_inference_service_fixture),
            inference_type=Inference.INFER,
            protocol=Protocols.HTTPS,
            use_default_query=True,
        )

    @pytest.mark.dependency(depends=["model_car_exists"])
    def test_save_model_car_baseline(
        self, admin_client: DynamicClient, model_car_inference_service_fixture: InferenceService
    ) -> None:
        """Save the Model Car deployment baseline for post-upgrade comparison."""
        baseline = capture_isvc_baseline(client=admin_client, isvc=model_car_inference_service_fixture)
        cm = save_baseline_to_configmap(
            client=admin_client,
            namespace=model_car_inference_service_fixture.namespace,
            baselines={model_car_inference_service_fixture.name: baseline},
        )
        assert cm.exists, f"Baseline ConfigMap '{cm.name}' not created in namespace '{cm.namespace}'"
        LOGGER.info(event=f"[PRE-UPGRADE] Baseline saved for '{model_car_inference_service_fixture.name}'", cm=cm.name)


@pytest.mark.post_upgrade
@pytest.mark.parametrize("model_server_upgrade_namespace", [MODEL_CAR_UPGRADE_NAMESPACE], indirect=True)
class TestPostUpgradeModelCarServer:
    """Post-upgrade tests for Model Car (OCI image) based model serving."""

    def test_baseline_exists_post_upgrade(
        self, admin_client: DynamicClient, model_server_upgrade_namespace: Namespace
    ) -> None:
        """Verify the Model Car baseline ConfigMap survived the upgrade."""
        verify_upgrade_baseline_exists(client=admin_client, namespace=model_server_upgrade_namespace.name)

    @pytest.mark.dependency(name="model_car_isvc_exists")
    def test_model_car_post_upgrade_exists(self, model_car_inference_service_fixture):
        """Verify Model Car InferenceService exists after upgrade"""
        assert model_car_inference_service_fixture.exists, (
            f"InferenceService {model_car_inference_service_fixture.name} does not exist after upgrade"
        )

    @pytest.mark.dependency(depends=["model_car_isvc_exists"])
    def test_model_car_post_upgrade_model_loaded(self, model_car_inference_service_fixture):
        """Verify Model Car model status remains Loaded after upgrade"""
        verify_model_status_loaded(isvc=model_car_inference_service_fixture)

    @pytest.mark.dependency(depends=["model_car_isvc_exists"])
    def test_model_car_post_upgrade_not_modified(
        self, admin_client: DynamicClient, model_car_inference_service_fixture
    ):
        """Verify Model Car InferenceService is not modified during upgrade"""
        baseline = load_resource_baseline(
            client=admin_client,
            namespace=model_car_inference_service_fixture.namespace,
            resource_name=model_car_inference_service_fixture.name,
        )
        verify_inference_generation(
            isvc=model_car_inference_service_fixture,
            expected_generation=baseline["isvc_observed_generation"],
        )

    @pytest.mark.dependency(depends=["model_car_isvc_exists"])
    def test_model_car_post_upgrade_runtime_not_modified(
        self, admin_client: DynamicClient, model_car_inference_service_fixture
    ):
        """Verify ServingRuntime is not modified during upgrade"""
        baseline = load_resource_baseline(
            client=admin_client,
            namespace=model_car_inference_service_fixture.namespace,
            resource_name=model_car_inference_service_fixture.name,
        )
        verify_serving_runtime_generation(
            isvc=model_car_inference_service_fixture,
            expected_generation=baseline["runtime_generation"],
        )

    @pytest.mark.dependency(depends=["model_car_isvc_exists"])
    def test_model_car_post_upgrade_storage_uri_unchanged(self, model_car_inference_service_fixture):
        """Verify OCI storage URI is unchanged after upgrade"""
        verify_storage_uri_unchanged(
            isvc=model_car_inference_service_fixture,
            expected_uri=get_upgrade_modelcar_storage_uri(inference_service=model_car_inference_service_fixture),
        )

    @pytest.mark.dependency(depends=["model_car_isvc_exists"])
    def test_model_car_post_upgrade_pods_not_restarted(
        self,
        admin_client: DynamicClient,
        model_car_inference_service_fixture,
    ):
        """Verify Model Car pods have not restarted beyond pre-upgrade baseline"""
        baseline = load_resource_baseline(
            client=admin_client,
            namespace=model_car_inference_service_fixture.namespace,
            resource_name=model_car_inference_service_fixture.name,
        )
        verify_isvc_pods_not_restarted_against_baseline(
            client=admin_client,
            isvc=model_car_inference_service_fixture,
            baseline_restart_counts=baseline["pod_restart_counts"],
        )

    @pytest.mark.dependency(depends=["model_car_isvc_exists"])
    def test_model_car_post_upgrade_inference(self, model_car_inference_service_fixture):
        """Verify Model Car inference after upgrade"""
        verify_inference_response(
            inference_service=model_car_inference_service_fixture,
            inference_config=get_upgrade_isvc_inference_config(inference_service=model_car_inference_service_fixture),
            inference_type=Inference.INFER,
            protocol=Protocols.HTTPS,
            use_default_query=True,
        )
