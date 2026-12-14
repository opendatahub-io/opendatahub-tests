import pytest
import structlog
from kubernetes.dynamic import DynamicClient
from ocp_resources.inference_service import InferenceService
from ocp_resources.namespace import Namespace

from tests.model_serving.model_server.upgrade.utils import (
    capture_isvc_baseline,
    load_resource_baseline,
    save_baseline_to_configmap,
    verify_inference_generation,
    verify_isvc_pods_not_restarted_against_baseline,
    verify_upgrade_baseline_exists,
)
from tests.model_serving.model_server.utils import (
    skip_test,
    verify_inference_response,
    wait_for_isvc_agent_sidecar,
)
from utilities.constants import Protocols
from utilities.inference_utils import Inference
from utilities.manifests.openvino import OPENVINO_KSERVE_INFERENCE_CONFIG

LOGGER = structlog.get_logger(name=__name__)
LOGGING_UPGRADE_NAMESPACE = "upgrade-inference-logging"

pytestmark = [
    pytest.mark.rawdeployment,
    pytest.mark.usefixtures("valid_aws_config"),
    pytest.mark.parametrize("model_server_upgrade_namespace", [LOGGING_UPGRADE_NAMESPACE], indirect=True),
]


@pytest.mark.pre_upgrade
class TestPreUpgradeInferenceLogging:
    """Validate a logging-enabled raw deployment ISVC before an operator upgrade.

    Steps:
        1. Deploy a raw-deployment ISVC with inference logging enabled
           (spec.predictor.logger, the same mechanism TrustyAI uses).
        2. Verify the kserve-agent sidecar is injected into the predictor pod.
        3. Send an inference request via the internal HTTP route and verify a
           successful response.
        4. Capture baseline values (generation, restart counts) to ConfigMap.
    """

    @pytest.mark.dependency(name="logging_isvc_pre_exists")
    def test_pre_upgrade_logging_isvc_exists(self, logging_inference_service_fixture: InferenceService) -> None:
        """Verify the logging-enabled InferenceService exists before upgrade."""
        assert logging_inference_service_fixture.exists, (
            f"InferenceService '{logging_inference_service_fixture.name}' not found"
        )

    @pytest.mark.dependency(depends=["logging_isvc_pre_exists"])
    def test_pre_upgrade_logging_isvc_agent_sidecar(
        self,
        admin_client: DynamicClient,
        logging_inference_service_fixture: InferenceService,
    ) -> None:
        """Verify the kserve-agent sidecar runs in the predictor pod before upgrade"""
        wait_for_isvc_agent_sidecar(client=admin_client, isvc=logging_inference_service_fixture)

    @pytest.mark.dependency(depends=["logging_isvc_pre_exists"])
    def test_pre_upgrade_logging_isvc_inference(
        self,
        logging_inference_service_fixture: InferenceService,
    ) -> None:
        """Test inference on the logging-enabled ISVC before upgrade"""
        verify_inference_response(
            inference_service=logging_inference_service_fixture,
            inference_config=OPENVINO_KSERVE_INFERENCE_CONFIG,
            inference_type=Inference.INFER,
            protocol=Protocols.HTTP,
            use_default_query=True,
        )

    @pytest.mark.dependency(depends=["logging_isvc_pre_exists"])
    def test_save_logging_baseline(
        self, admin_client: DynamicClient, logging_inference_service_fixture: InferenceService
    ) -> None:
        """Save the logging-enabled service baseline for post-upgrade comparison."""
        isvc = logging_inference_service_fixture
        baseline = capture_isvc_baseline(client=admin_client, isvc=isvc)
        cm = save_baseline_to_configmap(client=admin_client, namespace=isvc.namespace, baselines={isvc.name: baseline})
        assert cm.exists, f"Baseline ConfigMap '{cm.name}' not created in namespace '{cm.namespace}'"
        LOGGER.info(event=f"[PRE-UPGRADE] Baseline saved for '{isvc.name}'", cm=cm.name)


@pytest.mark.post_upgrade
class TestPostUpgradeInferenceLogging:
    """Validate a logging-enabled raw deployment ISVC survives an operator upgrade without a rollout.

    The upgrade ships a new kserve-agent configuration (image/resources in the
    inferenceservice-config ConfigMap). The agent sidecar is injected into pods
    at creation time by the pod mutator webhook and is not part of the Deployment
    pod template, so existing model pods must not be restarted (RHOAIENG-60588).

    Steps:
        1. Verify the ISVC still exists after the upgrade.
        2. Verify the ISVC was not modified during the upgrade.
        3. Verify pods have not restarted beyond the pre-upgrade baseline.
        4. Verify the kserve-agent sidecar is still present in the predictor pod.
        5. Send an inference request via the internal HTTP route and verify a
           successful response.
    """

    @pytest.fixture(scope="class", autouse=True)
    def skip_if_scenario_not_created(self, model_server_upgrade_namespace: Namespace) -> None:
        """Skip when pre-upgrade did not create this scenario.

        3.6 branch only: RHOAI 3.5 has no inference-logging upgrade scenario, so on 3.5 -> 3.6
        upgrades its namespace never exists. Do not copy this skip to main, where the scenario
        always runs, or to branches whose upgrade sources all create it.
        """
        if not model_server_upgrade_namespace.exists:
            skip_test(
                reason=f"Namespace '{model_server_upgrade_namespace.name}' not found: the upgrade source "
                "has no inference-logging scenario (RHOAI 3.5)."
            )

    def test_baseline_exists_post_upgrade(
        self, admin_client: DynamicClient, model_server_upgrade_namespace: Namespace
    ) -> None:
        """Verify the inference-logging baseline ConfigMap survived the upgrade."""
        verify_upgrade_baseline_exists(client=admin_client, namespace=model_server_upgrade_namespace.name)

    @pytest.mark.dependency(name="logging_isvc_exists")
    def test_post_upgrade_logging_isvc_exists(
        self,
        logging_inference_service_fixture: InferenceService,
    ) -> None:
        """Test that the logging-enabled ISVC exists after upgrade"""
        assert logging_inference_service_fixture.exists

    @pytest.mark.dependency(depends=["logging_isvc_exists"])
    def test_post_upgrade_logging_isvc_not_modified(
        self,
        admin_client: DynamicClient,
        logging_inference_service_fixture: InferenceService,
    ) -> None:
        """Test that the logging-enabled ISVC is not modified in upgrade"""
        baseline = load_resource_baseline(
            client=admin_client,
            namespace=logging_inference_service_fixture.namespace,
            resource_name=logging_inference_service_fixture.name,
        )
        verify_inference_generation(
            isvc=logging_inference_service_fixture,
            expected_generation=baseline["isvc_observed_generation"],
        )

    @pytest.mark.dependency(depends=["logging_isvc_exists"])
    def test_post_upgrade_logging_pods_not_restarted(
        self,
        admin_client: DynamicClient,
        logging_inference_service_fixture: InferenceService,
    ) -> None:
        """Verify pods of the logging-enabled ISVC have not restarted beyond pre-upgrade baseline"""
        baseline = load_resource_baseline(
            client=admin_client,
            namespace=logging_inference_service_fixture.namespace,
            resource_name=logging_inference_service_fixture.name,
        )
        verify_isvc_pods_not_restarted_against_baseline(
            client=admin_client,
            isvc=logging_inference_service_fixture,
            baseline_restart_counts=baseline["pod_restart_counts"],
        )

    @pytest.mark.dependency(depends=["logging_isvc_exists"])
    def test_post_upgrade_logging_agent_sidecar_present(
        self,
        admin_client: DynamicClient,
        logging_inference_service_fixture: InferenceService,
    ) -> None:
        """Verify the kserve-agent sidecar is still present in the predictor pod after upgrade"""
        wait_for_isvc_agent_sidecar(client=admin_client, isvc=logging_inference_service_fixture)

    @pytest.mark.dependency(depends=["logging_isvc_exists"])
    def test_post_upgrade_logging_isvc_inference(
        self,
        logging_inference_service_fixture: InferenceService,
    ) -> None:
        """Test inference on the logging-enabled ISVC after upgrade"""
        verify_inference_response(
            inference_service=logging_inference_service_fixture,
            inference_config=OPENVINO_KSERVE_INFERENCE_CONFIG,
            inference_type=Inference.INFER,
            protocol=Protocols.HTTP,
            use_default_query=True,
        )
