import pytest
import structlog
from kubernetes.dynamic import DynamicClient
from ocp_resources.inference_service import InferenceService
from ocp_resources.namespace import Namespace
from ocp_resources.service_account import ServiceAccount

from tests.model_serving.model_server.upgrade.utils import (
    capture_isvc_baseline,
    get_upgrade_isvc_inference_config,
    load_resource_baseline,
    save_baseline_to_configmap,
    verify_auth_enabled,
    verify_inference_generation,
    verify_isvc_pods_not_restarted_against_baseline,
    verify_serving_runtime_generation,
    verify_upgrade_baseline_exists,
)
from tests.model_serving.model_server.utils import verify_inference_response
from utilities.constants import Protocols
from utilities.inference_utils import Inference, UserInference
from utilities.infra import create_inference_token
from utilities.logger import RedactedString

LOGGER = structlog.get_logger(name=__name__)
AUTH_UPGRADE_NAMESPACE = "upgrade-auth-model-server"

pytestmark = [pytest.mark.rawdeployment, pytest.mark.usefixtures("valid_aws_config")]


@pytest.mark.pre_upgrade
@pytest.mark.parametrize("model_server_upgrade_namespace", [AUTH_UPGRADE_NAMESPACE], indirect=True)
class TestPreUpgradeAuthModelServer:
    """Pre-upgrade tests for authentication-enabled model serving."""

    @pytest.mark.dependency(name="auth_pre_exists")
    def test_auth_exists(self, auth_inference_service_fixture):
        """Verify authenticated InferenceService exists before upgrade"""
        assert auth_inference_service_fixture.exists, (
            f"InferenceService {auth_inference_service_fixture.name} does not exist"
        )
        LOGGER.info(event=f"[PRE-UPGRADE] PASS: InferenceService '{auth_inference_service_fixture.name}' exists")

    @pytest.mark.dependency(depends=["auth_pre_exists"])
    def test_auth_inference(
        self,
        auth_inference_service_fixture,
        auth_inference_token_fixture,
    ):
        """Verify authenticated model inference before upgrade"""
        verify_inference_response(
            inference_service=auth_inference_service_fixture,
            inference_config=get_upgrade_isvc_inference_config(inference_service=auth_inference_service_fixture),
            inference_type=Inference.INFER,
            protocol=Protocols.HTTPS,
            use_default_query=True,
            token=auth_inference_token_fixture,
        )

    @pytest.mark.dependency(depends=["auth_pre_exists"])
    def test_auth_enabled_pre_upgrade(self, auth_inference_service_fixture: InferenceService) -> None:
        """Verify authentication is enabled before upgrade."""
        verify_auth_enabled(isvc=auth_inference_service_fixture)

    @pytest.mark.dependency(depends=["auth_pre_exists"])
    def test_save_auth_baseline(
        self,
        admin_client: DynamicClient,
        auth_inference_service_fixture: InferenceService,
    ) -> None:
        """Capture ISVC baseline for post-upgrade verification."""
        baseline = capture_isvc_baseline(client=admin_client, isvc=auth_inference_service_fixture)
        cm = save_baseline_to_configmap(
            client=admin_client,
            namespace=auth_inference_service_fixture.namespace,
            baselines={auth_inference_service_fixture.name: baseline},
        )
        assert cm.exists, f"Baseline ConfigMap '{cm.name}' not created in namespace '{cm.namespace}'"
        LOGGER.info(event=f"[PRE-UPGRADE] Baseline saved for '{auth_inference_service_fixture.name}'", cm=cm.name)


@pytest.mark.post_upgrade
@pytest.mark.parametrize("model_server_upgrade_namespace", [AUTH_UPGRADE_NAMESPACE], indirect=True)
class TestPostUpgradeAuthModelServer:
    """Post-upgrade tests for authentication-enabled model serving."""

    def test_baseline_exists_post_upgrade(
        self, admin_client: DynamicClient, model_server_upgrade_namespace: Namespace
    ) -> None:
        """Verify the authenticated deployment's baseline ConfigMap survived the upgrade."""
        verify_upgrade_baseline_exists(client=admin_client, namespace=model_server_upgrade_namespace.name)

    @pytest.mark.dependency(name="auth_isvc_exists")
    def test_auth_raw_deployment_post_upgrade_exists(self, auth_inference_service_fixture):
        """Verify authenticated InferenceService exists after upgrade"""
        assert auth_inference_service_fixture.exists, (
            f"InferenceService {auth_inference_service_fixture.name} does not exist after upgrade"
        )

    @pytest.mark.dependency(depends=["auth_isvc_exists"])
    def test_auth_enabled_post_upgrade(self, auth_inference_service_fixture):
        """Verify authentication annotation is preserved after upgrade"""
        verify_auth_enabled(isvc=auth_inference_service_fixture)

    @pytest.mark.dependency(depends=["auth_isvc_exists"])
    def test_auth_raw_deployment_post_upgrade_not_modified(
        self, admin_client: DynamicClient, auth_inference_service_fixture
    ):
        """Verify authenticated InferenceService is not modified during upgrade"""
        baseline = load_resource_baseline(
            client=admin_client,
            namespace=auth_inference_service_fixture.namespace,
            resource_name=auth_inference_service_fixture.name,
        )
        verify_inference_generation(
            isvc=auth_inference_service_fixture,
            expected_generation=baseline["isvc_observed_generation"],
        )

    @pytest.mark.dependency(depends=["auth_isvc_exists"])
    def test_auth_raw_deployment_post_upgrade_runtime_not_modified(
        self, admin_client: DynamicClient, auth_inference_service_fixture
    ):
        """Verify ServingRuntime is not modified during upgrade"""
        baseline = load_resource_baseline(
            client=admin_client,
            namespace=auth_inference_service_fixture.namespace,
            resource_name=auth_inference_service_fixture.name,
        )
        verify_serving_runtime_generation(
            isvc=auth_inference_service_fixture,
            expected_generation=baseline["runtime_generation"],
        )

    @pytest.mark.dependency(depends=["auth_isvc_exists"])
    def test_auth_raw_deployment_post_upgrade_inference(
        self,
        auth_inference_service_fixture,
        auth_inference_token_fixture,
    ):
        """Verify authenticated model inference after upgrade"""
        verify_inference_response(
            inference_service=auth_inference_service_fixture,
            inference_config=get_upgrade_isvc_inference_config(inference_service=auth_inference_service_fixture),
            inference_type=Inference.INFER,
            protocol=Protocols.HTTPS,
            use_default_query=True,
            token=auth_inference_token_fixture,
        )

    @pytest.mark.dependency(depends=["auth_isvc_exists"])
    def test_auth_raw_deployment_post_upgrade_unauthorized_rejected(
        self,
        auth_inference_service_fixture,
    ):
        """Verify unauthorized requests are rejected after upgrade"""
        inference = UserInference(
            inference_service=auth_inference_service_fixture,
            inference_config=get_upgrade_isvc_inference_config(inference_service=auth_inference_service_fixture),
            inference_type=Inference.INFER,
            protocol=Protocols.HTTPS,
        )

        res = inference.run_inference_flow(
            model_name=auth_inference_service_fixture.name,
            use_default_query=True,
            insecure=False,
        )

        output = res.get("output", res)
        if isinstance(output, dict):
            output = str(output)

        status_line = output.splitlines()[0] if output else ""
        assert "401" in status_line or "403" in status_line, (
            f"Expected 401 Unauthorized or 403 Forbidden, got: {status_line}"
        )

    @pytest.mark.dependency(depends=["auth_isvc_exists"])
    @pytest.mark.usefixtures("auth_role_binding_fixture")
    def test_auth_raw_deployment_post_upgrade_fresh_token_inference(
        self,
        auth_inference_service_fixture: InferenceService,
        auth_service_account_fixture: ServiceAccount,
    ) -> None:
        """Verify a token issued after the upgrade works for inference."""
        token = RedactedString(value=create_inference_token(model_service_account=auth_service_account_fixture))
        verify_inference_response(
            inference_service=auth_inference_service_fixture,
            inference_config=get_upgrade_isvc_inference_config(inference_service=auth_inference_service_fixture),
            inference_type=Inference.INFER,
            protocol=Protocols.HTTPS,
            use_default_query=True,
            token=token,
        )

    @pytest.mark.dependency(depends=["auth_isvc_exists"])
    def test_auth_raw_deployment_post_upgrade_pods_not_restarted(
        self,
        admin_client: DynamicClient,
        auth_inference_service_fixture,
    ):
        """Verify InferenceService pods have not restarted beyond pre-upgrade baseline"""
        baseline = load_resource_baseline(
            client=admin_client,
            namespace=auth_inference_service_fixture.namespace,
            resource_name=auth_inference_service_fixture.name,
        )
        verify_isvc_pods_not_restarted_against_baseline(
            client=admin_client,
            isvc=auth_inference_service_fixture,
            baseline_restart_counts=baseline["pod_restart_counts"],
        )
