import pytest
import structlog
from kubernetes.dynamic import DynamicClient
from ocp_resources.config_map import ConfigMap
from ocp_resources.gateway import Gateway
from ocp_resources.namespace import Namespace

from tests.model_serving.model_server.llmd.utils import (
    parse_completion_text,
    send_chat_completions,
)
from tests.model_serving.model_server.upgrade.utils import (
    UPGRADE_BASELINE_CM_NAME,
    capture_llmisvc_baseline,
    load_resource_baseline,
    save_baseline_to_configmap,
    verify_llmisvc_config_refs_exist,
    verify_llmisvc_config_refs_unchanged,
    verify_llmisvc_container_images_unchanged,
    verify_llmisvc_controller_healthy,
    verify_llmisvc_exists,
    verify_llmisvc_gateway,
    verify_llmisvc_generation_unchanged,
    verify_llmisvc_httproute_exists,
    verify_llmisvc_inference_pool_exists,
    verify_llmisvc_model_uri_unchanged,
    verify_llmisvc_replicas_unchanged,
    verify_llmisvc_restart_counts_unchanged,
    verify_llmisvc_url_unchanged,
)
from utilities.resources.llm_inference_service import LLMInferenceService

LOGGER = structlog.get_logger(name=__name__)
LLMD_UPGRADE_NAMESPACE = "upgrade-llmd"

PROMPT = "What is the capital of Italy?"
EXPECTED_ANSWER = "rome"


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Set the model namespace only for tests that use it."""
    if "model_server_upgrade_namespace" in metafunc.fixturenames:
        metafunc.parametrize(
            argnames="model_server_upgrade_namespace", argvalues=[LLMD_UPGRADE_NAMESPACE], indirect=True
        )


@pytest.mark.pre_upgrade
class TestLlmdPreUpgrade:
    """Capture a baseline and verify inference for the no-auth LLMInferenceService.

    1. Verify the service exists.
    2. Save the baseline for post-upgrade comparison.
    3. Verify unauthenticated inference works.
    """

    @pytest.mark.dependency(name="llmisvc_no_auth_exists")
    def test_llmisvc_no_auth_exists(self, llmisvc_upgrade_no_auth: LLMInferenceService):
        """Verify the no-auth LLMInferenceService exists before upgrade."""
        LOGGER.info(
            event=f"[PRE-UPGRADE] Checking LLMInferenceService '{llmisvc_upgrade_no_auth.name}' "
            f"exists in namespace '{llmisvc_upgrade_no_auth.namespace}'"
        )
        assert llmisvc_upgrade_no_auth.exists, (
            f"LLMInferenceService '{llmisvc_upgrade_no_auth.name}' not found in '{llmisvc_upgrade_no_auth.namespace}'"
        )
        LOGGER.info(event=f"[PRE-UPGRADE] PASS: LLMInferenceService '{llmisvc_upgrade_no_auth.name}' is deployed")

    @pytest.mark.dependency(depends=["llmisvc_no_auth_exists"])
    def test_save_llmisvc_baseline(
        self, admin_client: DynamicClient, llmisvc_upgrade_no_auth: LLMInferenceService
    ) -> None:
        """Save LLMISVC baseline right after Ready (before inference)."""
        baseline = capture_llmisvc_baseline(client=admin_client, llmisvc=llmisvc_upgrade_no_auth)
        cm = save_baseline_to_configmap(
            client=admin_client,
            namespace=llmisvc_upgrade_no_auth.namespace,
            baselines={llmisvc_upgrade_no_auth.name: baseline},
        )
        assert cm.exists, f"Baseline ConfigMap '{cm.name}' not created in namespace '{cm.namespace}'"
        LOGGER.info(event=f"[PRE-UPGRADE] Baseline saved for '{llmisvc_upgrade_no_auth.name}'", cm=cm.name)

    @pytest.mark.dependency(depends=["llmisvc_no_auth_exists"])
    def test_no_auth_inference(self, llmisvc_upgrade_no_auth: LLMInferenceService):
        """Verify unauthenticated inference returns the expected answer before upgrade."""
        LOGGER.info(event=f"[PRE-UPGRADE] Sending inference to '{llmisvc_upgrade_no_auth.name}'")
        status, body = send_chat_completions(llmisvc=llmisvc_upgrade_no_auth, prompt=PROMPT)
        assert status == 200, f"Expected 200, got {status}: {body}"
        completion = parse_completion_text(response_body=body)
        assert EXPECTED_ANSWER in completion.lower(), f"Expected '{EXPECTED_ANSWER}', got: {completion}"
        LOGGER.info(event=f"[PRE-UPGRADE] PASS: Inference to '{llmisvc_upgrade_no_auth.name}' succeeded")


@pytest.mark.post_upgrade
class TestLlmdPostUpgrade:
    """Post-upgrade: verify non-auth LLMISVC survived the platform upgrade."""

    @pytest.mark.dependency(name="llmisvc_exists")
    def test_llmisvc_exists_post_upgrade(self, llmisvc_upgrade_no_auth: LLMInferenceService) -> None:
        """Verify the no-auth LLMInferenceService survived the upgrade."""
        verify_llmisvc_exists(llmisvc=llmisvc_upgrade_no_auth)

    @pytest.mark.dependency(depends=["llmisvc_exists"])
    def test_ready_post_upgrade(self, llmisvc_upgrade_no_auth: LLMInferenceService):
        """Verify the no-auth LLMInferenceService is Ready after upgrade."""
        conditions = llmisvc_upgrade_no_auth.instance.status.conditions
        ready = next((condition for condition in conditions if condition.type == "Ready"), None)
        assert ready, f"No Ready condition on '{llmisvc_upgrade_no_auth.name}'"
        assert ready.status == "True", (
            f"LLMInferenceService '{llmisvc_upgrade_no_auth.name}' is not Ready after upgrade: "
            f"reason={ready.reason}, message={ready.message}"
        )
        LOGGER.info(event=f"[POST-UPGRADE] PASS: '{llmisvc_upgrade_no_auth.name}' Ready=True")

    @pytest.mark.dependency(depends=["llmisvc_exists"])
    def test_no_auth_inference_post_upgrade(self, llmisvc_upgrade_no_auth: LLMInferenceService):
        """Verify unauthenticated inference returns the expected answer after upgrade."""
        LOGGER.info(event=f"[POST-UPGRADE] Sending inference to '{llmisvc_upgrade_no_auth.name}'")
        status, body = send_chat_completions(llmisvc=llmisvc_upgrade_no_auth, prompt=PROMPT)
        assert status == 200, f"Expected 200, got {status}: {body}"
        completion = parse_completion_text(response_body=body)
        assert EXPECTED_ANSWER in completion.lower(), f"Expected '{EXPECTED_ANSWER}', got: {completion}"
        LOGGER.info(event=f"[POST-UPGRADE] PASS: Inference to '{llmisvc_upgrade_no_auth.name}' succeeded")

    @pytest.mark.dependency(depends=["llmisvc_exists"])
    def test_no_auth_repeated_inference_post_upgrade(self, llmisvc_upgrade_no_auth: LLMInferenceService):
        """Verify ten consecutive unauthenticated requests return the expected answer."""
        total = 10
        LOGGER.info(event=f"[POST-UPGRADE] Sending {total} requests to '{llmisvc_upgrade_no_auth.name}'")
        for index in range(1, total + 1):
            status, body = send_chat_completions(llmisvc=llmisvc_upgrade_no_auth, prompt=PROMPT)
            assert status == 200, f"Request {index}/{total}: expected 200, got {status}: {body}"
            completion = parse_completion_text(response_body=body)
            assert EXPECTED_ANSWER in completion.lower(), (
                f"Request {index}/{total}: expected '{EXPECTED_ANSWER}', got: {completion}"
            )
            LOGGER.info(event=f"[POST-UPGRADE] Request {index}/{total}: OK")
        LOGGER.info(event=f"[POST-UPGRADE] PASS: All {total} inference requests succeeded")

    def test_baseline_exists_post_upgrade(
        self, admin_client: DynamicClient, model_server_upgrade_namespace: Namespace
    ) -> None:
        """Verify the baseline ConfigMap saved before upgrade is still present."""
        cm = ConfigMap(
            client=admin_client, name=UPGRADE_BASELINE_CM_NAME, namespace=model_server_upgrade_namespace.name
        )
        if not cm.exists:
            pytest.fail(
                reason=f"Pre-upgrade baseline ConfigMap '{cm.name}' not found in namespace '{cm.namespace}'.",
                pytrace=False,
            )
        LOGGER.info(event="[POST-UPGRADE] Baseline ConfigMap found", name=cm.name, namespace=cm.namespace)

    @pytest.mark.dependency(depends=["llmisvc_exists"])
    def test_generation_unchanged_post_upgrade(
        self, admin_client: DynamicClient, llmisvc_upgrade_no_auth: LLMInferenceService
    ) -> None:
        """Verify the observed generation matches the pre-upgrade baseline."""
        baseline = load_resource_baseline(
            client=admin_client, namespace=llmisvc_upgrade_no_auth.namespace, resource_name=llmisvc_upgrade_no_auth.name
        )
        verify_llmisvc_generation_unchanged(llmisvc=llmisvc_upgrade_no_auth, baseline=baseline)

    @pytest.mark.dependency(depends=["llmisvc_exists"])
    def test_url_unchanged_post_upgrade(
        self, admin_client: DynamicClient, llmisvc_upgrade_no_auth: LLMInferenceService
    ) -> None:
        """Verify the inference URL is unchanged after the upgrade."""
        baseline = load_resource_baseline(
            client=admin_client, namespace=llmisvc_upgrade_no_auth.namespace, resource_name=llmisvc_upgrade_no_auth.name
        )
        verify_llmisvc_url_unchanged(llmisvc=llmisvc_upgrade_no_auth, baseline=baseline)

    @pytest.mark.dependency(depends=["llmisvc_exists"])
    def test_replicas_unchanged_post_upgrade(
        self, admin_client: DynamicClient, llmisvc_upgrade_no_auth: LLMInferenceService
    ) -> None:
        """Verify the replica count matches the pre-upgrade baseline."""
        baseline = load_resource_baseline(
            client=admin_client, namespace=llmisvc_upgrade_no_auth.namespace, resource_name=llmisvc_upgrade_no_auth.name
        )
        verify_llmisvc_replicas_unchanged(llmisvc=llmisvc_upgrade_no_auth, baseline=baseline)

    @pytest.mark.dependency(depends=["llmisvc_exists"])
    def test_model_uri_unchanged_post_upgrade(
        self, admin_client: DynamicClient, llmisvc_upgrade_no_auth: LLMInferenceService
    ) -> None:
        """Verify the service still points to the same model URI."""
        baseline = load_resource_baseline(
            client=admin_client, namespace=llmisvc_upgrade_no_auth.namespace, resource_name=llmisvc_upgrade_no_auth.name
        )
        verify_llmisvc_model_uri_unchanged(llmisvc=llmisvc_upgrade_no_auth, baseline=baseline)

    @pytest.mark.dependency(depends=["llmisvc_exists"])
    def test_container_images_unchanged_post_upgrade(
        self, admin_client: DynamicClient, llmisvc_upgrade_no_auth: LLMInferenceService
    ) -> None:
        """Verify the controller upgrade did not change the model pod images."""
        baseline = load_resource_baseline(
            client=admin_client, namespace=llmisvc_upgrade_no_auth.namespace, resource_name=llmisvc_upgrade_no_auth.name
        )
        verify_llmisvc_container_images_unchanged(
            client=admin_client, llmisvc=llmisvc_upgrade_no_auth, baseline=baseline
        )

    @pytest.mark.dependency(depends=["llmisvc_exists"])
    def test_restart_counts_unchanged_post_upgrade(
        self, admin_client: DynamicClient, llmisvc_upgrade_no_auth: LLMInferenceService
    ) -> None:
        """Verify model pod restart counts match the pre-upgrade baseline."""
        baseline = load_resource_baseline(
            client=admin_client, namespace=llmisvc_upgrade_no_auth.namespace, resource_name=llmisvc_upgrade_no_auth.name
        )
        verify_llmisvc_restart_counts_unchanged(client=admin_client, llmisvc=llmisvc_upgrade_no_auth, baseline=baseline)

    @pytest.mark.dependency(depends=["llmisvc_exists"])
    def test_config_refs_exist_post_upgrade(
        self, admin_client: DynamicClient, llmisvc_upgrade_no_auth: LLMInferenceService
    ) -> None:
        """Verify the pre-upgrade LLMInferenceServiceConfig references still resolve."""
        baseline = load_resource_baseline(
            client=admin_client, namespace=llmisvc_upgrade_no_auth.namespace, resource_name=llmisvc_upgrade_no_auth.name
        )
        verify_llmisvc_config_refs_exist(client=admin_client, llmisvc=llmisvc_upgrade_no_auth, baseline=baseline)

    @pytest.mark.dependency(depends=["llmisvc_exists"])
    def test_config_refs_unchanged_post_upgrade(
        self, admin_client: DynamicClient, llmisvc_upgrade_no_auth: LLMInferenceService
    ) -> None:
        """Verify the service keeps its pre-upgrade configuration references."""
        baseline = load_resource_baseline(
            client=admin_client, namespace=llmisvc_upgrade_no_auth.namespace, resource_name=llmisvc_upgrade_no_auth.name
        )
        verify_llmisvc_config_refs_unchanged(llmisvc=llmisvc_upgrade_no_auth, baseline=baseline)

    @pytest.mark.dependency(depends=["llmisvc_exists"])
    def test_inference_pool_exists_post_upgrade(self, admin_client, llmisvc_upgrade_no_auth: LLMInferenceService):
        """Verify the service still has an owned InferencePool after the upgrade."""
        verify_llmisvc_inference_pool_exists(client=admin_client, llmisvc=llmisvc_upgrade_no_auth)

    @pytest.mark.dependency(depends=["llmisvc_exists"])
    def test_httproute_exists_post_upgrade(self, admin_client, llmisvc_upgrade_no_auth: LLMInferenceService):
        """Verify an HTTPRoute still exists for the service after the upgrade."""
        verify_llmisvc_httproute_exists(client=admin_client, llmisvc=llmisvc_upgrade_no_auth)

    def test_gateway_post_upgrade(self, llmisvc_upgrade_gateway: Gateway) -> None:
        """Verify the llm-d gateway survived the upgrade."""
        verify_llmisvc_gateway(gateway=llmisvc_upgrade_gateway)

    def test_controller_healthy_post_upgrade(self, admin_client: DynamicClient) -> None:
        """Verify the llm-d controller is healthy after the upgrade."""
        verify_llmisvc_controller_healthy(client=admin_client)
