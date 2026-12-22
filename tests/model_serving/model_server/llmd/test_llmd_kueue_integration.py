import pytest
from ocp_resources.deployment import Deployment
from timeout_sampler import TimeoutExpiredError, TimeoutSampler

from tests.model_serving.model_server.llmd.llmd_configs import TinyLlamaOciConfig
from tests.model_serving.model_server.llmd.utils import (
    ns_from_file,
    parse_completion_text,
    send_chat_completions,
)
from utilities.constants import Labels
from utilities.exceptions import UnexpectedResourceCountError
from utilities.kueue_utils import check_gated_pods_and_running_pods
from utilities.resources.llm_inference_service import LLMInferenceService

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.usefixtures("skip_if_ppc64le_cluster_detected"),
]

NAMESPACE = ns_from_file(file=__file__)

# --- Test Configuration ---
LOCAL_QUEUE_NAME = "llmd-local-queue-raw"
CLUSTER_QUEUE_NAME = "llmd-cluster-queue-raw"
RESOURCE_FLAVOR_NAME = "llmd-flavor-raw"

# Set a quota sufficient for only ONE model to run
CPU_QUOTA = "3"
MEMORY_QUOTA = "20Gi"

# INITIAL_REPLICAS needs to be 1 or you need to change the test to check for the number of
# available replicas
INITIAL_REPLICAS = 1
EXPECTED_UPDATED_REPLICAS = 2
EXPECTED_DEPLOYMENTS = 1

# We will create two replicas, so we expect 1 to be admitted (running) and 1 to be gated (pending)
EXPECTED_RUNNING_PODS = 1
EXPECTED_GATED_PODS = 1


class KueueTestConfig(TinyLlamaOciConfig):
    """Kueue admission control test — TinyLlama via OCI, CPU inference."""

    name = "llmd-kueue-scaleup-test"

    @classmethod
    def container_resources(cls):
        return {
            "requests": {"cpu": "2", "memory": "6Gi"},
            "limits": {"cpu": "3", "memory": "20Gi"},
        }

    @classmethod
    def labels(cls):
        return {Labels.Kueue.QUEUE_NAME: "llmd-local-queue-raw"}


@pytest.mark.parametrize(
    "unprivileged_model_namespace, llmisvc, "
    "kueue_cluster_queue_from_template, kueue_resource_flavor_from_template, kueue_local_queue_from_template",
    [
        pytest.param(
            {"name": NAMESPACE, "add-kueue-label": True},
            KueueTestConfig,
            {
                "name": CLUSTER_QUEUE_NAME,
                "resource_flavor_name": RESOURCE_FLAVOR_NAME,
                "cpu_quota": CPU_QUOTA,
                "memory_quota": MEMORY_QUOTA,
            },
            {"name": RESOURCE_FLAVOR_NAME},
            {"name": LOCAL_QUEUE_NAME, "cluster_queue": CLUSTER_QUEUE_NAME},
            id="kueue",
        )
    ],
    indirect=True,
)
class TestLlmdKueueIntegration:
    """Deploy TinyLlama on CPU under a Kueue quota, scale to 2 replicas, and verify Kueue gates the excess replica."""

    def _get_deployment_status_replicas(self, deployment: Deployment) -> int:
        deployment.get()
        return deployment.instance.status.replicas

    def test_kueue_llmd_scaleup(
        self,
        unprivileged_client,
        unprivileged_model_namespace,
        kueue_resource_flavor_from_template,
        kueue_cluster_queue_from_template,
        kueue_local_queue_from_template,
        llmisvc: LLMInferenceService,
    ):
        """Test steps:

        1. Find the workload deployment and assert exactly 1 exists with 1 replica.
        2. Scale the LLMInferenceService to 2 replicas.
        3. Wait for the deployment to reach 2 desired replicas.
        4. Assert Kueue admits 1 pod and gates the other.
        5. Send a chat completion request to /v1/chat/completions.
        6. Assert the response status is 200 and the completion text contains the expected answer.
        """
        selector_labels = [f"app.kubernetes.io/name={llmisvc.name}", "kserve.io/component=workload"]
        deployments = list(
            Deployment.get(
                label_selector=",".join(selector_labels),
                namespace=llmisvc.namespace,
                client=unprivileged_client,
            )
        )
        assert len(deployments) == EXPECTED_DEPLOYMENTS, (
            f"Expected {EXPECTED_DEPLOYMENTS} deployment, got {len(deployments)}"
        )

        deployment = deployments[0]
        deployment.wait_for_replicas(deployed=True)
        replicas = deployment.instance.spec.replicas
        assert replicas == INITIAL_REPLICAS, f"Deployment should have {INITIAL_REPLICAS} replica, got {replicas}"

        # Update the LLMInferenceService to request 2 replicas, which exceeds the quota.
        isvc_to_update = llmisvc.instance.to_dict()
        isvc_to_update["spec"]["replicas"] = EXPECTED_UPDATED_REPLICAS
        llmisvc.update(isvc_to_update)

        # Check the deployment until it has 2 replicas, which means it's been updated
        try:
            for replicas in TimeoutSampler(
                wait_timeout=60,
                sleep=2,
                func=lambda: self._get_deployment_status_replicas(deployment),
            ):
                if replicas == EXPECTED_UPDATED_REPLICAS:
                    break
        except TimeoutExpiredError:
            raise UnexpectedResourceCountError(
                f"Timeout waiting for deployment to update. "
                f"Expected {EXPECTED_UPDATED_REPLICAS} replicas, found {replicas}."
            ) from None

        # Verify that Kueue correctly gates the second pod.
        try:
            for running_pods, gated_pods in TimeoutSampler(
                wait_timeout=120,
                sleep=5,
                func=lambda: check_gated_pods_and_running_pods(selector_labels, llmisvc.namespace, unprivileged_client),
            ):
                if running_pods == EXPECTED_RUNNING_PODS and gated_pods == EXPECTED_GATED_PODS:
                    break
        except TimeoutExpiredError:
            raise UnexpectedResourceCountError(
                "Timeout: "
                f"Expected {EXPECTED_RUNNING_PODS} running and {EXPECTED_GATED_PODS} gated pods. "
                f"Found {running_pods} running and {gated_pods} gated."
            ) from None

        # Verify that inference still works on the single running pod
        prompt = "What is the capital of Italy?"
        expected = "rome"

        status, body = send_chat_completions(llmisvc=llmisvc, prompt=prompt)
        assert status == 200, f"Expected 200 after scale-up, got {status}: {body}"
        completion = parse_completion_text(response_body=body)
        assert expected in completion.lower(), f"Expected '{expected}' in response, got: {completion}"
