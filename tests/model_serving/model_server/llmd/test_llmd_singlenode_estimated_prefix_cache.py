import pytest
from kubernetes.dynamic import DynamicClient
from ocp_resources.prometheus import Prometheus

from tests.model_serving.model_server.llmd.api_compat import OpenAICompatibilityValidator
from tests.model_serving.model_server.llmd.constants import SOAK_TEST_DURATION
from tests.model_serving.model_server.llmd.llmd_configs import (
    EstimatedPrefixCacheConfig,
    EstimatedPrefixCacheSpyreConfig,
)
from tests.model_serving.model_server.llmd.utils import (
    assert_prefix_cache_routing,
    get_llmd_inference_pool_pods,
    get_llmd_router_scheduler_pod,
    get_llmd_vllm_pods,
    ns_from_file,
    send_prefix_cache_requests,
)
from utilities.resources.llm_inference_service import LLMInferenceService

NUM_REQUESTS = 12
PREFIX_CACHE_PROMPT = (
    "Explain in detail the fundamental principles of quantum mechanics including "
    "wave-particle duality, superposition, and entanglement in simple terms. "
    "Additionally, describe how these quantum phenomena differ from classical physics "
    "and why they are important for understanding the nature of reality at the atomic scale."
)

NAMESPACE = ns_from_file(file=__file__)

pytestmark = [pytest.mark.llmd_gpu]


@pytest.mark.parametrize(
    "unprivileged_model_namespace, llmisvc",
    [
        pytest.param({"name": NAMESPACE}, EstimatedPrefixCacheConfig, id="estimated"),
        # Skips unless the cluster has Spyre nodes (opt-in via supported_accelerators).
        pytest.param({"name": NAMESPACE}, EstimatedPrefixCacheSpyreConfig, id="estimated-spyre"),
    ],
    indirect=True,
)
class TestSingleNodeEstimatedPrefixCache:
    """Deploy a model on GPU/Spyre with 2 replicas and estimated prefix cache routing,
    then verify routing and cache hits via Prometheus metrics.
    """

    def test_singlenode_estimated_prefix_cache(
        self,
        request: pytest.FixtureRequest,
        unprivileged_client: DynamicClient,
        llmisvc: LLMInferenceService,
        llmisvc_token: str,
        prometheus: Prometheus,
    ):
        """Test steps:

        1. Assert the router-scheduler pod exists and is Running.
        2. Assert exactly 2 workload pods are found.
        3. Send identical chat completion requests with a shared long prompt.
        4. Query Prometheus and assert all traffic was routed to a single pod with correct prefix cache hit counts.
        """
        config = request.node.callspec.params["llmisvc"]

        router_pod = get_llmd_router_scheduler_pod(client=unprivileged_client, llmisvc=llmisvc)
        assert router_pod is not None, "Router-scheduler pod should exist"
        assert router_pod.instance.status.phase == "Running", "Router-scheduler pod should be running"

        vllm_pods = get_llmd_vllm_pods(client=unprivileged_client, llmisvc=llmisvc)
        inferencepool_pods = get_llmd_inference_pool_pods(client=unprivileged_client, llmisvc=llmisvc)
        # Single-node: all vLLM pods are InferencePool members (no headless workers).
        assert len(vllm_pods) == config.expected_vllm_pod_count, (
            f"Expected {config.expected_vllm_pod_count} vLLM pods, found {len(vllm_pods)}"
        )
        assert len(inferencepool_pods) == config.expected_inference_pool_pod_count, (
            f"Expected {config.expected_inference_pool_pod_count} InferencePool pods, found {len(inferencepool_pods)}"
        )
        assert len(vllm_pods) == len(inferencepool_pods), "Single-node: all vLLM pods should be InferencePool members"

        successful = send_prefix_cache_requests(
            llmisvc=llmisvc,
            prompt=config.prefix_cache_prompt or PREFIX_CACHE_PROMPT,
            token=llmisvc_token if config.enable_auth else None,
            count=NUM_REQUESTS,
            insecure=config.insecure_tls,
        )

        assert_prefix_cache_routing(
            prometheus=prometheus,
            llmisvc=llmisvc,
            pods=inferencepool_pods,
            expected_requests=successful,
            block_size=config.block_size,
            verify_cache_hits=config.verify_cache_hits,
        )

    @pytest.mark.soak
    @pytest.mark.order(after="test_singlenode_estimated_prefix_cache")
    @pytest.mark.parametrize("verification", OpenAICompatibilityValidator.ALL_VERIFICATIONS)
    def test_openai_api_compat_soak(
        self,
        admin_client: DynamicClient,
        llmisvc: LLMInferenceService,
        verification: str,
    ):
        with OpenAICompatibilityValidator.from_llmisvc(client=admin_client, llmisvc=llmisvc) as v:
            getattr(v, verification)(duration=SOAK_TEST_DURATION)
