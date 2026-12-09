import pytest

from tests.model_serving.model_server.llmd.llmd_configs import (
    GraniteHfSpyreNoSchedulerConfig,
    TinyLlamaS3GpuNoSchedulerConfig,
)
from tests.model_serving.model_server.llmd.utils import (
    ns_from_file,
    parse_completion_text,
    send_chat_completions,
    workaround_503_no_healthy_upstream,
)
from utilities.resources.llm_inference_service import LLMInferenceService

NAMESPACE = ns_from_file(file=__file__)


@pytest.mark.llmd_gpu
@pytest.mark.parametrize(
    "unprivileged_model_namespace, llmisvc",
    [pytest.param({"name": NAMESPACE}, TinyLlamaS3GpuNoSchedulerConfig, id="no-scheduler")],
    indirect=True,
)
@pytest.mark.usefixtures("valid_aws_config")
class TestLlmdNoScheduler:
    """Deploy TinyLlama on GPU with the scheduler disabled and verify chat completions."""

    def test_llmd_no_scheduler(
        self,
        llmisvc: LLMInferenceService,
    ):
        """Test steps:

        1. Send a chat completion request to /v1/chat/completions.
        2. Assert the response status is 200.
        3. Assert the completion text contains the expected answer.
        """
        prompt = "What is the capital of Italy?"
        expected = "rome"

        workaround_503_no_healthy_upstream(llmisvc=llmisvc, prompt=prompt)
        status, body = send_chat_completions(llmisvc=llmisvc, prompt=prompt)
        assert status == 200, f"Expected 200, got {status}: {body}"
        completion = parse_completion_text(response_body=body)
        assert expected in completion.lower(), f"Expected '{expected}' in response, got: {completion}"


@pytest.mark.llmd_spyreppc64le_gpu
@pytest.mark.parametrize(
    "unprivileged_model_namespace, llmisvc",
    [pytest.param({"name": NAMESPACE}, GraniteHfSpyreNoSchedulerConfig, id="no-scheduler-spyre")],
    indirect=True,
)
class TestLlmdNoSchedulerSpyre:
    """Deploy Granite 3.3 8B on IBM Spyre (ppc64le) with the scheduler disabled and verify chat completions."""

    def test_llmd_no_scheduler_spyre(
        self,
        llmisvc: LLMInferenceService,
    ):
        """Test steps:

        1. Send a chat completion request to /v1/chat/completions.
        2. Assert the response status is 200.
        3. Assert the completion text contains the expected answer.
        """
        prompt = "What is the capital of Italy?"
        expected = "rome"

        workaround_503_no_healthy_upstream(llmisvc=llmisvc, prompt=prompt)
        status, body = send_chat_completions(llmisvc=llmisvc, prompt=prompt)
        assert status == 200, f"Expected 200, got {status}: {body}"
        completion = parse_completion_text(response_body=body)
        assert expected in completion.lower(), f"Expected '{expected}' in response, got: {completion}"
