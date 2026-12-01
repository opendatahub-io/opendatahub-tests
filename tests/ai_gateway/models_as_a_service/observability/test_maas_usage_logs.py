import pytest
import requests
from ocp_resources.maas_subscription import MaaSSubscription

from tests.ai_gateway.models_as_a_service.observability.constants import (
    USAGE_LOGS_CACHE_HIT_PROMPT,
    USAGE_LOGS_INFERENCE_CALLS,
    USAGE_LOGS_RATE_LIMIT_MAX_CALLS,
    USAGE_LOGS_RATE_LIMIT_TOKENS_PER_MINUTE,
)
from tests.ai_gateway.models_as_a_service.observability.utils import (
    TokenTypeTotals,
    get_loki_usage_token_type_totals,
    get_loki_usage_totals_snapshot,
    loki_query_port_forward,
    send_non_streaming_inference_calls,
    wait_for_loki_usage_token_type_totals,
    wait_for_loki_usage_totals,
)
from tests.ai_gateway.models_as_a_service.utils import verify_streaming_chat_completions


@pytest.mark.usefixtures(
    "maas_inference_service_tinyllama_modelcar",
    "minimal_subscription_for_modelcar",
    "maas_auth_policy_tinyllama_modelcar",
    "usage_logs_monitoring_ready",
    "maas_config_with_usage_logging_disabled",
)
@pytest.mark.tier2
@pytest.mark.metrics
class TestMaaSUsageLogsInference:
    """Validate MaaS inference usage logging in the odh-observability LokiStack."""

    def test_non_streaming_inference_usage_logged_in_loki(
        self,
        request_session_http: requests.Session,
        usage_logs_model_url: str,
        usage_logs_maas_headers: dict,
        request_model_id: str,
        logged_model: str,
        dsci_monitoring_namespace: str,
        current_client_token: str,
    ) -> None:
        """Given usage logs are configured in DSCI and usageLogging is disabled on Config/default,
        when non-streaming inference requests are sent through the MaaS gateway, then the request
        count, successful request count, and total tokens logged in Loki for the model increase by
        exactly the expected deltas, and the prompt (input), completion (output), and cached token
        totals logged in Loki increase by exactly the deltas reported by the responses' usage
        objects.

        Verifies the end-to-end usage-logs path: the MaaS gateway EnvoyFilter access logs flow
        through the data-science usage-logs collector into the S3-backed LokiStack application
        tenant, queryable per model. The calls share an identical prompt, so vLLM's automatic
        prefix caching credits a real cache hit on the 2nd and later calls, letting the test
        confirm tokens_cached carries a genuine non-zero count rather than always "0".
        """
        with loki_query_port_forward(namespace=dsci_monitoring_namespace):
            requests_before, successful_requests_before, tokens_before = get_loki_usage_totals_snapshot(
                http_session=request_session_http,
                admin_token=current_client_token,
                model=logged_model,
            )
            token_types_before = get_loki_usage_token_type_totals(
                http_session=request_session_http,
                admin_token=current_client_token,
                model=logged_model,
            )

            call_totals = send_non_streaming_inference_calls(
                request_session_http=request_session_http,
                model_url=usage_logs_model_url,
                headers=usage_logs_maas_headers,
                model_id=request_model_id,
                logged_model=logged_model,
                call_count=USAGE_LOGS_INFERENCE_CALLS,
                log_prefix="MaaS usage-logs",
                prompt_text=USAGE_LOGS_CACHE_HIT_PROMPT,
            )

            assert call_totals.cached_tokens > 0, (
                f"Expected at least one of the {USAGE_LOGS_INFERENCE_CALLS} identical-prompt "
                "inference calls to report a vLLM prefix-cache hit "
                "(usage.prompt_tokens_details.cached_tokens > 0), got cached_tokens=0 across all "
                "calls; requires --enable-prompt-tokens-details on the model's vLLM args"
            )

            expected_requests = requests_before + call_totals.successful_calls
            expected_successful_requests = successful_requests_before + call_totals.successful_calls
            expected_tokens = tokens_before + call_totals.total_tokens

            wait_for_loki_usage_totals(
                http_session=request_session_http,
                admin_token=current_client_token,
                model=logged_model,
                expected_totals=(expected_requests, expected_successful_requests, expected_tokens),
            )

            wait_for_loki_usage_token_type_totals(
                http_session=request_session_http,
                admin_token=current_client_token,
                model=logged_model,
                expected_totals=TokenTypeTotals(
                    prompt_tokens=token_types_before.prompt_tokens + call_totals.prompt_tokens,
                    completion_tokens=token_types_before.completion_tokens + call_totals.completion_tokens,
                    cached_tokens=token_types_before.cached_tokens + call_totals.cached_tokens,
                ),
            )

    def test_streaming_inference_usage_logged_in_loki(
        self,
        request_session_http: requests.Session,
        usage_logs_model_url: str,
        usage_logs_maas_headers: dict,
        request_model_id: str,
        logged_model: str,
        dsci_monitoring_namespace: str,
        current_client_token: str,
    ) -> None:
        """Given usage logs are configured in DSCI and usageLogging is disabled on Config/default,
        when streaming (SSE) inference requests are sent through the MaaS gateway with
        stream_options.include_usage, then the request count, successful request count, and total
        tokens logged in Loki for the model increase by exactly the deltas reported by each
        stream's terminal usage event, and the prompt (input), completion (output), and cached
        token totals logged in Loki increase by exactly the deltas from those same events.

        Verifies the streaming branch of the usage-logs path: json_to_metadata cannot parse
        text/event-stream bodies, so the gateway EnvoyFilter's sse_tokens Lua filter reads the
        usage fields from the SSE chunks and records them through the same data-science
        usage-logs collector into the S3-backed LokiStack application tenant. The calls share an
        identical prompt, so vLLM's automatic prefix caching credits a real cache hit on the 2nd
        and later calls, letting the test confirm tokens_cached carries a genuine non-zero count
        rather than always "0".
        """
        with loki_query_port_forward(namespace=dsci_monitoring_namespace):
            requests_before, successful_requests_before, tokens_before = get_loki_usage_totals_snapshot(
                http_session=request_session_http,
                admin_token=current_client_token,
                model=logged_model,
            )
            token_types_before = get_loki_usage_token_type_totals(
                http_session=request_session_http,
                admin_token=current_client_token,
                model=logged_model,
            )

            expected_total_tokens = 0
            expected_prompt_tokens = 0
            expected_completion_tokens = 0
            expected_cached_tokens = 0
            for call_index in range(USAGE_LOGS_INFERENCE_CALLS):
                streaming_usage = verify_streaming_chat_completions(
                    request_session_http=request_session_http,
                    model_url=usage_logs_model_url,
                    headers=usage_logs_maas_headers,
                    model_id=request_model_id,
                    prompt_text=USAGE_LOGS_CACHE_HIT_PROMPT,
                    log_prefix=f"MaaS usage-logs streaming [{call_index + 1}/{USAGE_LOGS_INFERENCE_CALLS}]",
                )
                assert streaming_usage.model == logged_model, (
                    f"Streamed model '{streaming_usage.model}' does not match the served model name "
                    f"'{logged_model}' the Loki queries are filtered by"
                )
                expected_total_tokens += streaming_usage.total_tokens
                expected_prompt_tokens += streaming_usage.prompt_tokens
                expected_completion_tokens += streaming_usage.completion_tokens
                expected_cached_tokens += streaming_usage.cached_tokens

            assert expected_cached_tokens > 0, (
                f"Expected at least one of the {USAGE_LOGS_INFERENCE_CALLS} identical-prompt "
                "streaming calls to report a vLLM prefix-cache hit "
                "(usage.prompt_tokens_details.cached_tokens > 0), got cached_tokens=0 across all "
                "calls; requires --enable-prompt-tokens-details on the model's vLLM args"
            )

            expected_requests = requests_before + USAGE_LOGS_INFERENCE_CALLS
            expected_successful_requests = successful_requests_before + USAGE_LOGS_INFERENCE_CALLS
            expected_tokens = tokens_before + expected_total_tokens

            wait_for_loki_usage_totals(
                http_session=request_session_http,
                admin_token=current_client_token,
                model=logged_model,
                expected_totals=(expected_requests, expected_successful_requests, expected_tokens),
                timeout_context="after streaming inference calls",
            )

            wait_for_loki_usage_token_type_totals(
                http_session=request_session_http,
                admin_token=current_client_token,
                model=logged_model,
                expected_totals=TokenTypeTotals(
                    prompt_tokens=token_types_before.prompt_tokens + expected_prompt_tokens,
                    completion_tokens=token_types_before.completion_tokens + expected_completion_tokens,
                    cached_tokens=token_types_before.cached_tokens + expected_cached_tokens,
                ),
                timeout_context="after streaming inference calls",
            )

    def test_rate_limited_inference_usage_logged_in_loki(
        self,
        request_session_http: requests.Session,
        usage_logs_model_url: str,
        usage_logs_rate_limited_headers: dict,
        usage_logs_rate_limit_subscription: MaaSSubscription,
        request_model_id: str,
        logged_model: str,
        dsci_monitoring_namespace: str,
        current_client_token: str,
    ) -> None:
        """Given usage logs are configured in DSCI and inference traffic is pinned to a
        subscription with a tiny token quota, when requests are sent through the MaaS gateway
        until the quota is exhausted and calls are rejected with HTTP 429, then every rejected
        call is logged in Loki with response_type="rate_limit", while only the successful calls
        increase the successful-request count and total tokens for the model.

        Verifies the rate-limited branch of the usage-logs path: the MaaS gateway EnvoyFilter
        access logs the token rate limiter's 429 responses (rate_limit response type, zero
        tokens) through the same data-science usage-logs collector into Loki as successful
        calls, so rate-limited usage is observable without being counted as consumption.
        """
        # Rate-limited calls are rejected before a model response exists, so their count is
        # queried by response_type and the dedicated subscription's name, which the gateway
        # access log records for rejected requests too (see loki_usage_rate_limited_requests_query).
        rate_limit_subscription = usage_logs_rate_limit_subscription.name

        with loki_query_port_forward(namespace=dsci_monitoring_namespace):
            successful_before, rate_limited_before, tokens_before = get_loki_usage_totals_snapshot(
                http_session=request_session_http,
                admin_token=current_client_token,
                model=logged_model,
                subscription=rate_limit_subscription,
            )

            # The subscription's token quota is small enough that a few successful calls
            # exhaust it; the remaining calls are rejected with 429. Counts are derived from
            # the observed responses because the 1-minute quota window may reset mid-loop.
            call_totals = send_non_streaming_inference_calls(
                request_session_http=request_session_http,
                model_url=usage_logs_model_url,
                headers=usage_logs_rate_limited_headers,
                model_id=request_model_id,
                logged_model=logged_model,
                call_count=USAGE_LOGS_RATE_LIMIT_MAX_CALLS,
                log_prefix="MaaS usage-logs rate-limit",
                expected_status_codes=(200, 429),
            )

            # The subscription's Limitador counters start empty, so the first call always
            # succeeds; if no 429 is observed the quota was never exhausted.
            assert call_totals.successful_calls > 0, (
                f"Expected at least one successful inference call before the token quota was "
                f"exhausted, got none in {USAGE_LOGS_RATE_LIMIT_MAX_CALLS} calls"
            )
            assert call_totals.rate_limited_calls > 0, (
                f"Token quota of {USAGE_LOGS_RATE_LIMIT_TOKENS_PER_MINUTE} per minute was not "
                f"exhausted within {USAGE_LOGS_RATE_LIMIT_MAX_CALLS} inference calls; "
                f"no rate-limited (429) call was observed"
            )

            expected_successful_requests = successful_before + call_totals.successful_calls
            expected_rate_limited_requests = rate_limited_before + call_totals.rate_limited_calls
            expected_tokens = tokens_before + call_totals.total_tokens

            wait_for_loki_usage_totals(
                http_session=request_session_http,
                admin_token=current_client_token,
                model=logged_model,
                expected_totals=(expected_successful_requests, expected_rate_limited_requests, expected_tokens),
                subscription=rate_limit_subscription,
            )
