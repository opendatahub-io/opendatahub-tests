"""Verify subscription-scoped Limitador counters after governed MaaS traffic."""

import pytest
import requests
from ocp_resources.maas_subscription import MaaSSubscription
from ocp_utilities.monitoring import Prometheus

from tests.ai_gateway.models_as_a_service.observability.constants import (
    METRICS_POLL_TIMEOUT,
    USAGE_LOGS_RATE_LIMIT_MAX_CALLS,
    USAGE_LOGS_RATE_LIMIT_TOKENS_PER_MINUTE,
    limitador_scrape_target_up_query,
)
from tests.ai_gateway.models_as_a_service.observability.utils import send_non_streaming_inference_calls
from utilities.monitoring import get_metrics_value, validate_metrics_field

COUNTER_NAMES = ("authorized_calls_total", "authorized_hits_total", "limited_calls_total")


def _counter_query(counter_name: str, subscription: str) -> str:
    """Build a PromQL query summing one Limitador counter for a subscription."""
    return f'sum({counter_name}{{subscription="{subscription}"}})'


def _counter_snapshot(prometheus: Prometheus, subscription: str) -> dict[str, float]:
    """Read each Limitador counter for one dedicated subscription, treating absent series as zero."""
    snapshot = {}
    for counter_name in COUNTER_NAMES:
        query = _counter_query(counter_name=counter_name, subscription=subscription)
        snapshot[counter_name] = float(get_metrics_value(prometheus=prometheus, metrics_query=query) or 0)
    return snapshot


@pytest.mark.usefixtures(
    "maas_inference_service_tinyllama_modelcar",
    "maas_auth_policy_tinyllama_modelcar",
    "limitador_service_monitor",
    "limitador_deployed",
)
@pytest.mark.tier2
@pytest.mark.metrics
@pytest.mark.slow
def test_subscription_limitador_counters_after_inference(
    request_session_http: requests.Session,
    usage_logs_model_url: str,
    usage_logs_rate_limited_headers: dict,
    usage_logs_rate_limit_subscription: MaaSSubscription,
    request_model_id: str,
    logged_model: str,
    maas_observability_prometheus: Prometheus,
) -> None:
    """Given a subscription with a small token quota and healthy Limitador scraping,
    when governed inference succeeds and then receives HTTP 429 responses,
    then its authorized calls, authorized hits, and limited calls rise in Thanos.
    """
    subscription = usage_logs_rate_limit_subscription.name
    validate_metrics_field(
        prometheus=maas_observability_prometheus,
        metrics_query=f"max({limitador_scrape_target_up_query()})",
        expected_value=1,
        greater_than=True,
        timeout=METRICS_POLL_TIMEOUT,
    )
    before = _counter_snapshot(prometheus=maas_observability_prometheus, subscription=subscription)

    call_totals = send_non_streaming_inference_calls(
        request_session_http=request_session_http,
        model_url=usage_logs_model_url,
        headers=usage_logs_rate_limited_headers,
        model_id=request_model_id,
        logged_model=logged_model,
        call_count=USAGE_LOGS_RATE_LIMIT_MAX_CALLS,
        log_prefix="MaaS Limitador metrics",
        expected_status_codes=(200, 429),
    )
    successful_calls = call_totals.successful_calls
    rate_limited_calls = call_totals.rate_limited_calls
    assert successful_calls > 0, "No successful inference request was observed"
    assert rate_limited_calls > 0, (
        f"The {USAGE_LOGS_RATE_LIMIT_TOKENS_PER_MINUTE} tokens/minute quota did not produce HTTP 429"
    )

    # Counters are integers, so ">= before + 1" means "strictly increased".
    expected_minimums = {
        "authorized_calls_total": before["authorized_calls_total"] + 1,
        "authorized_hits_total": before["authorized_hits_total"] + 1,
        "limited_calls_total": before["limited_calls_total"] + rate_limited_calls,
    }
    for counter_name, expected_minimum in expected_minimums.items():
        validate_metrics_field(
            prometheus=maas_observability_prometheus,
            metrics_query=_counter_query(counter_name=counter_name, subscription=subscription),
            expected_value=expected_minimum,
            greater_than=True,
            timeout=METRICS_POLL_TIMEOUT,
        )
