"""Verify subscription-scoped Limitador counters after governed MaaS traffic."""

from collections.abc import Generator
from typing import Any

import portforward
import pytest
import requests
from kubernetes.dynamic import DynamicClient
from ocp_resources.dsc_initialization import DSCInitialization
from ocp_resources.maas_subscription import MaaSSubscription
from ocp_resources.service import Service
from ocp_resources.service_monitor import ServiceMonitor
from timeout_sampler import TimeoutSampler

from tests.ai_gateway.models_as_a_service.observability.constants import (
    METRICS_POLL_TIMEOUT,
    USAGE_LOGS_RATE_LIMIT_MAX_CALLS,
    USAGE_LOGS_RATE_LIMIT_TOKENS_PER_MINUTE,
    limitador_scrape_target_up_query,
)
from tests.ai_gateway.models_as_a_service.observability.utils import send_non_streaming_inference_calls

COUNTER_NAMES = ("authorized_calls_total", "authorized_hits_total", "limited_calls_total")


@pytest.fixture
def maas_metrics_thanos(
    admin_client: DynamicClient,
    kubconfig_filepath: str,
    maas_monitoring_namespace: str,
    dsci_resource: DSCInitialization,
    limitador_service_monitor: ServiceMonitor,
    limitador_deployed: None,
) -> Generator[tuple[requests.Session, str]]:
    """Connect to the RHOAI Thanos service for unfiltered PromQL queries."""
    dsci_resource.wait_for_condition(condition="MonitoringStackAvailable", status="True", timeout=600)
    service = Service(
        client=admin_client,
        name="thanos-querier-data-science-thanos-querier",
        namespace=maas_monitoring_namespace,
    )
    service.wait(timeout=300)
    with (
        portforward.forward(
            namespace=maas_monitoring_namespace,
            pod_or_service=service.name,
            from_port=0,
            to_port=10902,
            config_path=kubconfig_filepath,
            bind_ip="127.0.0.1",
            waiting=2,
        ) as forwarder,
        requests.Session() as session,
    ):
        session.trust_env = False
        endpoint = f"http://127.0.0.1:{forwarder.from_port}/api/v1/query"
        for samples in TimeoutSampler(
            wait_timeout=METRICS_POLL_TIMEOUT,
            sleep=10,
            func=_query_metrics,
            session=session,
            endpoint=endpoint,
            query=f"max({limitador_scrape_target_up_query()})",
        ):
            if samples and float(samples[0]["value"][1]) > 0:
                break
        else:
            pytest.fail("Limitador scrape target did not become healthy in RHOAI Thanos")
        yield session, endpoint


def _query_metrics(session: requests.Session, endpoint: str, query: str) -> list[dict[str, Any]]:
    """Return a complete Thanos instant vector for a PromQL expression."""
    response = session.get(
        url=endpoint,
        params={"query": query, "partial_response": "false"},
        timeout=30,
        allow_redirects=False,
    )
    response.raise_for_status()
    result = response.json()
    assert result.get("status") == "success", f"Thanos rejected query {query}"
    assert not result.get("warnings"), f"Thanos returned partial results for {query}"
    assert result["data"]["resultType"] == "vector", "Expected an instant vector from Thanos"
    return result["data"]["result"]


def _counter_snapshot(session: requests.Session, endpoint: str, subscription: str) -> dict[str, float]:
    """Sum each Limitador counter for one dedicated subscription."""
    values = {}
    for counter_name in COUNTER_NAMES:
        samples = _query_metrics(
            session=session,
            endpoint=endpoint,
            query=f'sum({counter_name}{{subscription="{subscription}"}})',
        )
        values[counter_name] = float(samples[0]["value"][1]) if samples else 0.0
    return values


@pytest.mark.usefixtures(
    "maas_inference_service_tinyllama_modelcar",
    "maas_auth_policy_tinyllama_modelcar",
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
    maas_metrics_thanos: tuple[requests.Session, str],
) -> None:
    """Given a subscription with a small token quota and healthy Limitador scraping,
    when governed inference succeeds and then receives HTTP 429 responses,
    then its authorized calls, authorized hits, and limited calls rise in Thanos.
    """
    metrics_session, endpoint = maas_metrics_thanos
    subscription = usage_logs_rate_limit_subscription.name
    before = _counter_snapshot(session=metrics_session, endpoint=endpoint, subscription=subscription)

    successful_calls, rate_limited_calls, _ = send_non_streaming_inference_calls(
        request_session_http=request_session_http,
        model_url=usage_logs_model_url,
        headers=usage_logs_rate_limited_headers,
        model_id=request_model_id,
        logged_model=logged_model,
        call_count=USAGE_LOGS_RATE_LIMIT_MAX_CALLS,
        log_prefix="MaaS Limitador metrics",
        expected_status_codes=(200, 429),
    )
    assert successful_calls > 0, "No successful inference request was observed"
    assert rate_limited_calls > 0, (
        f"The {USAGE_LOGS_RATE_LIMIT_TOKENS_PER_MINUTE} tokens/minute quota did not produce HTTP 429"
    )

    after = before
    for after in TimeoutSampler(
        wait_timeout=METRICS_POLL_TIMEOUT,
        sleep=10,
        func=_counter_snapshot,
        session=metrics_session,
        endpoint=endpoint,
        subscription=subscription,
    ):
        if (
            after["authorized_calls_total"] > before["authorized_calls_total"]
            and after["authorized_hits_total"] > before["authorized_hits_total"]
            and after["limited_calls_total"] >= before["limited_calls_total"] + rate_limited_calls
        ):
            break

    assert after["authorized_calls_total"] > before["authorized_calls_total"], (
        f"authorized_calls_total did not increase for {subscription}: {before} -> {after}"
    )
    assert after["authorized_hits_total"] > before["authorized_hits_total"], (
        f"authorized_hits_total did not increase for {subscription}: {before} -> {after}"
    )
    assert after["limited_calls_total"] >= before["limited_calls_total"] + rate_limited_calls, (
        f"limited_calls_total did not reflect {rate_limited_calls} HTTP 429 responses for {subscription}: "
        f"{before} -> {after}"
    )
