"""Constants for MaaS observability integration tests."""

import uuid

MAAS_CONFIG_NAME: str = "default"

LIMITADOR_SERVICE_MONITOR_NAME: str = "limitador-metrics"
LIMITADOR_APP_LABEL: str = "limitador"
LIMITADOR_METRICS_PATH: str = "/metrics"
LIMITADOR_METRICS_PORT: str = "http"
DEFAULT_LIMITADOR_SCRAPE_INTERVAL: str = "30s"
LIMITADOR_SCRAPE_LABEL: str = "monitoring.opendatahub.io/scrape"
LIMITADOR_SCRAPE_LABEL_VALUE: str = "true"

USAGE_LOGS_ENVOY_FILTER_NAME: str = "maas-model-access-logs"
USAGE_LOGS_COLLECTOR_NAME: str = "usage-logs"
USAGE_LOGS_CRB_NAME: str = "usage-collector-application-logs-write"

LIMITADOR_UP_METRIC_QUERY: str = "limitador_up"
RHOAI_THANOS_QUERIER_ROUTE_NAME: str = "data-science-thanos-querier-route"

SERVICE_MONITOR_CRD_NAME: str = "servicemonitors.monitoring.coreos.com"
OTEL_COLLECTOR_CRD_NAME: str = "opentelemetrycollectors.opentelemetry.io"

LIMITADOR_DEPLOYMENT_NAMESPACES: tuple[str, ...] = (
    "kuadrant-system",
    "rh-connectivity-link",
)

METRICS_POLL_TIMEOUT: int = 240
# Bound each Thanos querier HTTP call: an unresponsive route or kube-rbac-proxy would otherwise hang
# a metric read past the poll timeout that is supposed to cap it. Kept well under METRICS_POLL_TIMEOUT
# so a timed-out call is retried by the sampler instead of being the whole wait.
PROMETHEUS_HTTP_CONNECT_TIMEOUT: float = 10
PROMETHEUS_HTTP_READ_TIMEOUT: float = 60
LIMITADOR_SERVICE_MONITOR_WAIT_TIMEOUT: int = 120
USAGE_LOGGING_RESOURCES_WAIT_TIMEOUT: int = 120
LIMITADOR_SCRAPE_INTERVAL_TEST_VALUE: str = "1m"
# The RHOAI observability stack may still be rolling out when this test starts; bound the wait
# instead of failing on the first check.
THANOS_QUERIER_ROUTE_WAIT_TIMEOUT: int = 120

# --- Usage logs stored in the odh-observability LokiStack ---
MONITORING_CRD_NAME: str = "monitorings.services.platform.opendatahub.io"
LOKI_STACK_CRD_NAME: str = "lokistacks.loki.grafana.com"
LOKI_GATEWAY_SERVICE_NAME: str = "data-science-usage-logs-lokistack-gateway-http"
LOKI_GATEWAY_SERVICE_PORT: int = 8080
LOKI_QUERY_LOCAL_PORT: int = 8108
LOKI_QUERY_TENANT: str = "application"
LOKI_QUERY_PATH: str = f"/api/logs/v1/{LOKI_QUERY_TENANT}/loki/api/v1/query"
LOKI_QUERY_URL: str = f"https://localhost:{LOKI_QUERY_LOCAL_PORT}{LOKI_QUERY_PATH}"
LOKI_QUERY_RANGE_WINDOW: str = "1h"
MONITORING_API_VERSION: str = "services.platform.opendatahub.io/v1alpha1"
MONITORING_INSTANCE_NAME: str = "default-monitoring"
# Usage-logs Loki readiness (separate from platform log-forwarding LokiStackAvailable on DSCI).
MONITORING_USAGE_LOGS_LOKI_CONDITION: str = "UsageLogsLokiStackAvailable"
# Older odh-observability releases reported usage-logs Loki readiness on Monitoring LokiStackAvailable.
MONITORING_LEGACY_LOKI_CONDITION: str = "LokiStackAvailable"
# odh-observability projects the Monitoring CR's usage-logs conditions onto DSCI.status.conditions.
DSCI_USAGE_LOGS_CONDITIONS: tuple[str, ...] = ("Ready", "UsageLogsCollectorAvailable")
DSCI_USAGE_LOGS_PIPELINE_CONDITIONS: tuple[str, ...] = (
    "MonitoringReady",
    "MonitoringStackAvailable",
    "UsageLogsCollectorAvailable",
)
DSCI_USAGE_LOGS_CONDITIONS_WAIT_TIMEOUT: int = 600
# DSCI reporting the usage-logs conditions True does not mean the pipeline is settled: the
# odh-observability Monitoring reconciler periodically re-applies its desired state, and a
# LokiStack component rollout landing right after readiness can still flip it to not-ready and
# tear down the usage-logs collector for a few minutes before recreating it (RHOAIENG-99404-
# adjacent churn, not a one-off). Waiting out a window at least as long as that churn's observed
# recovery time before sending test traffic avoids false failures from records dropped during a
# collector teardown/recreate that started moments after this fixture declared the pipeline ready.
USAGE_LOGS_PIPELINE_SETTLE_PERIOD: int = 180
USAGE_LOGS_PROPAGATION_TIMEOUT: int = 300
USAGE_LOGS_PROPAGATION_SLEEP: int = 15
USAGE_LOGS_INFERENCE_CALLS: int = 3
# Fixed, intentionally long prompt reused verbatim by usage-log tests that need a vLLM
# automatic-prefix-caching hit on the 2nd+ identical call: long enough to span at least one full
# KV-cache block so the cache credits whole blocks. vLLM's CPU backend defaults to a 128-token
# block_size (vs. 16 on GPU backends); a shorter prompt tokenizes under that threshold and never
# gets a cache hit credited no matter how many identical calls are sent. Repeating the sentence
# keeps prompt_tokens comfortably above 128 (verified ~177 tokens with the TinyLlama tokenizer).
USAGE_LOGS_CACHE_HIT_PROMPT: str = (
    "This is a fixed, repeated prompt used by the MaaS usage-logs tests to deterministically "
    "trigger a vLLM automatic prefix-cache hit on the second and later identical inference calls. "
) * 4


def build_cache_hit_prompt() -> str:
    """Build a prompt unique to one test, so its first call is a cache miss that writes new cache blocks.

    A random nonce at the very start changes every block's prefix hash, so blocks cached by an earlier
    test (or run) on the same vLLM pod cannot be reused. The first call then reports
    usage.prompt_tokens_details.created_cache_tokens > 0, and identical later calls report cached_tokens > 0.
    """
    return f"[{uuid.uuid4().hex}] {USAGE_LOGS_CACHE_HIT_PROMPT}"


# Token quota of the dedicated rate-limit subscription: small enough to be exhausted within a
# few inference calls, so the gateway starts rejecting requests with HTTP 429.
USAGE_LOGS_RATE_LIMIT_TOKENS_PER_MINUTE: int = 16
USAGE_LOGS_RATE_LIMIT_MAX_CALLS: int = 10

LOKI_SERVICE_NAME_LABEL: str = "service_name"
LOKI_MODEL_LABEL: str = "model"
LOKI_SUBSCRIPTION_LABEL: str = "subscription"
LOKI_RESPONSE_TYPE_LABEL: str = "response_type"
LOKI_RESPONSE_TYPE_HIT: str = "hit"
LOKI_RESPONSE_TYPE_RATE_LIMIT: str = "rate_limit"
USAGE_LOGS_SERVICE_NAME: str = "models-as-a-service"

# SeaweedFS S3 backend backing the LokiStack object storage
USAGE_LOGS_SEAWEEDFS_NAME: str = "usage-logs-seaweedfs"
USAGE_LOGS_SEAWEEDFS_FILER_CONFIG_NAME: str = f"{USAGE_LOGS_SEAWEEDFS_NAME}-filer-config"
USAGE_LOGS_SEAWEEDFS_CREDENTIALS_SECRET_NAME: str = f"{USAGE_LOGS_SEAWEEDFS_NAME}-credentials"
LOKI_S3_SECRET_NAME: str = "usage-logs-loki-s3"
LOKI_S3_BUCKET_NAME: str = "usage-logs"
LOKI_S3_REGION: str = "us-east-1"

# Multi-tenant usage-log E2E (RHOAIENG-99404)
USAGE_LOGS_TENANCY_PROXY_DEPLOYMENT: str = "usage-logs-tenancy-proxy"
USAGE_LOGS_TENANCY_PROXY_PORT: int = 8443
USAGE_LOGS_TENANCY_PROXY_LOCAL_PORT: int = 8109
USAGE_LOGS_MULTITENANT_QUERY_LOOKBACK: str = "30m"


def loki_usage_requests_query(model: str) -> str:
    """Build a LogQL query counting usage-logged inference requests for a model."""
    return (
        f'sum(count_over_time({{{LOKI_SERVICE_NAME_LABEL}="{USAGE_LOGS_SERVICE_NAME}", '
        f'{LOKI_MODEL_LABEL}="{model}"}}[{LOKI_QUERY_RANGE_WINDOW}]))'
    )


def loki_usage_successful_requests_query(model: str) -> str:
    """Build a LogQL query counting usage-logged successful (hit) inference requests for a model."""
    return (
        f'sum(count_over_time({{{LOKI_SERVICE_NAME_LABEL}="{USAGE_LOGS_SERVICE_NAME}", '
        f'{LOKI_MODEL_LABEL}="{model}", {LOKI_RESPONSE_TYPE_LABEL}="{LOKI_RESPONSE_TYPE_HIT}"}}'
        f"[{LOKI_QUERY_RANGE_WINDOW}]))"
    )


def loki_usage_tokens_query(model: str) -> str:
    """Build a LogQL query summing usage-logged total tokens for a model's successful responses."""
    return _loki_usage_token_field_query(model=model, field_name="tokens_total")


def loki_usage_prompt_tokens_query(model: str) -> str:
    """Build a LogQL query summing usage-logged prompt (input) tokens for a model's successful responses."""
    return _loki_usage_token_field_query(model=model, field_name="tokens_prompt")


def loki_usage_completion_tokens_query(model: str) -> str:
    """Build a LogQL query summing usage-logged completion (output) tokens for a model's successful responses."""
    return _loki_usage_token_field_query(model=model, field_name="tokens_completion")


def loki_usage_cached_tokens_query(model: str) -> str:
    """Build a LogQL query summing usage-logged cached (prefix-reuse) tokens for a model's successful responses."""
    return _loki_usage_token_field_query(model=model, field_name="tokens_cached")


def loki_usage_cache_write_tokens_query(model: str) -> str:
    """Build a LogQL query summing usage-logged cache-write tokens for a model's successful responses."""
    return _loki_usage_token_field_query(model=model, field_name="tokens_cache_write")


def _loki_usage_token_field_query(model: str, field_name: str) -> str:
    """Build a LogQL query summing a token-count field for a model's successful (hit) responses."""
    return (
        f'sum(sum_over_time({{{LOKI_SERVICE_NAME_LABEL}="{USAGE_LOGS_SERVICE_NAME}", '
        f'{LOKI_MODEL_LABEL}="{model}", {LOKI_RESPONSE_TYPE_LABEL}="{LOKI_RESPONSE_TYPE_HIT}"}} '
        f"| unwrap {field_name} [{LOKI_QUERY_RANGE_WINDOW}]))"
    )


# Deliberately not filtered by model: a rate-limited call is rejected by the gateway before a
# model response exists, so its `model` label is not guaranteed to match the served model name
# the hit/tokens queries key on. Scope comes from response_type plus the subscription label,
# which the gateway access log takes from the API key's subscription (X-MaaS-Subscription) and
# populates for rejected requests too. The subscription name is unique per test, so unrelated
# 429s in the LokiStack are excluded.
def loki_usage_rate_limited_requests_query(subscription: str) -> str:
    """Build a LogQL query counting usage-logged rate-limited (429) inference requests for a subscription."""
    return (
        f'sum(count_over_time({{{LOKI_SERVICE_NAME_LABEL}="{USAGE_LOGS_SERVICE_NAME}", '
        f'{LOKI_SUBSCRIPTION_LABEL}="{subscription}", '
        f'{LOKI_RESPONSE_TYPE_LABEL}="{LOKI_RESPONSE_TYPE_RATE_LIMIT}"}}'
        f"[{LOKI_QUERY_RANGE_WINDOW}]))"
    )


def limitador_scrape_target_up_query() -> str:
    """Build a PromQL query that confirms Limitador metrics are scraped."""
    namespaces = "|".join(LIMITADOR_DEPLOYMENT_NAMESPACES)
    return f'{LIMITADOR_UP_METRIC_QUERY}{{k8s_namespace_name=~"{namespaces}"}}'
