import base64
import json
from collections.abc import Generator
from contextlib import contextmanager
from json import JSONDecodeError
from typing import Any
from urllib.parse import quote, urlparse

import requests
import structlog
from kubernetes.dynamic import DynamicClient
from kubernetes.dynamic.exceptions import NotFoundError, ResourceNotFoundError
from ocp_resources.custom_resource_definition import CustomResourceDefinition
from ocp_resources.data_science_cluster import DataScienceCluster
from ocp_resources.deployment import Deployment
from ocp_resources.endpoints import Endpoints
from ocp_resources.gateway_gateway_networking_k8s_io import Gateway
from ocp_resources.group import Group
from ocp_resources.ingress_config_openshift_io import Ingress as IngressConfig
from ocp_resources.resource import NamespacedResource, ResourceEditor
from requests import Response
from timeout_sampler import TimeoutExpiredError, TimeoutSampler, retry

from utilities.constants import (
    MAAS_GATEWAY_NAME,
    MAAS_GATEWAY_NAMESPACE,
    ApiGroups,
    DscComponents,
    Timeout,
)
from utilities.llmd_utils import get_llm_inference_url
from utilities.plugins.constant import OpenAIEnpoints, RestHeader
from utilities.resources.llm_inference_service import LLMInferenceService
from utilities.resources.maastenantconfig import MaasTenantConfig
from utilities.resources.rate_limit_policy import RateLimitPolicy
from utilities.resources.tenant import Tenant
from utilities.resources.token_rate_limit_policy import TokenRateLimitPolicy

LOGGER = structlog.get_logger(name=__name__)
MODELS_INFO = OpenAIEnpoints.MODELS_INFO
DSC_CRD_NAME = "datascienceclusters.datasciencecluster.opendatahub.io"
MAAS_TENANT_CONFIG_CRD_NAME = f"maastenantconfigs.{ApiGroups.MAAS_IO}"
LEGACY_TENANT_CRD_NAME = f"tenants.{ApiGroups.MAAS_IO}"
DEFAULT_MAAS_TENANT_NAME = "default-tenant"
MAAS_API_DEPLOYMENT_NAME = "maas-api"
MAAS_COMPONENT_HEALTH_TIMEOUT = 300
MaaSTenantResource = MaasTenantConfig | Tenant


def dsc_uses_aigateway_maas_schema(admin_client: DynamicClient) -> bool:
    """True if DSC CRD has aigateway.modelsAsAService (3.5+); else use kserve.modelsAsService."""
    crd = CustomResourceDefinition(client=admin_client, name=DSC_CRD_NAME, ensure_exists=True)
    for version in crd.instance.spec.versions:
        if not getattr(version, "storage", False):
            continue
        try:
            aigateway_properties = version["schema"]["openAPIV3Schema"]["properties"]["spec"]["properties"][
                "components"
            ]["properties"]["aigateway"]["properties"]
            models_as_a_service_property = aigateway_properties["modelsAsAService"]
        except KeyError, TypeError:
            return False
        return models_as_a_service_property is not None
    return False


def cluster_has_maas_tenant_config_crd(admin_client: DynamicClient) -> bool:
    """True if the cluster has the MaasTenantConfig CRD (3.5+)."""
    tenant_config_crd = CustomResourceDefinition(client=admin_client, name=MAAS_TENANT_CONFIG_CRD_NAME)
    return bool(tenant_config_crd.exists)


def cluster_has_legacy_tenant_crd(admin_client: DynamicClient) -> bool:
    """True if the cluster has the legacy Tenant CRD (pre-3.5)."""
    legacy_tenant_crd = CustomResourceDefinition(client=admin_client, name=LEGACY_TENANT_CRD_NAME)
    return bool(legacy_tenant_crd.exists)


def _wait_for_maas_tenant_config_exists(
    admin_client: DynamicClient,
    namespace: str,
    timeout: int = MAAS_COMPONENT_HEALTH_TIMEOUT,
) -> MaasTenantConfig:
    """Poll until the MaasTenantConfig CR exists, returning the resource.

    The MaasTenantConfig is created asynchronously after MaaS is enabled and
    may take several minutes to appear in disconnected environments.

    Args:
        admin_client: Kubernetes dynamic client.
        namespace: Namespace where the CR is expected.
        timeout: Maximum seconds to wait for the CR to appear.

    Returns:
        The MaasTenantConfig resource once it exists.

    Raises:
        TimeoutExpiredError: If the CR does not appear within *timeout*.
    """
    LOGGER.info(
        f"Waiting up to {timeout}s for MaasTenantConfig '{DEFAULT_MAAS_TENANT_NAME}' "
        f"to exist in namespace '{namespace}'"
    )
    maas_tenant_config = MaasTenantConfig(
        client=admin_client,
        name=DEFAULT_MAAS_TENANT_NAME,
        namespace=namespace,
    )
    try:
        for sample in TimeoutSampler(
            wait_timeout=timeout,
            sleep=5,
            func=lambda: maas_tenant_config.exists,
        ):
            if sample:
                LOGGER.info(f"MaasTenantConfig '{DEFAULT_MAAS_TENANT_NAME}' found in namespace '{namespace}'")
                return maas_tenant_config
    except TimeoutExpiredError:
        LOGGER.error(
            f"MaasTenantConfig '{DEFAULT_MAAS_TENANT_NAME}' did not appear in namespace "
            f"'{namespace}' within {timeout}s. Check that MaaS is enabled in the "
            f"DataScienceCluster and the maas-controller / AITenant is reconciling."
        )
        raise

    # Unreachable, but keeps mypy happy.
    raise TimeoutExpiredError(wait_timeout=timeout)


def _wait_for_tenant_exists(
    admin_client: DynamicClient,
    namespace: str,
    timeout: int = MAAS_COMPONENT_HEALTH_TIMEOUT,
) -> Tenant:
    """Poll until the legacy Tenant CR exists, returning the resource.

    Args:
        admin_client: Kubernetes dynamic client.
        namespace: Namespace where the CR is expected.
        timeout: Maximum seconds to wait for the CR to appear.

    Returns:
        The Tenant resource once it exists.

    Raises:
        TimeoutExpiredError: If the CR does not appear within *timeout*.
    """
    LOGGER.info(f"Waiting up to {timeout}s for Tenant '{DEFAULT_MAAS_TENANT_NAME}' to exist in namespace '{namespace}'")
    tenant = Tenant(
        client=admin_client,
        name=DEFAULT_MAAS_TENANT_NAME,
        namespace=namespace,
    )
    try:
        for sample in TimeoutSampler(
            wait_timeout=timeout,
            sleep=5,
            func=lambda: tenant.exists,
        ):
            if sample:
                LOGGER.info(f"Tenant '{DEFAULT_MAAS_TENANT_NAME}' found in namespace '{namespace}'")
                return tenant
    except TimeoutExpiredError:
        LOGGER.error(
            f"Tenant '{DEFAULT_MAAS_TENANT_NAME}' did not appear in namespace "
            f"'{namespace}' within {timeout}s. Check that MaaS is enabled in the "
            f"DataScienceCluster and the maas-controller is reconciling."
        )
        raise

    # Unreachable, but keeps mypy happy.
    raise TimeoutExpiredError(wait_timeout=timeout)


def get_default_maas_tenant(
    admin_client: DynamicClient,
    namespace: str,
    timeout: int = MAAS_COMPONENT_HEALTH_TIMEOUT,
) -> MaaSTenantResource:
    """Return the default MaaS tenant CR using the kind supported by the cluster.

    Polls until the CR exists (up to *timeout* seconds) because the
    MaasTenantConfig is created asynchronously after MaaS is enabled and may
    take several minutes to appear in disconnected environments.
    """
    if cluster_has_maas_tenant_config_crd(admin_client):
        return _wait_for_maas_tenant_config_exists(
            admin_client=admin_client,
            namespace=namespace,
            timeout=timeout,
        )
    if cluster_has_legacy_tenant_crd(admin_client):
        return _wait_for_tenant_exists(
            admin_client=admin_client,
            namespace=namespace,
            timeout=timeout,
        )
    raise RuntimeError(f"No MaaS tenant CRD found on cluster for namespace '{namespace}'")


def capture_maas_dsc_components_patch(
    dsc_resource: DataScienceCluster,
    uses_aigateway_maas_schema: bool,
) -> dict[str, Any] | None:
    """Capture the current MaaS-related DSC components slice for teardown restore."""
    components = dsc_resource.instance.spec.components
    if uses_aigateway_maas_schema:
        try:
            aigateway = components[DscComponents.AIGATEWAY]
            return {
                DscComponents.AIGATEWAY: {
                    "managementState": aigateway.managementState,
                    "modelsAsAService": {
                        "managementState": aigateway.modelsAsAService.managementState,
                    },
                }
            }
        except AttributeError, KeyError, TypeError:
            return None
    try:
        kserve = components[DscComponents.KSERVE]
        return {
            DscComponents.KSERVE: {
                "modelsAsService": {
                    "managementState": kserve.modelsAsService.managementState,
                },
            }
        }
    except AttributeError, KeyError, TypeError:
        return None


def restore_maas_dsc_components_patch(
    dsc_resource: DataScienceCluster,
    original_components_patch: dict[str, Any] | None,
) -> None:
    """Restore DSC MaaS components after a ResourceEditor session patch."""
    if original_components_patch is not None:
        with ResourceEditor(patches={dsc_resource: {"spec": {"components": original_components_patch}}}):
            pass


def maas_under_kserve_component_patch(
    models_as_a_service_state: str = DscComponents.ManagementState.MANAGED,
) -> dict[str, Any]:
    """Build DSC components patch for legacy MaaS under kserve (pre-3.5)."""
    return {
        DscComponents.KSERVE: {
            "modelsAsService": {"managementState": models_as_a_service_state},
        }
    }


def maas_component_patch(
    admin_client: DynamicClient,
    models_as_a_service_state: str = DscComponents.ManagementState.MANAGED,
    aigateway_state: str = DscComponents.ManagementState.MANAGED,
) -> dict[str, Any]:
    """Build a version-aware DSC components patch for enabling or disabling MaaS."""
    if dsc_uses_aigateway_maas_schema(admin_client):
        return maas_under_aigateway_component_patch(
            models_as_a_service_state=models_as_a_service_state,
            aigateway_state=aigateway_state,
        )
    return maas_under_kserve_component_patch(models_as_a_service_state=models_as_a_service_state)


def wait_for_maas_controller_ready(
    dsc_resource: DataScienceCluster,
    uses_aigateway_maas_schema: bool,
    timeout: int = Timeout.TIMEOUT_5MIN,
) -> None:
    """Wait for the MaaS controller readiness condition appropriate to the cluster version."""
    maas_ready_condition = (
        DscComponents.ConditionType.AIGATEWAY_READY
        if uses_aigateway_maas_schema
        else DscComponents.ConditionType.MODELS_AS_SERVICE_READY
    )
    dsc_resource.wait_for_condition(condition=maas_ready_condition, status="True", timeout=timeout)


def maas_dsc_maas_ready_condition(uses_aigateway_maas_schema: bool) -> str:
    """Return the DSC status condition type that signals MaaS controller readiness."""
    if uses_aigateway_maas_schema:
        return DscComponents.ConditionType.AIGATEWAY_READY
    return DscComponents.ConditionType.MODELS_AS_SERVICE_READY


def maas_dsc_already_managed_and_ready(
    dsc_resource: DataScienceCluster,
    uses_aigateway_maas_schema: bool,
) -> bool:
    """Return True when MaaS is MANAGED in DSC spec and the MaaS readiness condition is True."""
    components = dsc_resource.instance.spec.components
    if uses_aigateway_maas_schema:
        try:
            aigateway = components[DscComponents.AIGATEWAY]
            if aigateway.managementState != DscComponents.ManagementState.MANAGED:
                return False
            if aigateway.modelsAsAService.managementState != DscComponents.ManagementState.MANAGED:
                return False
        except AttributeError, KeyError, TypeError:
            return False
    else:
        try:
            kserve = components[DscComponents.KSERVE]
            if kserve.modelsAsService.managementState != DscComponents.ManagementState.MANAGED:
                return False
        except AttributeError, KeyError, TypeError:
            return False

    readiness_condition = maas_dsc_maas_ready_condition(uses_aigateway_maas_schema=uses_aigateway_maas_schema)
    for condition in dsc_resource.instance.status.conditions:
        if condition.type == readiness_condition and condition.status == "True":
            return True
    return False


@contextmanager
def maas_dsc_session_enablement(
    dsc_resource: DataScienceCluster,
    *,
    uses_aigateway_maas_schema: bool,
) -> Generator[DataScienceCluster]:
    """Enable MaaS on DSC for a session, or skip when already MANAGED and ready.

    Skips ResourceEditor and waits when the cluster already matches pipeline state.
    Restores the original DSC components slice after the session when a patch was applied.
    """
    if maas_dsc_already_managed_and_ready(
        dsc_resource=dsc_resource,
        uses_aigateway_maas_schema=uses_aigateway_maas_schema,
    ):
        LOGGER.info("DSC MaaS already MANAGED with MaaS readiness condition True; skipping DSC enable")
        yield dsc_resource
        return

    original_components_patch = capture_maas_dsc_components_patch(
        dsc_resource=dsc_resource,
        uses_aigateway_maas_schema=uses_aigateway_maas_schema,
    )
    component_patch = maas_component_patch(
        admin_client=dsc_resource.client,
        models_as_a_service_state=DscComponents.ManagementState.MANAGED,
        aigateway_state=DscComponents.ManagementState.MANAGED,
    )
    with ResourceEditor(patches={dsc_resource: {"spec": {"components": component_patch}}}):
        wait_for_maas_controller_ready(
            dsc_resource=dsc_resource,
            uses_aigateway_maas_schema=uses_aigateway_maas_schema,
        )
        yield dsc_resource
    restore_maas_dsc_components_patch(
        dsc_resource=dsc_resource,
        original_components_patch=original_components_patch,
    )


def maas_under_aigateway_component_patch(
    models_as_a_service_state: str = DscComponents.ManagementState.MANAGED,
    aigateway_state: str = DscComponents.ManagementState.MANAGED,
) -> dict[str, Any]:
    """Build DSC components patch for MaaS nested under AIGateway.

    Args:
        models_as_a_service_state: Management state for aigateway.modelsAsAService.
        aigateway_state: Management state for aigateway itself.

    Returns:
        Dict suitable for ResourceEditor under spec.components.
    """
    return {
        DscComponents.AIGATEWAY: {
            "managementState": aigateway_state,
            "modelsAsAService": {"managementState": models_as_a_service_state},
        }
    }


def host_from_ingress_domain(client) -> str:
    """Return 'maas.<ingress-domain>'"""
    ingress_config = IngressConfig(name="cluster", client=client, ensure_exists=True)
    domain = ingress_config.instance.spec.get("domain")
    assert domain, "Ingress 'cluster' missing spec.domain (ingresses.config.openshift.io)"
    return f"maas.{domain}"


def _first_ready_llmisvc(
    client,
    namespace: str = "llm",
    label_selector: str | None = None,
):
    """
    Return the first Ready LLMInferenceService in the given namespace,
    or None if none are Ready.
    """
    for service in LLMInferenceService.get(
        client=client,
        namespace=namespace,
        label_selector=label_selector,
    ):
        status = getattr(service.instance, "status", {}) or {}
        conditions = status.get("conditions", [])
        is_ready = any(
            condition.get("type") == "Ready" and condition.get("status") == "True" for condition in conditions
        )
        if is_ready:
            return service

    return None


def detect_scheme_via_llmisvc(client, namespace: str = "llm") -> str:
    """Return https for external MaaS gateway traffic.

    LLMISVC status URLs may report http; using that causes HTTP→HTTPS redirects
    that turn POST into GET.
    """
    service = _first_ready_llmisvc(client=client, namespace=namespace)
    if not service:
        return "https"

    url = get_llm_inference_url(llm_service=service)
    scheme = (urlparse(url).scheme or "").lower()
    if scheme == "http":
        LOGGER.info(
            f"detect_scheme_via_llmisvc: LLMISVC URL is http ({url}); using https to avoid HTTP→HTTPS POST→GET redirect"
        )
    return "https"


def maas_auth_headers(token: str) -> dict[str, str]:
    """Authorization header only (used for /v1/tokens with OCP user token)."""
    return {"Authorization": f"Bearer {token}"}


def mint_token(
    base_url: str,
    oc_user_token: str,
    http_session: requests.Session,
    minutes: int = 10,
) -> tuple[Response, dict]:
    """Mint a MaaS token."""
    resp = http_session.post(
        f"{base_url}/v1/tokens",
        headers=maas_auth_headers(token=oc_user_token),
        json={"ttl": f"{minutes}m"},
        timeout=60,
    )
    try:
        body = resp.json()
    except JSONDecodeError, ValueError:
        body = {}
    return resp, body


def b64url_decode(encoded_str: str) -> bytes:
    padding = "=" * (-len(encoded_str) % 4)
    padded_bytes = (encoded_str + padding).encode(encoding="utf-8")
    return base64.urlsafe_b64decode(s=padded_bytes)


@contextmanager
def create_maas_group(
    admin_client: DynamicClient,
    group_name: str,
    users: list[str] | None = None,
) -> Generator[Group]:
    """
    Create an OpenShift Group with optional users and delete it on exit.
    """
    with Group(
        client=admin_client,
        name=group_name,
        users=users or [],
        wait_for_resource=True,
    ) as group:
        LOGGER.info(f"MaaS RBAC: created group {group_name} with users {users or []}")
        yield group


def build_maas_headers(token: str) -> dict:
    """Return common MaaS headers for a given token."""
    return {
        "Authorization": f"Bearer {token}",
        **RestHeader.HEADERS,
    }


def get_maas_models_response(
    session: requests.Session,
    base_url: str,
    headers: dict,
) -> requests.Response:
    """
    Issue GET /v1/models and return the raw Response.

    Also validates the status code before returning.
    """
    models_url = f"{base_url}{MODELS_INFO}"
    resp = session.get(url=models_url, headers=headers, timeout=60)

    LOGGER.info(f"MaaS: /v1/models -> {resp.status_code} (url={models_url})")

    assert resp.status_code == 200, f"/v1/models failed: {resp.status_code} {resp.text[:200]} (url={models_url})"

    return resp


@contextmanager
def patch_llmisvc_with_maas_router(
    llm_service: LLMInferenceService,
) -> Generator[None]:
    router_spec = {
        "gateway": {"refs": [{"name": MAAS_GATEWAY_NAME, "namespace": MAAS_GATEWAY_NAMESPACE}]},
        "route": {},
    }

    patch_body = {
        "metadata": {
            "annotations": {
                "alpha.maas.opendatahub.io/tiers": "[]",
                "security.opendatahub.io/enable-auth": "true",
            }
        },
        "spec": {"router": router_spec},
    }

    with ResourceEditor(patches={llm_service: patch_body}):
        yield


def verify_chat_completions(
    request_session_http: requests.Session,
    model_url: str,
    headers: dict,
    models_list: list,
    *,
    prompt_text: str = "Hello from MaaS chat e2e test",
    max_tokens: int = 50,
    request_timeout_seconds: int = 60,
    log_prefix: str = "MaaS",
    expected_status_codes: tuple[int, ...] = (200,),
) -> Response:
    """
    Common helper to verify /v1/chat/completions responds to a simple prompt.

    - For the usual happy-path tests, leave expected_status_codes=(200,)
      and this behaves exactly as before: assert HTTP 200 and validate the
      basic response shape (choices, content, etc.).

    - For special tests (e.g. rate limiting) you can pass a tuple like
      expected_status_codes=(200, 429) and then inspect response.status_code
      in the test. Only HTTP 200 responses will have their body validated.
    """

    assert models_list, "No models returned from /v1/models"
    first_model = models_list[0]

    model_id = first_model.get("id", "")
    assert model_id, "First model from /v1/models has no 'id' field"

    payload_data = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
    }

    LOGGER.info(f"{log_prefix}: POST {model_url} with payload keys={list(payload_data.keys())}")

    response = request_session_http.post(
        url=model_url,
        headers=headers,
        json=payload_data,
        timeout=request_timeout_seconds,
    )

    LOGGER.info(f"{log_prefix}: POST {model_url} -> HTTP {response.status_code}")

    assert response.status_code in expected_status_codes, (
        f"/v1/chat/completions failed: HTTP {response.status_code} "
        f"response={response.text[:200]} (url={model_url}), "
        f"expected one of {expected_status_codes}"
    )

    if response.status_code == 200:
        response_body = response.json()
        completions_choices = response_body.get("choices", [])
        assert isinstance(completions_choices, list) and completions_choices, (
            "'choices' field missing or empty in /v1/chat/completions response"
        )

        first_choice = completions_choices[0]
        message_section = first_choice.get("message", {}) or {}
        content_text = message_section.get("content") or first_choice.get("text", "")

        assert isinstance(content_text, str) and content_text.strip(), (
            "First choice in /v1/chat/completions response has no text content"
        )

    return response


def assert_mixed_200_and_429(
    *,
    actor_label: str,
    status_codes_list: list[int],
    context: str,
    require_429: bool = True,
) -> None:
    assert status_codes_list, f"{actor_label}: no responses in {context}"

    allowed_status_codes = {200, 429}
    unexpected_status_codes = [code for code in status_codes_list if code not in allowed_status_codes]

    assert not unexpected_status_codes, (
        f"{actor_label}: unexpected HTTP status codes in {context}: {unexpected_status_codes}. "
        f"Full sequence={status_codes_list}. "
        "Likely wrong endpoint/route (404) or server/gateway issue (5xx)."
    )

    assert status_codes_list[0] == 200, (
        f"{actor_label}: expected first status 200 in {context}, got {status_codes_list[0]} "
        f"(status_codes={status_codes_list})"
    )

    if require_429:
        assert 429 in status_codes_list, f"{actor_label}: expected 429 in {context}, but saw {status_codes_list}"

        first_429_idx = status_codes_list.index(429)
        start = first_429_idx + 1
        tail_after_429 = status_codes_list[start:]

        assert 200 not in tail_after_429, (
            f"{actor_label}: saw 200 after first 429 in {context}. "
            f"First 429 at index {first_429_idx}. Full sequence={status_codes_list}"
        )


def maas_token_ratelimitpolicy_spec() -> dict[str, Any]:
    """
    Deterministic TokenRateLimitPolicy limits for MaaS tests.

    This returns only the 'limits' mapping, suitable for assigning to
    spec['limits'] on the existing TokenRateLimitPolicy.
    """
    return {
        "enterprise-user-tokens": {
            "counters": [{"expression": "auth.identity.userid"}],
            "rates": [{"limit": 240, "window": "1m"}],
            "when": [{"predicate": 'auth.identity.tier == "enterprise"'}],
        },
        "free-user-tokens": {
            "counters": [{"expression": "auth.identity.userid"}],
            "rates": [{"limit": 60, "window": "1m"}],
            "when": [{"predicate": 'auth.identity.tier == "free"'}],
        },
        "premium-user-tokens": {
            "counters": [{"expression": "auth.identity.userid"}],
            "rates": [{"limit": 120, "window": "1m"}],
            "when": [{"predicate": 'auth.identity.tier == "premium"'}],
        },
    }


def maas_ratelimitpolicy_spec() -> dict[str, Any]:
    """
    Deterministic RateLimitPolicy limits for MaaS tests.

    This returns only the 'limits' mapping, suitable for assigning to
    spec['limits'] on the existing RateLimitPolicy.
    """
    return {
        "enterprise": {
            "counters": [{"expression": "auth.identity.userid"}],
            "rates": [{"limit": 50, "window": "2m"}],
            "when": [{"predicate": 'auth.identity.tier == "enterprise"'}],
        },
        "free": {
            "counters": [{"expression": "auth.identity.userid"}],
            "rates": [{"limit": 5, "window": "1m"}],
            "when": [{"predicate": 'auth.identity.tier == "free"'}],
        },
        "premium": {
            "counters": [{"expression": "auth.identity.userid"}],
            "rates": [{"limit": 8, "window": "1m"}],
            "when": [{"predicate": 'auth.identity.tier == "premium"'}],
        },
    }


@contextmanager
def maas_gateway_rate_limits_patched(
    *,
    admin_client: DynamicClient,
    namespace: str,
    token_policy_name: str,
    request_policy_name: str,
) -> Generator[None]:
    """
    Temporarily patch ONLY `spec.limits` of the Kuadrant TokenRateLimitPolicy and
    RateLimitPolicy for MaaS tests, and restore the original state afterwards.
    """
    token_policy = TokenRateLimitPolicy(
        client=admin_client,
        name=token_policy_name,
        namespace=namespace,
        ensure_exists=True,
    )
    request_policy = RateLimitPolicy(
        client=admin_client,
        name=request_policy_name,
        namespace=namespace,
        ensure_exists=True,
    )

    LOGGER.info(f"MaaS Kuadrant: using policies {namespace}/{token_policy_name} and {namespace}/{request_policy_name}")

    LOGGER.info(f"Patching TokenRateLimitPolicy in namespace '{namespace}' via ResourceEditor")
    with ResourceEditor(patches={token_policy: {"spec": {"limits": maas_token_ratelimitpolicy_spec()}}}):
        LOGGER.info("Waiting for TokenRateLimitPolicy condition Enforced=True")
        token_policy.wait_for_condition(condition="Enforced", status="True", timeout=60)

        LOGGER.info(f"Patching RateLimitPolicy in namespace '{namespace}' via ResourceEditor")
        with ResourceEditor(patches={request_policy: {"spec": {"limits": maas_ratelimitpolicy_spec()}}}):
            LOGGER.info("Waiting for RateLimitPolicy condition Enforced=True")
            request_policy.wait_for_condition(condition="Enforced", status="True", timeout=60)
            yield

    LOGGER.info("Restored original Kuadrant policies")


def get_total_tokens(resp: Response, *, fail_if_missing: bool = False) -> int | None:
    """Extract total token usage from a MaaS response.

    The helper first checks for the `x-odhu-usage-total-tokens` response header.
    If it is missing or not parseable as an integer, the JSON body is used.

    Args:
        resp: HTTP response returned by a MaaS inference endpoint.
        fail_if_missing: If True, raise AssertionError when token usage cannot be extracted.

    Returns:
        Total token count if available, otherwise None.

    Raises:
        AssertionError: If fail_if_missing=True and token usage cannot be extracted.
    """
    header_val = resp.headers.get("x-odhu-usage-total-tokens")
    if header_val is not None:
        try:
            return int(header_val)
        except TypeError, ValueError:
            if fail_if_missing:
                raise AssertionError(
                    f"Token usage header is not parseable as int; headers={dict(resp.headers)} body={resp.text[:500]}"
                ) from None
            return None

    try:
        body: Any = resp.json()
    except ValueError:
        if fail_if_missing:
            raise AssertionError(
                f"Token usage not found: response body is not JSON; headers={dict(resp.headers)} body={resp.text[:500]}"
            ) from None
        return None

    if isinstance(body, dict):
        usage = body.get("usage")
        if isinstance(usage, dict):
            total = usage.get("total_tokens")
            if isinstance(total, int):
                return total

    if fail_if_missing:
        raise AssertionError(
            f"Token usage not found in header or JSON body; headers={dict(resp.headers)} body={resp.text[:500]}"
        )
    return None


def maas_gateway_listeners(hostname: str) -> list[dict[str, Any]]:
    return [
        {
            "name": "http",
            "hostname": hostname,
            "port": 80,
            "protocol": "HTTP",
            "allowedRoutes": {"namespaces": {"from": "All"}},
        },
        {
            "name": "https",
            "hostname": hostname,
            "port": 443,
            "protocol": "HTTPS",
            "allowedRoutes": {"namespaces": {"from": "All"}},
            "tls": {
                "mode": "Terminate",
                "certificateRefs": [{"group": "", "kind": "Secret", "name": "data-science-gateway-service-tls"}],
            },
        },
    ]


def endpoints_have_ready_addresses(
    admin_client: DynamicClient,
    namespace: str,
    name: str,
) -> bool:
    endpoints = Endpoints(
        client=admin_client,
        name=name,
        namespace=namespace,
        ensure_exists=True,
    )

    subsets = endpoints.instance.subsets
    if not subsets:
        return False

    return any(subset.addresses for subset in subsets)


def gateway_probe_reaches_maas_api(
    http_session: requests.Session,
    probe_url: str,
    request_timeout_seconds: int,
) -> tuple[bool, int, str]:
    response = http_session.get(probe_url, timeout=request_timeout_seconds)
    status_code = response.status_code
    response_text = response.text
    LOGGER.info(f"Received {status_code} response from {probe_url}, {response_text}")
    ok = status_code in (200, 401, 403)
    return ok, status_code, response_text


def revoke_token(
    base_url: str,
    oc_user_token: str,
    http_session: requests.Session,
) -> Response:
    """
    Revoke MaaS tokens for the user.
    """
    url = f"{base_url}/v1/tokens"
    resp = http_session.delete(
        url=url,
        headers=maas_auth_headers(token=oc_user_token),
        timeout=60,
    )

    assert resp.status_code in (200, 202, 204), f"revoke failed: {resp.status_code} {(resp.text or '')[:200]}"

    return resp


def create_api_key(
    base_url: str,
    ocp_user_token: str,
    request_session_http: requests.Session,
    api_key_name: str,
    request_timeout_seconds: int = 60,
    expires_in: str | None = None,
    raise_on_error: bool = True,
    subscription: str | None = None,
    ephemeral: bool = False,
    extra_headers: dict[str, str] | None = None,
) -> tuple[Response, dict[str, Any]]:
    """Create an API key via MaaS API and return (response, parsed_body).

    Args:
        base_url: MaaS API base URL.
        ocp_user_token: OCP token for auth against maas-api.
        request_session_http: HTTP session to use.
        api_key_name: Name of the API key to create.
        expires_in: Optional expiration duration string (e.g. "24h", "720h").
            When None, no expiresIn field is sent and the key does not expire.
        raise_on_error: When True (default), raises AssertionError for non-200/201
            responses. Set to False when testing error cases (e.g. 400 rejection).
        subscription: Optional MaaSSubscription name to bind at mint time.
        ephemeral: When True, marks the key as short-lived/programmatic.
        extra_headers: Optional additional HTTP headers (for example X-MaaS-Tenant).
    """
    api_keys_url = f"{base_url}/v1/api-keys"
    payload: dict[str, Any] = {"name": api_key_name}
    if expires_in is not None:
        payload["expiresIn"] = expires_in
    if subscription is not None:
        payload["subscription"] = subscription
    if ephemeral:
        payload["ephemeral"] = True

    request_headers = {"Authorization": f"Bearer {ocp_user_token}", "Content-Type": "application/json"}
    if extra_headers is not None:
        request_headers.update(extra_headers)

    response: requests.Response | None = None
    try:
        for response in TimeoutSampler(
            wait_timeout=240,
            sleep=5,
            func=request_session_http.post,
            url=api_keys_url,
            headers=request_headers,
            json=payload,
            timeout=request_timeout_seconds,
        ):
            LOGGER.info(f"create_api_key: url={api_keys_url} status={response.status_code}")
            if response.status_code in (200, 201):
                break
            if response.status_code == 403 and not (response.text or "").strip():
                LOGGER.info("create_api_key: empty 403 (Authorino propagation delay) — retrying")
                continue
            if response.status_code == 500 and "AUTH_FAILURE" in (response.text or ""):
                LOGGER.info("create_api_key: 500 AUTH_FAILURE (Authorino identity not ready) — retrying")
                continue
            break
    except TimeoutExpiredError:
        LOGGER.info(
            "create_api_key: timed out after 240s waiting for successful create (retryable empty 403 / AUTH_FAILURE)"
        )

    if response is None or response.status_code not in (200, 201):
        status = response.status_code if response is not None else "no response"
        body = response.text[:500] if response is not None else "timed out with persistent empty 403 / AUTH_FAILURE"
        if raise_on_error:
            raise AssertionError(f"api-key create failed: status={status} body={body}")
        return response, {}  # type: ignore[return-value]

    try:
        parsed_body: dict[str, Any] = json.loads(response.text)
    except json.JSONDecodeError as error:
        raise AssertionError("API key creation returned non-JSON response") from error

    api_key = parsed_body.get("key", "")
    if not isinstance(api_key, str) or not api_key.startswith("sk-"):
        raise AssertionError("No plaintext api key returned in MaaS API response")

    return response, parsed_body


def revoke_api_key(
    request_session_http: requests.Session,
    base_url: str,
    key_id: str,
    ocp_user_token: str,
    request_timeout_seconds: int = 60,
    extra_headers: dict[str, str] | None = None,
) -> tuple[Response, dict[str, Any]]:
    """Revoke an API key via MaaS API (DELETE /v1/api-keys/{id})."""
    url = f"{base_url}/v1/api-keys/{quote(key_id, safe='')}"
    request_headers = {"Authorization": f"Bearer {ocp_user_token}"}
    if extra_headers is not None:
        request_headers.update(extra_headers)
    response = request_session_http.delete(
        url=url,
        headers=request_headers,
        timeout=request_timeout_seconds,
    )
    LOGGER.info(f"revoke_api_key: url={url} key_id={key_id} status={response.status_code}")
    try:
        parsed_body: dict[str, Any] = json.loads(response.text)
    except json.JSONDecodeError as error:
        raise AssertionError(
            f"revoke_api_key returned non-JSON response: status={response.status_code} body={response.text[:200]}"
        ) from error
    return response, parsed_body


def create_and_yield_api_key_id(
    request_session_http: requests.Session,
    base_url: str,
    ocp_user_token: str,
    key_name_prefix: str,
    expires_in: str | None = None,
) -> Generator[str]:
    """Create an API key, yield its ID, and revoke it on teardown."""
    from utilities.general import generate_random_name

    key_name = f"{key_name_prefix}-{generate_random_name()}"
    _, body = create_api_key(
        base_url=base_url,
        ocp_user_token=ocp_user_token,
        request_session_http=request_session_http,
        api_key_name=key_name,
        expires_in=expires_in,
    )
    LOGGER.info(f"create_and_yield_api_key_id: created key id={body['id']} name={key_name}")
    yield body["id"]
    LOGGER.info(f"create_and_yield_api_key_id: teardown revoking key id={body['id']}")
    revoke_resp, _ = revoke_api_key(
        request_session_http=request_session_http,
        base_url=base_url,
        key_id=body["id"],
        ocp_user_token=ocp_user_token,
    )
    if revoke_resp.status_code not in (200, 404):
        raise AssertionError(
            f"Unexpected teardown status for key id={body['id']}: {revoke_resp.status_code} {revoke_resp.text[:200]}"
        )


def assert_api_key_created_ok(
    resp: Response,
    body: dict[str, Any],
    required_fields: tuple[str, ...] = ("key",),
) -> None:
    """Assert an API key creation response has a success status and expected fields."""
    assert resp.status_code in (200, 201), (
        f"Expected 200/201 for API key creation, got {resp.status_code}: {resp.text[:200]}"
    )
    for field in required_fields:
        assert field in body, f"Response must contain '{field}'"


@retry(
    wait_timeout=MAAS_COMPONENT_HEALTH_TIMEOUT,
    sleep=5,
    exceptions_dict={AssertionError: []},
    print_log=False,
)
def get_shared_maas_api_deployment(admin_client: DynamicClient, api_namespace: str) -> Deployment:
    """Look up the shared maas-api Deployment, retrying until it exists."""
    try:
        deployment = Deployment(
            client=admin_client,
            name=MAAS_API_DEPLOYMENT_NAME,
            namespace=api_namespace,
            wait_for_resource=False,
        )
        if deployment.exists:
            return deployment
    except NotFoundError, ResourceNotFoundError:
        LOGGER.debug(f"Deployment {api_namespace}/{MAAS_API_DEPLOYMENT_NAME} not found")
    raise AssertionError(f"Deployment '{MAAS_API_DEPLOYMENT_NAME}' not found in namespace '{api_namespace}'")


def wait_for_shared_maas_api_deployment_available(
    admin_client: DynamicClient,
    api_namespace: str,
    tenant_namespace: str,
    timeout: int = MAAS_COMPONENT_HEALTH_TIMEOUT,
) -> None:
    """Wait until default-tenant deployments are ready and the shared maas-api Deployment is Available."""
    maas_tenant_config = _wait_for_maas_tenant_config_exists(
        admin_client=admin_client,
        namespace=tenant_namespace,
        timeout=timeout,
    )
    maas_tenant_config.wait_for_condition(
        condition="DeploymentsAvailable",
        status="True",
        timeout=timeout,
    )

    maas_api_deployment = get_shared_maas_api_deployment(
        admin_client=admin_client,
        api_namespace=api_namespace,
    )
    maas_api_deployment.wait_for_condition(condition="Available", status="True", timeout=timeout)
    LOGGER.info(
        f"Deployment '{MAAS_API_DEPLOYMENT_NAME}' is Available in namespace '{api_namespace}' "
        f"(tenant namespace '{tenant_namespace}')"
    )


def verify_maas_gateway_programmed(gateway: Gateway, timeout: int = 300) -> None:
    """Assert that the MaaS Gateway exists and has reached Programmed=True."""
    assert gateway.exists, f"MaaS Gateway '{gateway.name}' not found in namespace '{gateway.namespace}'"
    gateway.wait_for_condition(condition="Programmed", status="True", timeout=timeout)


def verify_maas_tenant_ready(tenant_resource: NamespacedResource, timeout: int = 300) -> None:
    """Assert that the MaaS tenant CR exists and has Ready=True."""
    assert tenant_resource.exists, (
        f"{tenant_resource.kind} '{tenant_resource.name}' not found in namespace '{tenant_resource.namespace}'"
    )
    tenant_resource.wait_for_condition(condition="Ready", status="True", timeout=timeout)


def verify_maas_tenant_config_ready(maas_tenant_config: MaasTenantConfig, timeout: int = 300) -> None:
    """Assert that the MaasTenantConfig CR exists and has Ready=True."""
    verify_maas_tenant_ready(tenant_resource=maas_tenant_config, timeout=timeout)
