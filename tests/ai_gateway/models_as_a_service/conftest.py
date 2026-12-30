import base64
from collections.abc import Generator
from contextlib import ExitStack
from copy import deepcopy
from typing import Any

import pytest
import requests
import structlog
from kubernetes.dynamic import DynamicClient
from ocp_resources.config_map import ConfigMap
from ocp_resources.data_science_cluster import DataScienceCluster
from ocp_resources.deployment import Deployment
from ocp_resources.gateway_gateway_networking_k8s_io import Gateway
from ocp_resources.infrastructure import Infrastructure
from ocp_resources.maas_auth_policy import MaaSAuthPolicy
from ocp_resources.maas_model_ref import MaaSModelRef
from ocp_resources.maas_subscription import MaaSSubscription
from ocp_resources.namespace import Namespace
from ocp_resources.oauth import OAuth
from ocp_resources.resource import ResourceEditor
from ocp_resources.role_binding import RoleBinding
from ocp_resources.secret import Secret
from ocp_resources.service import Service
from ocp_resources.service_account import ServiceAccount
from pytest import FixtureRequest
from pytest_testconfig import config as py_config
from timeout_sampler import TimeoutSampler

from tests.ai_gateway.models_as_a_service.maas_api_key.utils import (
    MAAS_AUTH_POLICY_FIXTURE_NAMES,
    MAAS_GATEWAY_AUTH_POLICY_NAME,
    wait_for_auth_policy_accepted,
)
from tests.ai_gateway.models_as_a_service.maas_subscription.utils import (
    MAAS_SUBSCRIPTION_NAMESPACE,
    create_maas_subscription,
    patch_llmisvc_with_maas_router_and_tiers,
)
from tests.ai_gateway.models_as_a_service.observability.utils import get_maas_config_default
from tests.ai_gateway.models_as_a_service.utils import (
    AIGATEWAY_GATEWAY_CLASS_NAME,
    AITENANT_INFRA_NAMESPACE,
    MAAS_API_DEPLOYMENT_WAIT_SECONDS,
    build_maas_headers,
    capture_maas_dsc_components_patch,
    create_maas_group,
    detect_scheme_via_llmisvc,
    dsc_uses_aigateway_maas_schema,
    endpoints_have_ready_addresses,
    gateway_probe_reaches_maas_api,
    get_maas_models_response,
    get_total_tokens,
    host_from_ingress_domain,
    maas_component_patch,
    maas_gateway_external_route,
    maas_gateway_listeners,
    maas_gateway_rate_limits_patched,
    maas_http_session,
    mint_token,
    patch_llmisvc_with_maas_router,
    restore_maas_dsc_components_patch,
    revoke_token,
    verify_chat_completions,
    wait_for_authorino_auth_path,
    wait_for_maas_api_deployment,
    wait_for_maas_controller_ready,
)
from utilities.constants import (
    MAAS_GATEWAY_NAME,
    MAAS_GATEWAY_NAMESPACE,
    MAAS_RATE_LIMIT_POLICY_NAME,
    MAAS_TOKEN_RATE_LIMIT_POLICY_NAME,
    DscComponents,
    ModelStorage,
)
from utilities.general import generate_random_name, wait_for_oauth_openshift_deployment
from utilities.image_constants import SharedImages
from utilities.infra import (
    create_ns,
    current_kube_context,
    get_openshift_token,
    login_with_user_password,
    restore_admin_kube_context,
    s3_endpoint_secret,
)
from utilities.llmd_utils import create_llmisvc
from utilities.logger import RedactedString
from utilities.plugins.constant import OpenAIEnpoints
from utilities.resources.authorino import Authorino
from utilities.resources.llm_inference_service import LLMInferenceService
from utilities.resources.maas_config import Config as MaaSConfig
from utilities.resources.rate_limit_policy import RateLimitPolicy
from utilities.resources.token_rate_limit_policy import TokenRateLimitPolicy
from utilities.user_utils import UserTestSession, create_htpasswd_file, wait_for_user_creation

LOGGER = structlog.get_logger(name=__name__)
MODELS_INFO = OpenAIEnpoints.MODELS_INFO
CHAT_COMPLETIONS = OpenAIEnpoints.CHAT_COMPLETIONS

MAAS_FREE_GROUP = "tier-free-users"
MAAS_PREMIUM_GROUP = "tier-premium-users"


@pytest.fixture(scope="session")
def aitenant_infra_namespace(admin_client: DynamicClient) -> str:
    """Return the infra namespace where AITenant objects are created."""
    infra_namespace = Namespace(client=admin_client, name=AITENANT_INFRA_NAMESPACE, ensure_exists=True)
    assert infra_namespace.exists, (
        f"Infra namespace '{AITENANT_INFRA_NAMESPACE}' not found — required for AITenant tests"
    )
    return AITENANT_INFRA_NAMESPACE


@pytest.fixture(scope="session")
def request_session_http() -> Generator[requests.Session]:
    """HTTP session for gateways that may not present a matching certificate."""
    with maas_http_session(verify=False) as session:
        session.headers.update({"User-Agent": "odh-maas-billing-tests/1"})
        yield session


@pytest.fixture(scope="class")
def maas_unprivileged_model_namespace(
    unprivileged_client: DynamicClient,
    admin_client: DynamicClient,
    non_admin_user_password: tuple[str, RedactedString] | None,
) -> Generator[Namespace, Any, Any]:
    """Model namespace for MaaS tests, reusing an existing "llm" namespace when present.

    The MaaS sample deployment (docs/samples/models) installs simulated models in an "llm"
    namespace. A ProjectRequest for an existing project fails with 409, and tearing down a
    namespace the fixtures did not create would delete that content, so reuse it instead.
    A ProjectRequest grants its requester admin in the namespace it creates; a reused
    namespace has no such binding, so grant the test user equivalent access explicitly.
    """
    existing_ns = Namespace(client=admin_client, name="llm")
    if existing_ns.exists:
        LOGGER.info("Namespace llm already exists, reusing it")
        if not non_admin_user_password:
            yield existing_ns
        else:
            with RoleBinding(
                client=admin_client,
                name=generate_random_name(prefix="maas-llm-admin"),
                namespace=existing_ns.name,
                role_ref_name="admin",
                role_ref_kind="ClusterRole",
                subjects_kind="User",
                subjects_name=non_admin_user_password[0],
                teardown=True,
            ):
                yield existing_ns
    else:
        with create_ns(name="llm", unprivileged_client=unprivileged_client, admin_client=admin_client) as ns:
            yield ns


@pytest.fixture(scope="class")
def maas_models_endpoint_s3_secret(
    unprivileged_client: DynamicClient,
    maas_unprivileged_model_namespace: Namespace,
    aws_access_key_id: str,
    aws_secret_access_key: str,
    models_s3_bucket_name: str,
    models_s3_bucket_region: str,
    models_s3_bucket_endpoint: str,
) -> Generator[Secret, Any, Any]:
    """MaaS-specific version of models_endpoint_s3_secret using maas_unprivileged_model_namespace."""
    with s3_endpoint_secret(
        client=unprivileged_client,
        name="models-bucket-secret",
        namespace=maas_unprivileged_model_namespace.name,
        aws_access_key=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        aws_s3_region=models_s3_bucket_region,
        aws_s3_bucket=models_s3_bucket_name,
        aws_s3_endpoint=models_s3_bucket_endpoint,
    ) as secret:
        yield secret


@pytest.fixture(scope="class")
def maas_model_service_account(
    unprivileged_client: DynamicClient, maas_models_endpoint_s3_secret: Secret
) -> Generator[ServiceAccount, Any, Any]:
    """MaaS-specific version of model_service_account using maas_models_endpoint_s3_secret.

    The name is unique per fixture instance so reruns against the reused "llm" namespace never
    collide with a pre-existing models-bucket-sa, and only the service account created here is
    torn down. Consumers use ``maas_model_service_account.name``, so the name stays opaque to them.
    """
    with ServiceAccount(
        client=unprivileged_client,
        namespace=maas_models_endpoint_s3_secret.namespace,
        name=generate_random_name(prefix="maas-models-bucket-sa"),
        secrets=[{"name": maas_models_endpoint_s3_secret.name}],
    ) as sa:
        yield sa


@pytest.fixture(scope="class")
def minted_token(
    request_session_http: requests.Session,
    base_url: str,
    current_client_token: str,
    maas_controller_enabled_latest: None,
    maas_gateway_api: None,
    maas_request_ratelimit_policy: None,
    maas_api_gateway_reachable: None,
) -> str:
    """Mint a MaaS token once per test class and reuse it."""
    resp, body = mint_token(
        base_url=base_url,
        oc_user_token=current_client_token,
        minutes=30,
        http_session=request_session_http,
    )
    LOGGER.info(f"Mint token response status={resp.status_code}")
    assert resp.status_code in (200, 201), f"mint failed: {resp.status_code} {resp.text[:200]}"
    token = body.get("token", "")
    assert isinstance(token, str) and len(token) > 10, f"no usable token in response: {body}"
    LOGGER.info(f"Minted MaaS token len={len(token)}")
    return token


@pytest.fixture(scope="class")
def base_url(maas_host: str) -> str:
    """Return the externally reachable MaaS API URL."""
    return f"https://{maas_host}/maas-api"


@pytest.fixture(scope="class")
def model_url(
    maas_scheme: str,
    maas_host: str,
    admin_client: DynamicClient,
    maas_inference_service_tinyllama: LLMInferenceService,
) -> str:
    deployment = maas_inference_service_tinyllama.name
    url = f"{maas_scheme}://{maas_host}/llm/{deployment}{CHAT_COMPLETIONS}"
    LOGGER.info(f"MaaS: constructed model_url={url} (deployment={deployment})")
    return url


@pytest.fixture(scope="class")
def maas_headers(minted_token: str) -> dict:
    return build_maas_headers(token=minted_token)


@pytest.fixture(scope="class")
def maas_models(
    request_session_http: requests.Session,
    base_url: str,
    maas_headers: dict,
    maas_inference_service_tinyllama: LLMInferenceService,
    maas_gateway_api: None,
    maas_request_ratelimit_policy: None,
    maas_token_ratelimit_policy: None,
):
    resp = get_maas_models_response(
        session=request_session_http,
        base_url=base_url,
        headers=maas_headers,
    )

    models = resp.json().get("data", [])
    assert models, "no models available"
    return models


@pytest.fixture(scope="session")
def maas_api_server_url(admin_client: DynamicClient) -> str:
    """
    Get cluster API server URL.
    """
    infrastructure = Infrastructure(client=admin_client, name="cluster", ensure_exists=True)
    return infrastructure.instance.status.apiServerURL


@pytest.fixture(scope="session")
def maas_user_credentials_both() -> dict[str, str]:
    """
    Randomized FREE and PREMIUM usernames/passwords plus a shared
    htpasswd Secret and IDP name for MaaS RBAC tests.
    """
    random_suffix = generate_random_name()

    return {
        "free_user": f"maas-free-user-{random_suffix}",
        "free_pass": f"maas-free-password-{random_suffix}",
        "premium_user": f"maas-premium-user-{random_suffix}",
        "premium_pass": f"maas-premium-password-{random_suffix}",
        "idp_name": f"maas-htpasswd-idp-{random_suffix}",
        "secret_name": f"maas-htpasswd-secret-{random_suffix}",
    }


@pytest.fixture(scope="session")
def maas_htpasswd_files(
    maas_user_credentials_both: dict[str, str],
) -> Generator[tuple[str, str, str, str]]:
    """
    Create per-user htpasswd files for FREE and PREMIUM users and return
    their file paths + base64 contents.

    Cleanup of the temp files happens at teardown.
    """
    free_username = maas_user_credentials_both["free_user"]
    free_password = maas_user_credentials_both["free_pass"]
    premium_username = maas_user_credentials_both["premium_user"]
    premium_password = maas_user_credentials_both["premium_pass"]

    free_htpasswd_file_path, free_htpasswd_b64 = create_htpasswd_file(
        username=free_username,
        password=free_password,
    )
    premium_htpasswd_file_path, premium_htpasswd_b64 = create_htpasswd_file(
        username=premium_username,
        password=premium_password,
    )

    try:
        yield (
            free_htpasswd_file_path,
            free_htpasswd_b64,
            premium_htpasswd_file_path,
            premium_htpasswd_b64,
        )
    finally:
        free_htpasswd_file_path.unlink(missing_ok=True)
        premium_htpasswd_file_path.unlink(missing_ok=True)


@pytest.fixture(scope="session")
def maas_htpasswd_oauth_idp(
    admin_client: DynamicClient,
    maas_user_credentials_both: dict[str, str],
    maas_htpasswd_files: tuple[str, str, str, str],
    is_byoidc: bool,
):
    """
    - Combines FREE + PREMIUM htpasswd entries into a single Secret.
    - Adds the MaaS HTPasswd IDP to oauth/cluster using ResourceEditor.
    - Waits for oauth-openshift rollout after patch.
    - On teardown, waits again and verifies the IDP is gone.
    """
    if is_byoidc:
        pytest.skip("Working on OIDC support for tests that use htpasswd IDP for MaaS")
    else:
        (
            _free_htpasswd_file_path,
            free_htpasswd_b64,
            _premium_htpasswd_file_path,
            premium_htpasswd_b64,
        ) = maas_htpasswd_files

        free_username = maas_user_credentials_both["free_user"]
        premium_username = maas_user_credentials_both["premium_user"]
        secret_name = maas_user_credentials_both["secret_name"]
        idp_name = maas_user_credentials_both["idp_name"]

        free_bytes = base64.b64decode(s=free_htpasswd_b64)
        premium_bytes = base64.b64decode(s=premium_htpasswd_b64)
        combined_bytes = free_bytes + b"\n" + premium_bytes
        combined_htpasswd_b64 = base64.b64encode(s=combined_bytes).decode("utf-8")

        oauth_resource = OAuth(name="cluster", client=admin_client)
        oauth_spec = oauth_resource.instance.spec or {}
        existing_idps = oauth_spec.get("identityProviders", [])

        maas_idp = {
            "name": idp_name,
            "mappingMethod": "claim",
            "type": "HTPasswd",
            "challenge": True,
            "login": True,
            "htpasswd": {"fileData": {"name": secret_name}},
        }

        updated_idps = existing_idps + [maas_idp]

        LOGGER.info(
            f"MaaS RBAC: creating shared htpasswd Secret '{secret_name}' "
            f"for users '{free_username}' and '{premium_username}'"
        )

        with (
            Secret(
                client=admin_client,
                name=secret_name,
                namespace="openshift-config",
                htpasswd=combined_htpasswd_b64,
                type="Opaque",
                teardown=True,
                wait_for_resource=True,
            ),
            ResourceEditor(patches={oauth_resource: {"spec": {"identityProviders": updated_idps}}}),
        ):
            LOGGER.info(f"MaaS RBAC: updating OAuth with MaaS htpasswd IDP '{maas_idp['name']}'")
            wait_for_oauth_openshift_deployment(client=admin_client)
            LOGGER.info(f"MaaS RBAC: OAuth updated with MaaS IDP '{maas_idp['name']}'")
            yield
        wait_for_oauth_openshift_deployment(client=admin_client)
        LOGGER.info(f"MaaS RBAC: OAuth identityProviders cleanup completed for IDP '{idp_name}'")


@pytest.fixture(scope="session")
def maas_rbac_idp_env(
    maas_htpasswd_oauth_idp,
    maas_user_credentials_both: dict[str, str],
):

    return maas_user_credentials_both


@pytest.fixture(scope="session")
def maas_free_user_session(
    original_user: str,
    maas_api_server_url: str,
    is_byoidc: bool,
    maas_rbac_idp_env: dict[str, str],
    admin_client: DynamicClient,
) -> Generator[UserTestSession]:
    if is_byoidc:
        pytest.skip("Working on OIDC support for tests that use htpasswd IDP for MaaS")
    else:
        username = maas_rbac_idp_env["free_user"]
        password = maas_rbac_idp_env["free_pass"]
        idp_name = maas_rbac_idp_env["idp_name"]
        secret_name = maas_rbac_idp_env["secret_name"]

        admin_context = current_kube_context()
        # Login creates the User. Build the session first so teardown can delete
        # it when the admin restore after that login fails.
        idp_session = UserTestSession(
            idp_name=idp_name,
            secret_name=secret_name,
            username=username,
            password=password,
            original_user=original_user,
            api_server_url=maas_api_server_url,
            client=admin_client,
        )
        try:
            wait_for_user_creation(
                username=username,
                password=password,
                cluster_url=maas_api_server_url,
            )

            LOGGER.info(f"MaaS RBAC: restoring admin kube context '{admin_context}' as '{original_user}'")
            restore_admin_kube_context(context_name=admin_context, expected_user=original_user)

            LOGGER.info(f"MaaS RBAC: created FREE test IDP user session '{idp_session.username}'")
            yield idp_session
        finally:
            try:
                restore_admin_kube_context(context_name=admin_context, expected_user=original_user)
            finally:
                LOGGER.info(f"MaaS RBAC: cleaning up FREE test IDP user '{idp_session.username}'")
                idp_session.cleanup()


@pytest.fixture(scope="session")
def maas_premium_user_session(
    original_user: str,
    maas_api_server_url: str,
    is_byoidc: bool,
    maas_rbac_idp_env: dict[str, str],
    admin_client: DynamicClient,
) -> Generator[UserTestSession]:
    if is_byoidc:
        pytest.skip("Working on OIDC support for tests that use htpasswd IDP for MaaS")
    else:
        username = maas_rbac_idp_env["premium_user"]
        password = maas_rbac_idp_env["premium_pass"]
        idp_name = maas_rbac_idp_env["idp_name"]
        secret_name = maas_rbac_idp_env["secret_name"]

        admin_context = current_kube_context()
        # Login creates the User. Build the session first so teardown can delete
        # it when the admin restore after that login fails.
        idp_session = UserTestSession(
            idp_name=idp_name,
            secret_name=secret_name,
            username=username,
            password=password,
            original_user=original_user,
            api_server_url=maas_api_server_url,
            client=admin_client,
        )
        try:
            wait_for_user_creation(
                username=username,
                password=password,
                cluster_url=maas_api_server_url,
            )

            LOGGER.info(f"MaaS RBAC: restoring admin kube context '{admin_context}' as '{original_user}'")
            restore_admin_kube_context(context_name=admin_context, expected_user=original_user)

            LOGGER.info(f"MaaS RBAC: created PREMIUM test IDP user session '{idp_session.username}'")
            yield idp_session
        finally:
            try:
                restore_admin_kube_context(context_name=admin_context, expected_user=original_user)
            finally:
                LOGGER.info(f"MaaS RBAC: cleaning up PREMIUM test IDP user '{idp_session.username}'")
                idp_session.cleanup()


@pytest.fixture(scope="session")
def maas_free_group(
    admin_client: DynamicClient,
    maas_free_user_session: UserTestSession,
) -> Generator[str]:
    """Create a FREE-tier MaaS group and add the FREE test user to it."""
    with create_maas_group(
        admin_client=admin_client,
        group_name=MAAS_FREE_GROUP,
        users=[maas_free_user_session.username],
    ) as group:
        LOGGER.info(f"MaaS RBAC: free group '{group.name}' with user '{maas_free_user_session.username}'")
        yield group.name


@pytest.fixture(scope="session")
def maas_premium_group(
    admin_client: DynamicClient,
    maas_premium_user_session: UserTestSession,
) -> Generator[str]:
    """Create a PREMIUM-tier MaaS group and add the PREMIUM test user to it."""
    with create_maas_group(
        admin_client=admin_client,
        group_name=MAAS_PREMIUM_GROUP,
        users=[maas_premium_user_session.username],
    ) as group:
        LOGGER.info(f"MaaS RBAC: premium group '{group.name}' with user '{maas_premium_user_session.username}'")
        yield group.name


@pytest.fixture(scope="class")
def ocp_token_for_actor(
    request,
    maas_api_server_url: str,
    original_user: str,
    admin_client: DynamicClient,
    maas_free_user_session: UserTestSession,
    maas_premium_user_session: UserTestSession,
) -> Generator[str]:
    """
    Log in as the requested actor ('admin' / 'free' / 'premium')
    and yield the OpenShift token for that user.
    """
    actor_param = getattr(request, "param", {"type": "admin"})
    actor_type = actor_param.get("type", "admin")

    if actor_type == "admin":
        LOGGER.info("MaaS RBAC: using existing admin session to obtain token")
        yield get_openshift_token(client=admin_client)
    else:
        if actor_type == "free":
            user_session = maas_free_user_session
        elif actor_type == "premium":
            user_session = maas_premium_user_session
        else:
            raise ValueError(f"Unknown actor type: {actor_type!r}")

        admin_context = current_kube_context()
        LOGGER.info(f"MaaS RBAC: logging in as MaaS {actor_type} user '{user_session.username}'")
        login_successful = login_with_user_password(
            api_address=maas_api_server_url,
            user=user_session.username,
            password=user_session.password,
        )
        assert login_successful, f"Failed to log in as {user_session.username}"

        try:
            LOGGER.info(f"MaaS RBAC: obtaining token for user '{user_session.username}'")
            # The token is a string. Restore the admin context before yield so later
            # tests in this class, including service-account checks, do not see the
            # actor login. Class teardown runs only after those tests.
            token = get_openshift_token()
            LOGGER.info(f"MaaS RBAC: restoring admin kube context '{admin_context}' as '{original_user}'")
            restore_admin_kube_context(context_name=admin_context, expected_user=original_user)
            yield token
        finally:
            restore_admin_kube_context(context_name=admin_context, expected_user=original_user)


@pytest.fixture(scope="class")
def maas_token_for_actor(
    request_session_http: requests.Session,
    base_url: str,
    ocp_token_for_actor: str,
    maas_controller_enabled_latest: None,
    maas_gateway_api: None,
    maas_api_gateway_reachable: None,
) -> str:
    """
    Mint a MaaS token once per actor (admin / free / premium) and reuse it
    across all tests in the class instance.

    This is reusable by any MaaS tests that need a MaaS token for a given actor.
    """
    response, body = mint_token(
        base_url=base_url,
        oc_user_token=ocp_token_for_actor,
        http_session=request_session_http,
        minutes=30,
    )
    LOGGER.info(f"MaaS RBAC: mint token status={response.status_code}")
    assert response.status_code in (200, 201), f"mint failed: {response.status_code} {response.text[:200]}"

    token = body.get("token", "")
    assert isinstance(token, str) and len(token) > 10, "no usable MaaS token in response"

    LOGGER.info(f"MaaS RBAC: minted MaaS token len={len(token)} for current actor")
    return token


@pytest.fixture(scope="class")
def maas_headers_for_actor(maas_token_for_actor: str) -> dict:
    """Headers for the current actor (admin/free/premium)."""
    return build_maas_headers(token=maas_token_for_actor)


@pytest.fixture(scope="class")
def ocp_headers_for_actor(ocp_token_for_actor: str) -> dict[str, str]:
    """Headers built from the OCP token for the current actor (admin/free/premium)."""
    return build_maas_headers(token=ocp_token_for_actor)


@pytest.fixture(scope="class")
def maas_models_response_for_actor(
    request_session_http: requests.Session,
    base_url: str,
    maas_headers_for_actor: dict,
) -> requests.Response:
    """Validated /v1/models response for the current actor."""
    return get_maas_models_response(
        session=request_session_http,
        base_url=base_url,
        headers=maas_headers_for_actor,
    )


@pytest.fixture(scope="class")
def maas_models_for_actor(
    maas_models_response_for_actor: requests.Response,
) -> list[dict]:

    models_list = maas_models_response_for_actor.json().get("data", [])
    assert models_list, "no models returned from /v1/models"
    return models_list


@pytest.fixture(scope="class")
def actor_label(request: FixtureRequest) -> str:
    """Class-scoped fixture that extracts actor_label from parametrization."""
    return request.param


@pytest.fixture(scope="class")
def scenario(request: FixtureRequest) -> dict:
    return request.param


@pytest.fixture(scope="class")
def exercise_rate_limiter(
    actor_label: str,
    scenario: dict,
    request_session_http: requests.Session,
    model_url: str,
    maas_headers_for_actor: dict[str, str],
    maas_models_for_actor: list[dict],
) -> list[int]:

    models_list = maas_models_for_actor

    max_requests = scenario["max_requests"]
    max_tokens = scenario["max_tokens"]
    log_prefix = scenario["log_prefix"]

    status_codes_list: list[int] = []

    for attempt_index in range(max_requests):
        LOGGER.info(f"{log_prefix}[{actor_label}]: attempt {attempt_index + 1}/{max_requests}")

        response = verify_chat_completions(
            request_session_http=request_session_http,
            model_url=model_url,
            headers=maas_headers_for_actor,
            models_list=models_list,
            prompt_text="Repeat the word 'token' 60 times, separated by spaces. No extra text.",
            max_tokens=max_tokens,
            request_timeout_seconds=60,
            log_prefix=f"{log_prefix}[{actor_label}]",
            expected_status_codes=(200, 429),
        )

        status_codes_list.append(response.status_code)

        total_tokens = get_total_tokens(resp=response)

        if scenario["id"] == "token-rate" and response.status_code == 200:
            total_tokens = get_total_tokens(resp=response, fail_if_missing=True)
            LOGGER.info(f"{log_prefix}[{actor_label}]: total_tokens={total_tokens}")
    LOGGER.info(f"{log_prefix}[{actor_label}]: status_codes={status_codes_list}")
    return status_codes_list


@pytest.fixture(scope="class")
def maas_inference_service_tinyllama(
    admin_client: DynamicClient,
    maas_unprivileged_model_namespace: Namespace,
    maas_model_service_account: ServiceAccount,
    maas_gateway_api: None,
    maas_request_ratelimit_policy: None,
) -> Generator[LLMInferenceService]:
    """
    TinyLlama S3-backed LLMInferenceService wired through MaaS for tests.
    """
    with (
        create_llmisvc(
            client=admin_client,
            name="llm-s3-tinyllama",
            namespace=maas_unprivileged_model_namespace.name,
            storage_uri=ModelStorage.S3.TINYLLAMA,
            container_image=SharedImages.VLLM_CPU,
            container_resources={
                "limits": {"cpu": "2", "memory": "12Gi"},
                "requests": {"cpu": "1", "memory": "8Gi"},
            },
            service_account=maas_model_service_account.name,
            wait=False,
            timeout=900,
        ) as llm_service,
        patch_llmisvc_with_maas_router(
            llm_service=llm_service,
        ),
    ):
        inst = llm_service.instance
        storage_uri = inst.spec.model.uri
        assert storage_uri == ModelStorage.S3.TINYLLAMA, f"Unexpected storage_uri on TinyLlama LLMI: {storage_uri}"

        llm_service.wait_for_condition(
            condition="Ready",
            status="True",
            timeout=900,
        )

        LOGGER.info(
            f"MaaS: TinyLlama LLMI {llm_service.namespace}/{llm_service.name} "
            f"Ready and patched (storage_uri={storage_uri})"
        )

        yield llm_service


@pytest.fixture(scope="class")
def maas_inference_service_tinyllama_modelcar(
    request: FixtureRequest,
    admin_client: DynamicClient,
    maas_unprivileged_model_namespace: Namespace,
    maas_gateway_api: None,
    maas_request_ratelimit_policy: None,
) -> Generator[LLMInferenceService]:
    """
    TinyLlama modelcar-backed LLMInferenceService wired through MaaS for tests.

    Deploys from the public quay.io OCI modelcar, so no S3 bucket or AWS credentials are required.
    Runs SharedImages.VLLM_CPU unless indirect parametrization passes {"csv_image_name": ...}, in which
    case the image is taken from the operator CSV's relatedImages, so it is mirrored with the product.
    """
    container_image = SharedImages.VLLM_CPU
    if csv_image_name := getattr(request, "param", {}).get("csv_image_name"):
        csv_images_by_name: dict[str, str] = request.getfixturevalue("csv_images_by_name")
        if csv_image_name not in csv_images_by_name:
            pytest.fail(f"Image {csv_image_name!r} not found in the operator CSV relatedImages")
        container_image = csv_images_by_name[csv_image_name]
    with (
        create_llmisvc(
            client=admin_client,
            name=generate_random_name(prefix="llm-oci-tinyllama"),
            namespace=maas_unprivileged_model_namespace.name,
            storage_uri=ModelStorage.OCI.TINYLLAMA,
            container_image=container_image,
            container_resources={
                "limits": {"cpu": "2", "memory": "12Gi"},
                "requests": {"cpu": "1", "memory": "8Gi"},
            },
            container_env=[
                {"name": "VLLM_LOGGING_LEVEL", "value": "DEBUG"},
                # --enable-prefix-caching is also vLLM's default; made explicit here because the
                # usage-logs tests rely on repeated prompts producing a real cache hit.
                # --enable-prompt-tokens-details makes vLLM report usage.prompt_tokens_details
                # .cached_tokens, which the MaaS gateway's usage-logs pipeline surfaces as the
                # Loki tokens_cached field; without it, that field is always "0" regardless of
                # whether a cache hit actually occurred.
                {
                    "name": "VLLM_ADDITIONAL_ARGS",
                    "value": "--ssl-ciphers ECDHE+AESGCM:DHE+AESGCM "
                    "--enable-prefix-caching --enable-prompt-tokens-details",
                },
                {"name": "VLLM_CPU_KVCACHE_SPACE", "value": "4"},
            ],
            wait=False,
            timeout=900,
        ) as llm_service,
        patch_llmisvc_with_maas_router(
            llm_service=llm_service,
        ),
    ):
        inst = llm_service.instance
        storage_uri = inst.spec.model.uri
        assert storage_uri == ModelStorage.OCI.TINYLLAMA, f"Unexpected storage_uri on TinyLlama LLMI: {storage_uri}"

        llm_service.wait_for_condition(
            condition="Ready",
            status="True",
            timeout=900,
        )

        LOGGER.info(
            f"MaaS: TinyLlama modelcar LLMI {llm_service.namespace}/{llm_service.name} "
            f"Ready and patched (storage_uri={storage_uri})"
        )

        yield llm_service


@pytest.fixture(scope="class")
def maas_scheme(admin_client: DynamicClient, maas_unprivileged_model_namespace: Namespace) -> str:
    return detect_scheme_via_llmisvc(
        client=admin_client,
        namespace=maas_unprivileged_model_namespace.name,
    )


@pytest.fixture(scope="class")
def maas_host(admin_client):
    return host_from_ingress_domain(client=admin_client)


@pytest.fixture(scope="class")
def maas_gateway_rate_limits(
    admin_client: DynamicClient,
    maas_gateway_api: None,
    maas_request_ratelimit_policy: None,
    maas_token_ratelimit_policy: None,
    maas_tier_mapping_cm,
) -> Generator[None]:
    with maas_gateway_rate_limits_patched(
        admin_client=admin_client,
        namespace=MAAS_GATEWAY_NAMESPACE,
        token_policy_name=MAAS_TOKEN_RATE_LIMIT_POLICY_NAME,
        request_policy_name=MAAS_RATE_LIMIT_POLICY_NAME,
    ):
        yield


@pytest.fixture(scope="session")
def maas_gateway_api_hostname(admin_client: DynamicClient) -> str:
    return host_from_ingress_domain(client=admin_client)


@pytest.fixture(scope="session")
def maas_controller_enabled_latest(
    dsc_resource: DataScienceCluster,
    maas_gateway_api: None,
    maas_request_ratelimit_policy: None,
) -> Generator[DataScienceCluster]:
    """
    Ensure MaaS is MANAGED for the session using the DSC field supported by the cluster version.
    Restore DSC to original state on teardown.
    """
    uses_aigateway_maas_schema = dsc_uses_aigateway_maas_schema(admin_client=dsc_resource.client)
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


@pytest.fixture(scope="session")
def maas_tier_mapping_cm(
    admin_client: DynamicClient,
) -> ConfigMap:

    config_map = ConfigMap(
        client=admin_client,
        name="tier-to-group-mapping",
        namespace=py_config["applications_namespace"],
        ensure_exists=True,
    )

    LOGGER.info(
        f"MaaS tier mapping ConfigMap detected: namespace={py_config['applications_namespace']}, name={config_map.name}"
    )

    return config_map


@pytest.fixture(scope="session")
def maas_api_infra_namespace(admin_client: DynamicClient) -> str:
    """Return the maas-api infrastructure namespace (resolved once per session).

    Resolves from maas-controller ``INFRA_NAMESPACE``. When empty or ``AUTO``,
    derives the infra namespace the same way the controller does (RHOAI/ODH
    defaults); otherwise uses the applications namespace.
    """
    applications_namespace = py_config["applications_namespace"]
    controller_deployment = Deployment(
        client=admin_client,
        name="maas-controller",
        namespace=applications_namespace,
        ensure_exists=True,
    )
    infra_namespace = ""
    for container in controller_deployment.instance.spec.template.spec.containers:
        for env_var in container.env or []:
            if env_var.name == "INFRA_NAMESPACE":
                infra_namespace = (env_var.value or "").strip()
                break
        if infra_namespace:
            break

    if not infra_namespace or infra_namespace.upper() == "AUTO":
        if applications_namespace == "redhat-ods-applications":
            infra_namespace = "redhat-ai-gateway-infra"
        elif applications_namespace == "opendatahub":
            infra_namespace = "odh-ai-gateway-infra"
        else:
            infra_namespace = applications_namespace

    ns = Namespace(client=admin_client, name=infra_namespace)
    if ns.exists:
        # AIGatewayReady can flip before the maas-api Deployment object exists.
        # A single lookup then falls back to the applications namespace for the
        # whole session and the health check fails on a Deployment that is
        # about to be created in the infra namespace.
        LOGGER.info(
            f"Waiting up to {MAAS_API_DEPLOYMENT_WAIT_SECONDS}s for maas-api "
            f"Deployment in infra namespace '{infra_namespace}'"
        )
        if wait_for_maas_api_deployment(admin_client=admin_client, namespace=infra_namespace):
            LOGGER.info(f"Using MaaS API infra namespace: {infra_namespace}")
            return infra_namespace
        LOGGER.warning(
            f"Infra namespace '{infra_namespace}' exists but maas-api Deployment was not found "
            f"within {MAAS_API_DEPLOYMENT_WAIT_SECONDS}s, "
            f"falling back to applications namespace '{applications_namespace}'"
        )
    else:
        LOGGER.warning(
            f"Infra namespace '{infra_namespace}' does not exist, "
            f"falling back to applications namespace '{applications_namespace}'"
        )
    return applications_namespace


@pytest.fixture(scope="class")
def maas_api_deployment_available(
    admin_client: DynamicClient,
    maas_api_infra_namespace: str,
) -> None:
    maas_api_deployment = Deployment(
        client=admin_client,
        name="maas-api",
        namespace=maas_api_infra_namespace,
        ensure_exists=True,
    )
    maas_api_deployment.wait_for_condition(
        condition="Available",
        status="True",
        timeout=600,
    )


@pytest.fixture(scope="class")
def maas_api_endpoints_ready(
    admin_client: DynamicClient,
    maas_api_deployment_available: None,
    maas_api_infra_namespace: str,
) -> None:
    for ready in TimeoutSampler(
        wait_timeout=300,
        sleep=5,
        func=endpoints_have_ready_addresses,
        admin_client=admin_client,
        namespace=maas_api_infra_namespace,
        name="maas-api",
    ):
        if ready:
            return


@pytest.fixture(scope="session")
def authorino_tls_configured(
    admin_client: DynamicClient,
    maas_gateway_api: None,
    request_session_http: requests.Session,
) -> Generator[None, Any, Any]:
    """Configure Authorino TLS for MaaS API communication."""
    authorino_namespaces = ["rh-connectivity-link", "kuadrant-system", "openshift-operators"]
    authorino_namespace = next(
        (ns for ns in authorino_namespaces if Deployment(client=admin_client, name="authorino", namespace=ns).exists),
        None,
    )
    if not authorino_namespace:
        pytest.skip(f"Authorino deployment not found in {authorino_namespaces}")

    LOGGER.info(f"authorino_tls_configured: configuring TLS in {authorino_namespace}")

    authorino_service = Service(
        client=admin_client,
        name="authorino-authorino-authorization",
        namespace=authorino_namespace,
    )
    service_patch = {
        "metadata": {
            "annotations": {
                "service.beta.openshift.io/serving-cert-secret-name": "authorino-server-cert",
            }
        }
    }

    authorino_deployment = Deployment(
        client=admin_client,
        name="authorino",
        namespace=authorino_namespace,
    )
    current_image = next(
        c.image for c in authorino_deployment.instance.spec.template.spec.containers if c.name == "authorino"
    )
    deployment_patch = {
        "spec": {
            "template": {
                "spec": {
                    "containers": [
                        {
                            "name": "authorino",
                            "image": current_image,
                            "env": [
                                {
                                    "name": "SSL_CERT_FILE",
                                    "value": "/var/run/secrets/kubernetes.io/serviceaccount/service-ca.crt",
                                },
                                {
                                    "name": "REQUESTS_CA_BUNDLE",
                                    "value": "/var/run/secrets/kubernetes.io/serviceaccount/service-ca.crt",
                                },
                            ],
                        }
                    ]
                }
            }
        }
    }

    authorino_cr = Authorino(
        client=admin_client,
        name="authorino",
        namespace=authorino_namespace,
    )
    authorino_patch = {
        "spec": {
            "listener": {
                "tls": {
                    "enabled": True,
                    "certSecretRef": {"name": "authorino-server-cert"},
                }
            }
        }
    }

    with ResourceEditor(
        patches={
            authorino_service: service_patch,
            authorino_deployment: deployment_patch,
            authorino_cr: authorino_patch,
        }
    ):
        authorino_deployment.wait_for_condition(condition="Available", status="True", timeout=120)
        LOGGER.info("authorino_tls_configured: TLS configuration applied, rollout complete")
        wait_for_authorino_auth_path(
            admin_client=admin_client,
            http_session=request_session_http,
        )
        yield

    authorino_deployment.wait_for_condition(condition="Available", status="True", timeout=120)
    LOGGER.info("authorino_tls_configured: TLS configuration removed, rollout complete")


@pytest.fixture(scope="class")
def maas_gateway_auth_policy_ready(
    admin_client: DynamicClient,
    request: FixtureRequest,
) -> None:
    """Activate a MaaSAuthPolicy, then wait until maas-gateway-auth is Accepted and Enforced."""
    for fixture_name in MAAS_AUTH_POLICY_FIXTURE_NAMES:
        if fixture_name in request.fixturenames:
            request.getfixturevalue(argname=fixture_name)
            break
    else:
        request.getfixturevalue(argname="maas_auth_policy_tinyllama_free")
    wait_for_auth_policy_accepted(
        admin_client=admin_client,
        policy_name=MAAS_GATEWAY_AUTH_POLICY_NAME,
        namespace=MAAS_GATEWAY_NAMESPACE,
    )
    LOGGER.info(
        f"maas_gateway_auth_policy_ready: '{MAAS_GATEWAY_NAMESPACE}/{MAAS_GATEWAY_AUTH_POLICY_NAME}' "
        "is Accepted and Enforced"
    )


@pytest.fixture(scope="class")
def maas_api_gateway_reachable(
    request_session_http: requests.Session,
    base_url: str,
    maas_api_endpoints_ready: None,
    authorino_tls_configured: None,
    maas_gateway_auth_policy_ready: None,
) -> None:
    """Probe GET /v1/models via the gateway after maas-gateway-auth is reconciled."""
    probe_url = f"{base_url}/v1/models"

    for gateway_reachable, _status_code, _response_text in TimeoutSampler(
        wait_timeout=300,
        sleep=5,
        func=gateway_probe_reaches_maas_api,
        http_session=request_session_http,
        probe_url=probe_url,
        request_timeout_seconds=30,
    ):
        if gateway_reachable:
            return
        LOGGER.warning(
            f"MaaS gateway reachable: {gateway_reachable}, status_code: {_status_code}, response_text: {_response_text}"
        )


@pytest.fixture(scope="session")
def maas_gateway_api(
    admin_client: DynamicClient,
    maas_gateway_api_hostname: str,
) -> Generator[None]:
    """
    Ensure MaaS Gateway exists once per test session.

    """
    gw = Gateway(
        client=admin_client,
        name=MAAS_GATEWAY_NAME,
        namespace=MAAS_GATEWAY_NAMESPACE,
    )

    with ExitStack() as stack:
        if gw.exists:
            LOGGER.info(f"Reusing existing gateway {MAAS_GATEWAY_NAMESPACE}/{MAAS_GATEWAY_NAME}")
            listeners = deepcopy(x=gw.instance.to_dict()["spec"]["listeners"])
            for listener in listeners:
                listener.setdefault("allowedRoutes", {})["namespaces"] = {"from": "All"}
            stack.enter_context(
                cm=ResourceEditor(
                    patches={
                        gw: {
                            "metadata": {"annotations": {"security.opendatahub.io/authorino-tls-bootstrap": "true"}},
                            "spec": {"listeners": listeners},
                        }
                    }
                )
            )
        else:
            gw = stack.enter_context(
                cm=Gateway(
                    client=admin_client,
                    name=MAAS_GATEWAY_NAME,
                    namespace=MAAS_GATEWAY_NAMESPACE,
                    gateway_class_name=AIGATEWAY_GATEWAY_CLASS_NAME,
                    listeners=maas_gateway_listeners(hostname=maas_gateway_api_hostname),
                    annotations={
                        "opendatahub.io/managed": "false",
                        "security.opendatahub.io/authorino-tls-bootstrap": "true",
                    },
                    label={
                        "app.kubernetes.io/name": "maas",
                        "app.kubernetes.io/instance": MAAS_GATEWAY_NAME,
                        "app.kubernetes.io/component": "gateway",
                        "opendatahub.io/managed": "false",
                    },
                    wait_for_resource=True,
                    teardown=True,
                )
            )

        def current_gateway() -> dict[str, Any]:
            return gw.instance.to_dict()

        for gateway_sample in TimeoutSampler(wait_timeout=300, sleep=1, func=current_gateway):
            if any(
                condition.get("type") == "Programmed"
                and condition.get("status") == "True"
                and condition.get("observedGeneration") == gateway_sample["metadata"]["generation"]
                for condition in gateway_sample.get("status", {}).get("conditions", [])
            ):
                break
        stack.enter_context(
            cm=maas_gateway_external_route(admin_client=admin_client, gateway=gw, hostname=maas_gateway_api_hostname)
        )
        yield


@pytest.fixture(scope="session")
def maas_gateway_target_ref() -> dict:
    return {
        "group": "gateway.networking.k8s.io",
        "kind": "Gateway",
        "name": MAAS_GATEWAY_NAME,
    }


@pytest.fixture(scope="session")
def maas_request_ratelimit_policy(
    admin_client: DynamicClient,
    maas_gateway_api: None,
    maas_gateway_target_ref: dict,
) -> Generator[None]:
    with RateLimitPolicy(
        client=admin_client,
        name=MAAS_RATE_LIMIT_POLICY_NAME,
        namespace=MAAS_GATEWAY_NAMESPACE,
        target_ref=maas_gateway_target_ref,
        limits={
            "bootstrap": {
                "counters": [{"expression": "auth.identity.userid"}],
                "rates": [{"limit": 1000, "window": "1m"}],
            }
        },
        ensure_exists=False,
        wait_for_resource=True,
        teardown=True,
    ):
        yield


@pytest.fixture(scope="session")
def maas_token_ratelimit_policy(
    admin_client: DynamicClient,
    maas_gateway_api: None,
    maas_gateway_target_ref: dict,
) -> Generator[None]:
    with TokenRateLimitPolicy(
        client=admin_client,
        name=MAAS_TOKEN_RATE_LIMIT_POLICY_NAME,
        namespace=MAAS_GATEWAY_NAMESPACE,
        target_ref=maas_gateway_target_ref,
        limits={
            "bootstrap": {
                "counters": [{"expression": "auth.identity.userid"}],
                "rates": [{"limit": 1000000, "window": "1m"}],
            }
        },
        ensure_exists=False,
        wait_for_resource=True,
        teardown=True,
    ):
        yield


@pytest.fixture
def ensure_working_maas_token_pre_revoke(
    request_session_http,
    model_url,
    maas_headers_for_actor,
    maas_models_response_for_actor,
    actor_label,
) -> list[dict]:
    models_list = maas_models_response_for_actor.json().get("data", [])

    verify_chat_completions(
        request_session_http=request_session_http,
        model_url=model_url,
        headers=maas_headers_for_actor,
        models_list=models_list,
        prompt_text="hi",
        max_tokens=16,
        request_timeout_seconds=60,
        log_prefix=f"MaaS revoke pre-check [{actor_label}]",
        expected_status_codes=(200,),
    )

    return models_list


@pytest.fixture
def revoke_maas_tokens_for_actor(
    request_session_http,
    base_url: str,
    ocp_token_for_actor: str,
    actor_label: str,
) -> None:
    revoke_url = f"{base_url}/v1/tokens"
    LOGGER.info(f"[{actor_label}] revoke request: DELETE {revoke_url}")

    r_del = revoke_token(
        base_url=base_url,
        oc_user_token=ocp_token_for_actor,
        http_session=request_session_http,
    )

    LOGGER.info(f"[{actor_label}] revoke response: status={r_del.status_code} body={(r_del.text or '')[:200]}")


@pytest.fixture(scope="session")
def maas_subscription_namespace(
    admin_client: DynamicClient,
) -> Generator[Namespace, Any, Any]:
    """Provide the MaaS controller-owned subscription namespace without deleting it."""
    existing_ns = Namespace(client=admin_client, name=MAAS_SUBSCRIPTION_NAMESPACE)
    if existing_ns.exists:
        LOGGER.info(f"Namespace {MAAS_SUBSCRIPTION_NAMESPACE} already exists, reusing it")
        yield existing_ns
    else:
        with create_ns(
            name=MAAS_SUBSCRIPTION_NAMESPACE,
            admin_client=admin_client,
            teardown=False,
        ) as ns:
            yield ns


@pytest.fixture(scope="session")
def maas_subscription_controller_enabled_latest(
    dsc_resource: DataScienceCluster,
    maas_gateway_api: None,
    maas_subscription_namespace: Namespace,
) -> Generator[DataScienceCluster, Any, Any]:
    """
    Ensures subscription namespace exists before MaaS is switched to Managed.
    """
    uses_aigateway_maas_schema = dsc_uses_aigateway_maas_schema(admin_client=dsc_resource.client)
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


@pytest.fixture(scope="session")
def maas_config_default(
    admin_client: DynamicClient,
    maas_subscription_controller_enabled_latest: DataScienceCluster,
) -> MaaSConfig:
    """Return the cluster-scoped MaaS Config/default anchor."""
    return get_maas_config_default(admin_client=admin_client)


@pytest.fixture(scope="class")
def maas_inference_service_tinyllama_free(
    admin_client: DynamicClient,
    maas_unprivileged_model_namespace: Namespace,
    maas_model_service_account: ServiceAccount,
    maas_gateway_api: None,
) -> Generator[LLMInferenceService, Any, Any]:
    with (
        create_llmisvc(
            client=admin_client,
            name="llm-s3-tinyllama-free",
            namespace=maas_unprivileged_model_namespace.name,
            storage_uri=ModelStorage.S3.TINYLLAMA,
            container_image=SharedImages.VLLM_CPU,
            container_resources={
                "limits": {"cpu": "2", "memory": "12Gi"},
                "requests": {"cpu": "1", "memory": "8Gi"},
            },
            service_account=maas_model_service_account.name,
            wait=False,
            timeout=900,
        ) as llm_service,
        patch_llmisvc_with_maas_router_and_tiers(llm_service=llm_service, tiers=[]),
    ):
        llm_service.wait_for_condition(condition="Ready", status="True", timeout=900)
        yield llm_service


@pytest.fixture(scope="class")
def maas_model_tinyllama_free(
    admin_client: DynamicClient,
    maas_inference_service_tinyllama_free: LLMInferenceService,
) -> Generator[MaaSModelRef, Any, Any]:

    with MaaSModelRef(
        client=admin_client,
        name=maas_inference_service_tinyllama_free.name,
        namespace=maas_inference_service_tinyllama_free.namespace,
        model_ref={
            "name": maas_inference_service_tinyllama_free.name,
            "namespace": maas_inference_service_tinyllama_free.namespace,
            "kind": "LLMInferenceService",
        },
        teardown=True,
        wait_for_resource=True,
    ) as maas_model:
        yield maas_model


@pytest.fixture(scope="class")
def maas_auth_policy_tinyllama_free(
    admin_client: DynamicClient,
    maas_free_group: str,
    maas_model_tinyllama_free: MaaSModelRef,
    maas_subscription_namespace: Namespace,
) -> Generator[MaaSAuthPolicy, Any, Any]:

    with MaaSAuthPolicy(
        client=admin_client,
        name="tinyllama-free-access",
        namespace=maas_subscription_namespace.name,
        model_refs=[
            {
                "name": maas_model_tinyllama_free.name,
                "namespace": maas_model_tinyllama_free.namespace,
            }
        ],
        subjects={
            "groups": [
                {"name": "system:authenticated"},
                {"name": maas_free_group},
            ],
        },
        teardown=True,
        wait_for_resource=True,
    ) as maas_auth_policy_free:
        yield maas_auth_policy_free


@pytest.fixture(scope="class")
def maas_model_tinyllama_modelcar(
    admin_client: DynamicClient,
    maas_inference_service_tinyllama_modelcar: LLMInferenceService,
) -> Generator[MaaSModelRef, Any, Any]:
    with MaaSModelRef(
        client=admin_client,
        name=maas_inference_service_tinyllama_modelcar.name,
        namespace=maas_inference_service_tinyllama_modelcar.namespace,
        model_ref={
            "name": maas_inference_service_tinyllama_modelcar.name,
            "namespace": maas_inference_service_tinyllama_modelcar.namespace,
            "kind": "LLMInferenceService",
        },
        teardown=True,
        wait_for_resource=True,
    ) as maas_model:
        yield maas_model


@pytest.fixture(scope="class")
def maas_auth_policy_tinyllama_modelcar(
    admin_client: DynamicClient,
    maas_model_tinyllama_modelcar: MaaSModelRef,
    maas_subscription_namespace: Namespace,
) -> Generator[MaaSAuthPolicy, Any, Any]:
    """AuthPolicy for the modelcar-backed TinyLlama, open to all authenticated users.

    Lets credential-free tests (e.g. usage-logs) satisfy maas_gateway_auth_policy_ready
    without pulling in the S3-backed free-tier model and its AWS credential requirement.
    """

    with MaaSAuthPolicy(
        client=admin_client,
        name="tinyllama-modelcar-access",
        namespace=maas_subscription_namespace.name,
        model_refs=[
            {
                "name": maas_model_tinyllama_modelcar.name,
                "namespace": maas_model_tinyllama_modelcar.namespace,
            }
        ],
        subjects={
            "groups": [
                {"name": "system:authenticated"},
            ],
        },
        teardown=True,
        wait_for_resource=True,
    ) as maas_auth_policy_modelcar:
        yield maas_auth_policy_modelcar


@pytest.fixture(scope="class")
def maas_subscription_tinyllama_free(
    admin_client: DynamicClient,
    maas_free_group: str,
    maas_model_tinyllama_free: MaaSModelRef,
    maas_subscription_namespace: Namespace,
) -> Generator[MaaSSubscription, Any, Any]:

    with MaaSSubscription(
        client=admin_client,
        name="tinyllama-free-subscription",
        namespace=maas_subscription_namespace.name,
        owner={
            "groups": [{"name": maas_free_group}],
        },
        model_refs=[
            {
                "name": maas_model_tinyllama_free.name,
                "namespace": maas_model_tinyllama_free.namespace,
                "tokenRateLimits": [{"limit": 100, "window": "1m"}],
            }
        ],
        priority=0,
        teardown=True,
        wait_for_resource=True,
    ) as maas_subscription_free:
        maas_subscription_free.wait_for_condition(condition="Ready", status="True", timeout=300)
        yield maas_subscription_free


@pytest.fixture(scope="class")
def minimal_subscription_for_free_user(
    admin_client: DynamicClient,
    maas_subscription_namespace: Namespace,
    maas_model_tinyllama_free: MaaSModelRef,
) -> Generator[MaaSSubscription, Any, Any]:
    """Active MaaSSubscription for system:authenticated on the shared TinyLlama model ref.

    Reuses maas_model_tinyllama_free so no duplicate MaaSModelRef is created.
    Required for admin API key auto-select (SelectHighestPriority) to work correctly.
    """
    sub_name = f"e2e-authz-free-sub-{generate_random_name()}"
    with create_maas_subscription(
        admin_client=admin_client,
        subscription_namespace=maas_subscription_namespace.name,
        subscription_name=sub_name,
        owner_group_name="system:authenticated",
        model_name=maas_model_tinyllama_free.name,
        model_namespace=maas_model_tinyllama_free.namespace,
        tokens_per_minute=1000,
        window="1m",
        priority=0,
        teardown=True,
        wait_for_resource=True,
    ) as subscription:
        subscription.wait_for_condition(condition="Ready", status="True", timeout=300)
        yield subscription


@pytest.fixture(scope="class")
def minimal_subscription_for_modelcar(
    admin_client: DynamicClient,
    maas_subscription_namespace: Namespace,
    maas_model_tinyllama_modelcar: MaaSModelRef,
) -> Generator[MaaSSubscription, Any, Any]:
    """Active MaaSSubscription for system:authenticated on the modelcar-backed TinyLlama model ref.

    Without this, maas-api's CreateAPIKey handler rejects token minting with
    "no matching subscription found for user" even when a MaaSAuthPolicy is in place.

    The quota must stay well above what the usage-logs tests sharing this class-scoped
    subscription can consume: both the non-streaming and streaming tests send
    USAGE_LOGS_INFERENCE_CALLS calls each with the long USAGE_LOGS_CACHE_HIT_PROMPT (~177
    tokens) and max_tokens=50, so their combined usage (up to ~1362 tokens) can land inside
    the same 1-minute Limitador window and trip a too-tight quota with a spurious 429.
    """
    sub_name = f"e2e-authz-modelcar-sub-{generate_random_name()}"
    with create_maas_subscription(
        admin_client=admin_client,
        subscription_namespace=maas_subscription_namespace.name,
        subscription_name=sub_name,
        owner_group_name="system:authenticated",
        model_name=maas_model_tinyllama_modelcar.name,
        model_namespace=maas_model_tinyllama_modelcar.namespace,
        tokens_per_minute=5000,
        window="1m",
        priority=0,
        teardown=True,
        wait_for_resource=True,
    ) as subscription:
        subscription.wait_for_condition(condition="Ready", status="True", timeout=300)
        yield subscription
