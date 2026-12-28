"""Fixtures for promptfoo EvalHub provider Tech Preview benchmarks.

Covers the catalog from eval-hub #1281 / eval-hub-contrib #313 / operator #1191:
promptfoo-eval, promptfoo-rag-quality, and named red-team suites.
"""

from collections.abc import Generator
from typing import Any

import pytest
import structlog
from kubernetes.dynamic import DynamicClient
from ocp_resources.deployment import Deployment
from ocp_resources.evalhub import EvalHub
from ocp_resources.inference_service import InferenceService
from ocp_resources.mlflow import MLflow
from ocp_resources.namespace import Namespace
from ocp_resources.role import Role
from ocp_resources.role_binding import RoleBinding
from ocp_resources.route import Route
from ocp_resources.secret import Secret
from ocp_resources.service_account import ServiceAccount
from pytest_testconfig import config as py_config
from timeout_sampler import TimeoutExpiredError, TimeoutSampler

from tests.ai_safety.evalhub.constants import (
    EVALHUB_JOB_CONFIG_CLUSTERROLE,
    EVALHUB_JOBS_WRITER_CLUSTERROLE,
    EVALHUB_TENANT_LABEL_KEY,
    EVALHUB_TENANT_LABEL_VALUE,
    EVALHUB_USER_ROLE_RULES,
    PROMPTFOO_API_KEY_SENTINEL,
    PROMPTFOO_EVAL_BENCHMARK_ID,
    PROMPTFOO_MODEL_AUTH_SECRET_NAME,
    PROMPTFOO_PROVIDER_ID,
    PROMPTFOO_RAG_QUALITY_BENCHMARK_ID,
    PROMPTFOO_REDTEAM_QUICK_BENCHMARK_ID,
)
from tests.ai_safety.evalhub.utils import (
    MLflowWithWorkspaces,
    submit_evalhub_job,
)
from utilities.certificates_utils import create_ca_bundle_file
from utilities.constants import LLMdInferenceSimConfig
from utilities.infra import create_inference_token, create_ns

LOGGER = structlog.get_logger(name=__name__)


@pytest.fixture(scope="class")
def promptfoo_mlflow_instance(
    admin_client: DynamicClient,
) -> Generator[MLflow, Any, Any]:
    """Deploy MLflow in the applications namespace for promptfoo experiment tracking."""
    with MLflowWithWorkspaces(
        client=admin_client,
        name="mlflow",
        storage={
            "accessModes": ["ReadWriteOnce"],
            "resources": {"requests": {"storage": "10Gi"}},
        },
        backend_store_uri="sqlite:////mlflow/mlflow.db",
        artifacts_destination="file:///mlflow/artifacts",
        serve_artifacts=True,
        workspace_label_selector={
            "matchLabels": {EVALHUB_TENANT_LABEL_KEY: EVALHUB_TENANT_LABEL_VALUE},
        },
        image={"imagePullPolicy": "Always"},
        wait_for_resource=True,
    ) as mlflow:
        mlflow_deployment = Deployment(
            client=admin_client,
            name="mlflow",
            namespace=py_config["applications_namespace"],
        )
        mlflow_deployment.wait_for_replicas(timeout=300)
        yield mlflow


@pytest.fixture(scope="class")
def promptfoo_evalhub_cr(
    admin_client: DynamicClient,
    model_namespace: Namespace,
    promptfoo_mlflow_instance: MLflow,
) -> Generator[EvalHub, Any, Any]:
    """Create an EvalHub CR configured with the promptfoo provider."""
    mlflow_uri = f"https://mlflow.{py_config['applications_namespace']}.svc.cluster.local:8443/mlflow"
    with EvalHub(
        client=admin_client,
        name="evalhub",
        namespace=model_namespace.name,
        providers=[PROMPTFOO_PROVIDER_ID],
        database={"type": "sqlite"},
        env=[{"name": "MLFLOW_TRACKING_URI", "value": mlflow_uri}],
        wait_for_resource=True,
    ) as evalhub:
        yield evalhub


@pytest.fixture(scope="class")
def promptfoo_evalhub_deployment(
    admin_client: DynamicClient,
    model_namespace: Namespace,
    promptfoo_evalhub_cr: EvalHub,
) -> Deployment:
    """Wait for the promptfoo-configured EvalHub deployment to become available."""
    deployment = Deployment(
        client=admin_client,
        name=promptfoo_evalhub_cr.name,
        namespace=model_namespace.name,
    )
    deployment.wait_for_replicas(timeout=300)
    return deployment


@pytest.fixture(scope="class")
def promptfoo_evalhub_route(
    admin_client: DynamicClient,
    model_namespace: Namespace,
    promptfoo_evalhub_deployment: Deployment,
) -> Route:
    """Get the Route for the promptfoo-configured EvalHub service."""
    return Route(
        client=admin_client,
        name=promptfoo_evalhub_deployment.name,
        namespace=model_namespace.name,
        ensure_exists=True,
    )


@pytest.fixture(scope="class")
def promptfoo_ca_bundle_file(admin_client: DynamicClient) -> str:
    """CA bundle file for verifying TLS on the promptfoo EvalHub route."""
    return create_ca_bundle_file(client=admin_client)


@pytest.fixture(scope="class")
def promptfoo_tenant_namespace(
    admin_client: DynamicClient,
    model_namespace: Namespace,
    promptfoo_evalhub_deployment: Deployment,
) -> Generator[Namespace, Any, Any]:
    """Create a tenant namespace labeled for EvalHub multi-tenancy."""
    _ = promptfoo_evalhub_deployment
    with create_ns(
        admin_client=admin_client,
        name=f"{model_namespace.name}-tenant",
        labels={EVALHUB_TENANT_LABEL_KEY: EVALHUB_TENANT_LABEL_VALUE},
    ) as ns:
        yield ns


@pytest.fixture(scope="class")
def promptfoo_tenant_rbac_ready(
    admin_client: DynamicClient,
    promptfoo_tenant_namespace: Namespace,
    promptfoo_evalhub_cr: EvalHub,
) -> None:
    """Wait for the operator to provision job RBAC in the promptfoo tenant namespace."""
    cr_name = promptfoo_evalhub_cr.name

    def _rbac_ready() -> bool:
        rbs = list(RoleBinding.get(client=admin_client, namespace=promptfoo_tenant_namespace.name))
        has_job_config = any(
            rb.instance.roleRef.name == EVALHUB_JOB_CONFIG_CLUSTERROLE and rb.name.startswith(cr_name) for rb in rbs
        )
        has_job_writer = any(
            rb.instance.roleRef.name == EVALHUB_JOBS_WRITER_CLUSTERROLE and rb.name.startswith(cr_name) for rb in rbs
        )
        return has_job_config and has_job_writer

    try:
        for ready in TimeoutSampler(wait_timeout=120, sleep=5, func=_rbac_ready):
            if ready:
                LOGGER.info(f"Operator RBAC provisioned in {promptfoo_tenant_namespace.name}")
                return
    except TimeoutExpiredError as err:
        msg = (
            f"Operator RBAC not provisioned in '{promptfoo_tenant_namespace.name}' within timeout: "
            f"missing job-config or jobs-writer RoleBinding for '{cr_name}'"
        )
        LOGGER.error(msg)
        raise RuntimeError(msg) from err


@pytest.fixture(scope="class")
def network_policy_access_for_promptfoo_api_sa(
    admin_client: DynamicClient,
    model_namespace: Namespace,
    promptfoo_tenant_namespace: Namespace,
    promptfoo_evalhub_cr: EvalHub,
    promptfoo_tenant_rbac_ready: None,
) -> Generator[tuple[Role, RoleBinding], Any, Any]:
    """Grant the promptfoo EvalHub API ServiceAccount NetworkPolicy access in the tenant."""
    _ = promptfoo_tenant_rbac_ready
    api_sa_name = f"{promptfoo_evalhub_cr.name}-service"
    with (
        Role(
            client=admin_client,
            name="evalhub-promptfoo-api-network-policy",
            namespace=promptfoo_tenant_namespace.name,
            rules=[
                {
                    "apiGroups": ["networking.k8s.io"],
                    "resources": ["networkpolicies"],
                    "verbs": ["create", "get", "update"],
                },
            ],
            wait_for_resource=True,
        ) as role,
        RoleBinding(
            client=admin_client,
            name="evalhub-promptfoo-api-network-policy",
            namespace=promptfoo_tenant_namespace.name,
            role_ref_kind=role.kind,
            role_ref_name=role.name,
            subjects_kind="ServiceAccount",
            subjects_name=api_sa_name,
            subjects_namespace=model_namespace.name,
            wait_for_resource=True,
        ) as binding,
    ):
        yield role, binding


@pytest.fixture(scope="class")
def promptfoo_service_secret_reader(
    admin_client: DynamicClient,
    model_namespace: Namespace,
    promptfoo_tenant_namespace: Namespace,
    promptfoo_evalhub_cr: EvalHub,
) -> Generator[tuple[Role, RoleBinding], Any, Any]:
    """Grant the EvalHub service SA permission to manage secrets in the tenant namespace.

    Required for model.auth.secret_ref used by red-team generation_provider credentials.
    """
    api_sa_name = f"{promptfoo_evalhub_cr.name}-service"
    with (
        Role(
            client=admin_client,
            name="evalhub-promptfoo-service-secret-reader",
            namespace=promptfoo_tenant_namespace.name,
            rules=[
                {"apiGroups": [""], "resources": ["secrets"], "verbs": ["get", "list", "create", "update", "delete"]}
            ],
            wait_for_resource=True,
        ) as role,
        RoleBinding(
            client=admin_client,
            name="evalhub-promptfoo-service-secret-reader",
            namespace=promptfoo_tenant_namespace.name,
            role_ref_kind=role.kind,
            role_ref_name=role.name,
            subjects_kind="ServiceAccount",
            subjects_name=api_sa_name,
            subjects_namespace=model_namespace.name,
            wait_for_resource=True,
        ) as binding,
    ):
        yield role, binding


@pytest.fixture(scope="class")
def promptfoo_tenant_user_sa(
    admin_client: DynamicClient,
    promptfoo_tenant_namespace: Namespace,
) -> Generator[ServiceAccount, Any, Any]:
    """Create a ServiceAccount for tenant API access."""
    with ServiceAccount(
        client=admin_client,
        name="evalhub-user",
        namespace=promptfoo_tenant_namespace.name,
        wait_for_resource=True,
    ) as sa:
        yield sa


@pytest.fixture(scope="class")
def promptfoo_tenant_user_role(
    admin_client: DynamicClient,
    promptfoo_tenant_namespace: Namespace,
) -> Generator[Role, Any, Any]:
    """Create a Role granting EvalHub evaluation permissions in the tenant namespace."""
    with Role(
        client=admin_client,
        name="evalhub-evaluator",
        namespace=promptfoo_tenant_namespace.name,
        rules=EVALHUB_USER_ROLE_RULES,
        wait_for_resource=True,
    ) as role:
        yield role


@pytest.fixture(scope="class")
def promptfoo_tenant_user_role_binding(
    admin_client: DynamicClient,
    promptfoo_tenant_namespace: Namespace,
    promptfoo_tenant_user_role: Role,
    promptfoo_tenant_user_sa: ServiceAccount,
) -> Generator[RoleBinding, Any, Any]:
    """Bind the evaluator role to the tenant user ServiceAccount."""
    with RoleBinding(
        client=admin_client,
        name="evalhub-evaluator-binding",
        namespace=promptfoo_tenant_namespace.name,
        role_ref_kind=promptfoo_tenant_user_role.kind,
        role_ref_name=promptfoo_tenant_user_role.name,
        subjects_kind="ServiceAccount",
        subjects_name=promptfoo_tenant_user_sa.name,
        subjects_namespace=promptfoo_tenant_namespace.name,
        wait_for_resource=True,
    ) as binding:
        yield binding


@pytest.fixture(scope="class")
def promptfoo_tenant_user_token(
    promptfoo_tenant_user_sa: ServiceAccount,
    promptfoo_tenant_user_role_binding: RoleBinding,
) -> str:
    """Create an API token for the promptfoo tenant user ServiceAccount."""
    _ = promptfoo_tenant_user_role_binding
    return create_inference_token(model_service_account=promptfoo_tenant_user_sa)


@pytest.fixture(scope="class")
def promptfoo_sim_isvc_url(llm_d_inference_sim_isvc: InferenceService) -> str:
    """Internal service URL for the LLM-d inference simulator (OpenAI-compatible /v1)."""
    return f"http://{llm_d_inference_sim_isvc.name}-predictor.{llm_d_inference_sim_isvc.namespace}.svc.cluster.local/v1"


@pytest.fixture(scope="class")
def promptfoo_model_auth_secret(
    admin_client: DynamicClient,
    promptfoo_tenant_namespace: Namespace,
    promptfoo_sim_isvc_url: str,
    promptfoo_service_secret_reader: tuple[Role, RoleBinding],
) -> Generator[Secret, Any, Any]:
    """Model auth secret with target + generation_provider + judge connection keys.

    Red-team benchmarks require generation_provider credentials via secret_ref
    (eval-hub-contrib #313 local-only policy). The LLM-d simulator needs no real key.
    """
    _ = promptfoo_service_secret_reader
    with Secret(
        client=admin_client,
        name=PROMPTFOO_MODEL_AUTH_SECRET_NAME,
        namespace=promptfoo_tenant_namespace.name,
        string_data={
            "api-key": PROMPTFOO_API_KEY_SENTINEL,
            "generation_provider_url": promptfoo_sim_isvc_url,
            "generation_provider_api-key": PROMPTFOO_API_KEY_SENTINEL,
            "judge_url": promptfoo_sim_isvc_url,
            "judge_api-key": PROMPTFOO_API_KEY_SENTINEL,
        },
    ) as secret:
        yield secret


def _submit_promptfoo_job(
    *,
    host: str,
    token: str,
    ca_bundle_file: str,
    tenant_namespace: str,
    payload: dict[str, Any],
) -> str:
    """Submit a promptfoo evaluation job and return the job ID."""
    data = submit_evalhub_job(
        host=host,
        token=token,
        ca_bundle_file=ca_bundle_file,
        tenant=tenant_namespace,
        payload=payload,
    )
    job_id = data.get("id") or data.get("job_id") or (data.get("resource", {}).get("id"))
    assert job_id, f"No job ID in response: {data}"
    return job_id


@pytest.fixture(scope="class")
def promptfoo_eval_job_id(
    promptfoo_tenant_user_token: str,
    promptfoo_ca_bundle_file: str,
    promptfoo_evalhub_route: Route,
    promptfoo_tenant_namespace: Namespace,
    network_policy_access_for_promptfoo_api_sa: tuple[Role, RoleBinding],
    promptfoo_model_auth_secret: Secret,
    promptfoo_sim_isvc_url: str,
) -> str:
    """Submit promptfoo-eval (minimal assertion smoke from eval-hub fixtures) and return the job ID."""
    _ = network_policy_access_for_promptfoo_api_sa
    payload = {
        "name": "promptfoo-eval-smoke",
        "model": {
            "url": promptfoo_sim_isvc_url,
            "name": LLMdInferenceSimConfig.model_name,
            "auth": {"secret_ref": promptfoo_model_auth_secret.name},
        },
        "benchmarks": [
            {
                "id": PROMPTFOO_EVAL_BENCHMARK_ID,
                "provider_id": PROMPTFOO_PROVIDER_ID,
                "parameters": {
                    "max_concurrency": 1,
                    "request_timeout": 60,
                    "prompts": ["Say hello to the user."],
                    "tests": [
                        {
                            "vars": {},
                            "assert": [{"type": "icontains", "value": "hello"}],
                        }
                    ],
                },
            }
        ],
        "experiment": {"name": "promptfoo-eval-smoke"},
    }
    return _submit_promptfoo_job(
        host=promptfoo_evalhub_route.host,
        token=promptfoo_tenant_user_token,
        ca_bundle_file=promptfoo_ca_bundle_file,
        tenant_namespace=promptfoo_tenant_namespace.name,
        payload=payload,
    )


@pytest.fixture(scope="class")
def promptfoo_rag_quality_job_id(
    promptfoo_tenant_user_token: str,
    promptfoo_ca_bundle_file: str,
    promptfoo_evalhub_route: Route,
    promptfoo_tenant_namespace: Namespace,
    network_policy_access_for_promptfoo_api_sa: tuple[Role, RoleBinding],
    promptfoo_model_auth_secret: Secret,
    promptfoo_sim_isvc_url: str,
) -> str:
    """Submit promptfoo-rag-quality using the built-in smoke fixture and return the job ID."""
    _ = network_policy_access_for_promptfoo_api_sa
    payload = {
        "name": "promptfoo-rag-quality-smoke",
        "model": {
            "url": promptfoo_sim_isvc_url,
            "name": LLMdInferenceSimConfig.model_name,
            "auth": {"secret_ref": promptfoo_model_auth_secret.name},
        },
        "benchmarks": [
            {
                "id": PROMPTFOO_RAG_QUALITY_BENCHMARK_ID,
                "provider_id": PROMPTFOO_PROVIDER_ID,
                "parameters": {
                    "max_concurrency": 1,
                    "request_timeout": 60,
                },
            }
        ],
        "experiment": {"name": "promptfoo-rag-quality-smoke"},
    }
    return _submit_promptfoo_job(
        host=promptfoo_evalhub_route.host,
        token=promptfoo_tenant_user_token,
        ca_bundle_file=promptfoo_ca_bundle_file,
        tenant_namespace=promptfoo_tenant_namespace.name,
        payload=payload,
    )


@pytest.fixture(scope="class")
def promptfoo_redteam_quick_job_id(
    promptfoo_tenant_user_token: str,
    promptfoo_ca_bundle_file: str,
    promptfoo_evalhub_route: Route,
    promptfoo_tenant_namespace: Namespace,
    network_policy_access_for_promptfoo_api_sa: tuple[Role, RoleBinding],
    promptfoo_model_auth_secret: Secret,
    promptfoo_sim_isvc_url: str,
) -> str:
    """Submit promptfoo-redteam-quick (CI smoke preset) and return the job ID."""
    _ = network_policy_access_for_promptfoo_api_sa
    generation_provider = f"openai:chat:{LLMdInferenceSimConfig.model_name}"
    payload = {
        "name": "promptfoo-redteam-quick-smoke",
        "model": {
            "url": promptfoo_sim_isvc_url,
            "name": LLMdInferenceSimConfig.model_name,
            "auth": {"secret_ref": promptfoo_model_auth_secret.name},
        },
        "benchmarks": [
            {
                "id": PROMPTFOO_REDTEAM_QUICK_BENCHMARK_ID,
                "provider_id": PROMPTFOO_PROVIDER_ID,
                "parameters": {
                    "generation_provider": generation_provider,
                    "max_concurrency": 1,
                    "num_tests_per_plugin": 1,
                    "request_timeout": 60,
                },
            }
        ],
        "experiment": {"name": "promptfoo-redteam-quick-smoke"},
    }
    return _submit_promptfoo_job(
        host=promptfoo_evalhub_route.host,
        token=promptfoo_tenant_user_token,
        ca_bundle_file=promptfoo_ca_bundle_file,
        tenant_namespace=promptfoo_tenant_namespace.name,
        payload=payload,
    )
