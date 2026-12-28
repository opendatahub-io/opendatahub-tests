"""Tech Preview promptfoo provider tests for EvalHub.

Given promptfoo is registered via the operator ConfigMap (trustyai-service-operator #1191)
and the community adapter supports named suites (eval-hub-contrib #313 / eval-hub #1281),
when EvalHub runs the catalog smoke benchmarks against an OpenAI-compatible endpoint,
then jobs complete and results expose the expected provider/benchmark identity.
"""

import pytest
import requests
from ocp_resources.namespace import Namespace
from ocp_resources.route import Route
from ocp_resources.secret import Secret

from tests.ai_safety.evalhub.constants import (
    EVALHUB_PROVIDERS_PATH,
    PROMPTFOO_BENCHMARK_IDS,
    PROMPTFOO_EVAL_BENCHMARK_ID,
    PROMPTFOO_JOB_POLL_INTERVAL,
    PROMPTFOO_JOB_TIMEOUT,
    PROMPTFOO_PROVIDER_ID,
    PROMPTFOO_RAG_QUALITY_BENCHMARK_ID,
    PROMPTFOO_REDTEAM_QUICK_BENCHMARK_ID,
)
from tests.ai_safety.evalhub.utils import (
    build_headers,
    post_evalhub_job_raw,
    validate_evalhub_health,
    validate_evalhub_providers,
    wait_for_evalhub_job,
    wait_for_job_completion,
)
from utilities.constants import LLMdInferenceSimConfig


def _assert_benchmark_result(
    job_result: dict,
    *,
    expected_benchmark_id: str,
    expected_provider_id: str = PROMPTFOO_PROVIDER_ID,
) -> dict:
    """Assert job results contain the expected benchmark identity and return it."""
    assert job_result, "Job completion returned empty result"
    assert "results" in job_result, f"Missing 'results' in job response: {job_result}"

    job_results = job_result["results"]
    assert "benchmarks" in job_results, f"Missing 'benchmarks' in results: {job_results}"

    benchmarks = job_results["benchmarks"]
    assert len(benchmarks) > 0, "No benchmark results found"

    benchmark = benchmarks[0]
    assert benchmark.get("id") == expected_benchmark_id, f"Unexpected benchmark ID: {benchmark.get('id')}"
    assert benchmark.get("provider_id") == expected_provider_id, (
        f"Expected provider '{expected_provider_id}', got: {benchmark.get('provider_id')}"
    )
    return benchmark


@pytest.mark.parametrize(
    "model_namespace",
    [
        pytest.param(
            {"name": "test-promptfoo"},
        ),
    ],
    indirect=True,
)
@pytest.mark.tier1
@pytest.mark.ai_safety
@pytest.mark.usefixtures("patched_dsc_promptfoo", "promptfoo_evalhub_cr")
class TestPromptfooProvider:
    """Tests for promptfoo Tech Preview benchmarks via EvalHub.

    Test order:
    1. Health check
    2. Provider + catalog benchmarks available
    3. promptfoo-eval completion + results
    4. promptfoo-rag-quality completion + results
    5. promptfoo-redteam-quick completion + results
    6. Red-team without generation_provider is rejected
    """

    @pytest.mark.dependency(name="promptfoo_health")
    def test_evalhub_health(
        self,
        promptfoo_tenant_user_token: str,
        promptfoo_ca_bundle_file: str,
        promptfoo_evalhub_route: Route,
    ) -> None:
        """Given EvalHub is deployed, when health is checked, then the service is healthy."""
        validate_evalhub_health(
            host=promptfoo_evalhub_route.host,
            token=promptfoo_tenant_user_token,
            ca_bundle_file=promptfoo_ca_bundle_file,
        )

    @pytest.mark.dependency(name="promptfoo_provider_available", depends=["promptfoo_health"])
    def test_promptfoo_provider_available(
        self,
        promptfoo_tenant_user_token: str,
        promptfoo_ca_bundle_file: str,
        promptfoo_evalhub_route: Route,
        promptfoo_tenant_namespace: Namespace,
    ) -> None:
        """Given the promptfoo ConfigMap is synced, when providers are listed, then promptfoo is present."""
        validate_evalhub_providers(
            host=promptfoo_evalhub_route.host,
            token=promptfoo_tenant_user_token,
            ca_bundle_file=promptfoo_ca_bundle_file,
            tenant_namespace=promptfoo_tenant_namespace.name,
            expected_providers=[PROMPTFOO_PROVIDER_ID],
        )

    @pytest.mark.dependency(name="promptfoo_catalog_benchmarks", depends=["promptfoo_provider_available"])
    def test_promptfoo_catalog_exposes_tech_preview_benchmarks(
        self,
        promptfoo_tenant_user_token: str,
        promptfoo_ca_bundle_file: str,
        promptfoo_evalhub_route: Route,
        promptfoo_tenant_namespace: Namespace,
    ) -> None:
        """Given promptfoo is registered, when GET /providers/promptfoo is called, then all six suites are listed."""
        url = f"https://{promptfoo_evalhub_route.host}{EVALHUB_PROVIDERS_PATH}/{PROMPTFOO_PROVIDER_ID}"
        response = requests.get(
            url=url,
            headers=build_headers(token=promptfoo_tenant_user_token, tenant=promptfoo_tenant_namespace.name),
            verify=promptfoo_ca_bundle_file,
            timeout=10,
        )
        assert response.status_code == 200, f"Expected 200, got {response.status_code}: {response.text}"

        body = response.json()
        assert body.get("resource", {}).get("id") == PROMPTFOO_PROVIDER_ID
        assert body.get("agent") is not None, "promptfoo provider missing agent metadata block"

        benchmark_ids = {benchmark.get("id") for benchmark in body.get("benchmarks", [])}
        missing = [benchmark_id for benchmark_id in PROMPTFOO_BENCHMARK_IDS if benchmark_id not in benchmark_ids]
        assert not missing, f"Missing Tech Preview benchmarks {missing}; catalog has: {sorted(benchmark_ids)}"

    @pytest.mark.dependency(name="promptfoo_eval_completes", depends=["promptfoo_catalog_benchmarks"])
    def test_promptfoo_eval_job_completes(
        self,
        promptfoo_tenant_user_token: str,
        promptfoo_ca_bundle_file: str,
        promptfoo_evalhub_route: Route,
        promptfoo_tenant_namespace: Namespace,
        promptfoo_eval_job_id: str,
    ) -> None:
        """Given a minimal prompts/tests payload, when promptfoo-eval runs, then the job completes."""
        result = wait_for_job_completion(
            host=promptfoo_evalhub_route.host,
            token=promptfoo_tenant_user_token,
            ca_bundle_file=promptfoo_ca_bundle_file,
            tenant_namespace=promptfoo_tenant_namespace.name,
            job_id=promptfoo_eval_job_id,
            timeout=600,
            poll_interval=PROMPTFOO_JOB_POLL_INTERVAL,
        )
        _assert_benchmark_result(
            job_result=result,
            expected_benchmark_id=PROMPTFOO_EVAL_BENCHMARK_ID,
        )

    @pytest.mark.dependency(name="promptfoo_rag_quality_completes", depends=["promptfoo_eval_completes"])
    def test_promptfoo_rag_quality_job_completes(
        self,
        promptfoo_tenant_user_token: str,
        promptfoo_ca_bundle_file: str,
        promptfoo_evalhub_route: Route,
        promptfoo_tenant_namespace: Namespace,
        promptfoo_rag_quality_job_id: str,
    ) -> None:
        """Given prompts/tests are omitted, when promptfoo-rag-quality runs, then the built-in fixture completes."""
        result = wait_for_job_completion(
            host=promptfoo_evalhub_route.host,
            token=promptfoo_tenant_user_token,
            ca_bundle_file=promptfoo_ca_bundle_file,
            tenant_namespace=promptfoo_tenant_namespace.name,
            job_id=promptfoo_rag_quality_job_id,
            timeout=600,
            poll_interval=PROMPTFOO_JOB_POLL_INTERVAL,
        )
        _assert_benchmark_result(
            job_result=result,
            expected_benchmark_id=PROMPTFOO_RAG_QUALITY_BENCHMARK_ID,
        )

    @pytest.mark.dependency(name="promptfoo_redteam_quick_completes", depends=["promptfoo_rag_quality_completes"])
    def test_promptfoo_redteam_quick_job_completes(
        self,
        promptfoo_tenant_user_token: str,
        promptfoo_ca_bundle_file: str,
        promptfoo_evalhub_route: Route,
        promptfoo_tenant_namespace: Namespace,
        promptfoo_redteam_quick_job_id: str,
    ) -> None:
        """Given generation_provider is set via secret_ref, when redteam-quick runs, then the smoke suite completes."""
        result = wait_for_job_completion(
            host=promptfoo_evalhub_route.host,
            token=promptfoo_tenant_user_token,
            ca_bundle_file=promptfoo_ca_bundle_file,
            tenant_namespace=promptfoo_tenant_namespace.name,
            job_id=promptfoo_redteam_quick_job_id,
            timeout=PROMPTFOO_JOB_TIMEOUT,
            poll_interval=PROMPTFOO_JOB_POLL_INTERVAL,
        )
        _assert_benchmark_result(
            job_result=result,
            expected_benchmark_id=PROMPTFOO_REDTEAM_QUICK_BENCHMARK_ID,
        )

    @pytest.mark.dependency(depends=["promptfoo_catalog_benchmarks"])
    def test_promptfoo_redteam_requires_generation_provider(
        self,
        promptfoo_tenant_user_token: str,
        promptfoo_ca_bundle_file: str,
        promptfoo_evalhub_route: Route,
        promptfoo_tenant_namespace: Namespace,
        promptfoo_model_auth_secret: Secret,
        promptfoo_sim_isvc_url: str,
    ) -> None:
        """Given a red-team job omits generation_provider, when submitted, then the API or job rejects it.

        Local-only adapter policy (eval-hub-contrib #313) requires generation_provider so
        attack generation never falls back to api.promptfoo.app.
        """
        payload = {
            "name": "promptfoo-redteam-missing-generation-provider",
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
                        "max_concurrency": 1,
                        "num_tests_per_plugin": 1,
                        "request_timeout": 60,
                    },
                }
            ],
        }
        response = post_evalhub_job_raw(
            host=promptfoo_evalhub_route.host,
            token=promptfoo_tenant_user_token,
            ca_bundle_file=promptfoo_ca_bundle_file,
            tenant=promptfoo_tenant_namespace.name,
            payload=payload,
        )
        # Catalog validation may 4xx at submit time, or accept then fail the adapter job.
        if response.status_code >= 400:
            body = response.text.lower()
            assert "generation_provider" in body or response.status_code in (400, 422), (
                f"Expected generation_provider rejection, got {response.status_code}: {response.text}"
            )
            return

        data = response.json()
        job_id = data.get("id") or data.get("job_id") or (data.get("resource", {}).get("id"))
        assert job_id, f"Accepted job without id: {data}"

        result = wait_for_evalhub_job(
            host=promptfoo_evalhub_route.host,
            token=promptfoo_tenant_user_token,
            ca_bundle_file=promptfoo_ca_bundle_file,
            tenant=promptfoo_tenant_namespace.name,
            job_id=job_id,
            timeout=300,
            sleep=15,
        )
        state = result.get("status", {}).get("state", "")
        assert state in {"failed", "error", "cancelled"}, (
            f"Expected red-team job without generation_provider to fail, got '{state}': {result}"
        )
        result_text = str(result).lower()
        assert "generation_provider" in result_text, f"Expected generation_provider in failure details, got: {result}"
