from collections.abc import Callable
from urllib.parse import urlsplit

import pytest
import requests
from kubernetes.dynamic import DynamicClient
from ocp_resources.deployment import Deployment
from ocp_resources.endpoint_slice import EndpointSlice
from ocp_resources.maas_model_ref import MaaSModelRef
from ocp_resources.resource import ResourceEditor
from ocp_resources.service import Service
from timeout_sampler import TimeoutSampler

from tests.ai_gateway.models_as_a_service.guardrails.constants import (
    CLEAN_PROMPT,
    GUARDRAIL_CHECK_HEADER_PREFIX,
    GUARDRAIL_VIOLATION_ERROR_CODE,
    INPUT_CHECK_NAME,
    INPUT_RAIL_FLOW,
    NEMO_CALLOUT_HASH_ANNOTATION,
    NEMO_PII_CONFIG_ID,
    OUTPUT_CHECK_NAME,
    OUTPUT_RAIL_FLOW,
    PII_EMAIL,
    PII_PROMPT,
    STREAMING_WITH_OUTPUT_GUARDRAIL_MESSAGE,
    STREAMING_WITH_OUTPUT_GUARDRAIL_STATUS,
)
from tests.ai_gateway.models_as_a_service.guardrails.metrics import GuardrailTraffic
from tests.ai_gateway.models_as_a_service.guardrails.utils import (
    chat_completion_payload,
    guardrail_check_header,
    maas_api_key_for_subscription,
    wait_for_ai_guardrail_bound,
    wait_for_chat_response,
    wait_for_guardrail_checks_compiled,
    wait_for_guardrail_header_catalog,
    wait_for_guardrail_unavailable_selection,
    wait_for_selected_guardrail_checks,
)
from tests.ai_gateway.models_as_a_service.maas_api_key.utils import (
    MAAS_GATEWAY_AUTH_POLICY_NAME,
    wait_for_auth_policy_accepted,
)
from tests.ai_gateway.models_as_a_service.praxis.constants import LEGACY_IPP_POST_PROCESSING_NAME_BASE
from tests.ai_gateway.models_as_a_service.utils import DEFAULT_MAAS_TENANT_NAME, build_maas_headers
from utilities.constants import MAAS_GATEWAY_NAMESPACE
from utilities.general import generate_random_name
from utilities.resources.ai_guardrail import AIGuardrail
from utilities.resources.maa_s_subscription import MaaSSubscription
from utilities.resources.maastenantconfig import MaasTenantConfig
from utilities.resources.nemo_guardrails import NemoGuardrails


@pytest.fixture
def measured_chat(
    admin_client: DynamicClient,
    request_session_http: requests.Session,
    maas_api_infra_namespace: str,
    guardrails_model_ref: MaaSModelRef,
    guardrails_model_url: str,
    guardrail_traffic: GuardrailTraffic,
    guardrail_checks_enforced: None,
) -> Callable[..., requests.Response]:
    """Bind the shared gateway and metrics dependencies for one chat."""

    def post_chat(
        *,
        subscription: MaaSSubscription,
        api_key: str,
        prompt: str,
        nemo: dict[str, str],
        model_requests: int,
        extra_headers: dict[str, str] | None = None,
        stream: bool = False,
    ) -> requests.Response:
        """Wait for policy propagation and a clean echo before measuring one chat."""
        model = guardrails_model_ref.name
        assert model and subscription.namespace
        spec = subscription.instance.spec
        attachments = (spec.get("guardrails") or []) + (spec.modelRefs[0].get("guardrails") or [])
        check_headers = {
            guardrail_check_header(
                namespace=subscription.namespace, guardrail_name=attachment.ref.name, check_name=check_name
            )
            for attachment in attachments
            for check_name in attachment.checks
        }

        wait_for_selected_guardrail_checks(
            request_session_http=request_session_http,
            maas_api_infra_namespace=maas_api_infra_namespace,
            subscription=subscription,
            model_ref=guardrails_model_ref,
            expected_check_ids={header.removeprefix(GUARDRAIL_CHECK_HEADER_PREFIX) for header in check_headers},
        )
        wait_for_guardrail_header_catalog(
            admin_client=admin_client,
            policy_name=MAAS_GATEWAY_AUTH_POLICY_NAME,
            expected_headers=check_headers,
            exact=False,
        )
        wait_for_auth_policy_accepted(
            admin_client=admin_client, policy_name=MAAS_GATEWAY_AUTH_POLICY_NAME, namespace=MAAS_GATEWAY_NAMESPACE
        )
        wait_for_guardrail_checks_compiled(
            admin_client=admin_client,
            check_headers=sorted(check_headers),
            require_config_hash=True,
        )

        headers = {**build_maas_headers(token=api_key), "Connection": "close"}
        # Warm up authentication and prove that the simulator serves this key before measuring.
        probe = wait_for_chat_response(
            request_session_http=request_session_http,
            model_url=guardrails_model_url,
            headers=headers,
            payload=chat_completion_payload(model=model, prompt=CLEAN_PROMPT),
            is_expected=lambda response: response.status_code == 200 and CLEAN_PROMPT in response.text,
            description="normal API-key chat to reach the echo model",
        )
        assert CLEAN_PROMPT in probe.json()["choices"][0]["message"]["content"]

        return guardrail_traffic.post(
            url=guardrails_model_url,
            headers={**headers, **(extra_headers or {})},
            payload=chat_completion_payload(model=model, prompt=prompt, stream=stream),
            nemo=nemo,
            model_requests=model_requests,
        )

    return post_chat


@pytest.mark.usefixtures("guardrails_maas_auth_policy", "maas_api_gateway_reachable")
@pytest.mark.ai_safety
@pytest.mark.tier1
class TestMaaSGuardrailCallouts:
    """Verify callout counters through MaaS, Authorino, and Praxis on an idle test gateway."""

    def test_no_selection(
        self,
        measured_chat: Callable[..., requests.Response],
        unguarded_subscription: MaaSSubscription,
        unguarded_api_key: str,
    ) -> None:
        """Given no checks, when a prompt contains PII, then the model echoes it without a NeMo call."""
        response = measured_chat(
            subscription=unguarded_subscription,
            api_key=unguarded_api_key,
            prompt=PII_PROMPT,
            nemo={},
            model_requests=1,
        )
        assert response.status_code == 200
        assert PII_PROMPT in response.json()["choices"][0]["message"]["content"]

    def test_input_only(
        self,
        measured_chat: Callable[..., requests.Response],
        input_guarded_subscription: MaaSSubscription,
        input_guarded_api_key: str,
    ) -> None:
        """Given input protection, when a clean chat succeeds, then only the request is checked."""
        response = measured_chat(
            subscription=input_guarded_subscription,
            api_key=input_guarded_api_key,
            prompt=CLEAN_PROMPT,
            nemo={"request": "passed"},
            model_requests=1,
        )
        assert response.status_code == 200
        assert CLEAN_PROMPT in response.json()["choices"][0]["message"]["content"]

    def test_output_only(
        self,
        measured_chat: Callable[..., requests.Response],
        output_guarded_subscription: MaaSSubscription,
        output_guarded_api_key: str,
    ) -> None:
        """Given output protection, when a clean chat succeeds, then only the response is checked."""
        response = measured_chat(
            subscription=output_guarded_subscription,
            api_key=output_guarded_api_key,
            prompt=CLEAN_PROMPT,
            nemo={"response": "passed"},
            model_requests=1,
        )
        assert response.status_code == 200
        assert CLEAN_PROMPT in response.json()["choices"][0]["message"]["content"]

    def test_both_phases(
        self,
        measured_chat: Callable[..., requests.Response],
        input_output_guarded_subscription: MaaSSubscription,
        input_output_guarded_api_key: str,
    ) -> None:
        """Given both checks, when a clean chat succeeds, then each phase calls NeMo once."""
        response = measured_chat(
            subscription=input_output_guarded_subscription,
            api_key=input_output_guarded_api_key,
            prompt=CLEAN_PROMPT,
            nemo={"request": "passed", "response": "passed"},
            model_requests=1,
        )
        assert response.status_code == 200
        assert CLEAN_PROMPT in response.json()["choices"][0]["message"]["content"]

    def test_duplicate_checks(
        self,
        measured_chat: Callable[..., requests.Response],
        input_guarded_subscription: MaaSSubscription,
        input_guarded_api_key: str,
    ) -> None:
        """Given duplicate input and model-only output checks, when a chat succeeds, then each phase runs once."""
        subscription = input_guarded_subscription
        spec = subscription.instance.spec
        model_entry = spec.modelRefs[0].to_dict()
        model_entry["guardrails"] = [{**spec.guardrails[0].to_dict(), "checks": [INPUT_CHECK_NAME, OUTPUT_CHECK_NAME]}]
        with ResourceEditor(patches={subscription: {"spec": {"modelRefs": [model_entry]}}}):
            response = measured_chat(
                subscription=subscription,
                api_key=input_guarded_api_key,
                prompt=CLEAN_PROMPT,
                nemo={"request": "passed", "response": "passed"},
                model_requests=1,
            )
            assert response.status_code == 200
            assert CLEAN_PROMPT in response.json()["choices"][0]["message"]["content"]

    def test_input_blocks(
        self,
        measured_chat: Callable[..., requests.Response],
        input_guarded_subscription: MaaSSubscription,
        input_guarded_api_key: str,
    ) -> None:
        """Given input protection, when a prompt contains PII, then NeMo blocks it before inference."""
        response = measured_chat(
            subscription=input_guarded_subscription,
            api_key=input_guarded_api_key,
            prompt=PII_PROMPT,
            nemo={"request": "blocked"},
            model_requests=0,
        )
        assert response.status_code == 403
        assert INPUT_RAIL_FLOW in response.text and PII_EMAIL not in response.text

    def test_output_blocks(
        self,
        measured_chat: Callable[..., requests.Response],
        output_guarded_subscription: MaaSSubscription,
        output_guarded_api_key: str,
    ) -> None:
        """Given output protection, when the model echoes PII, then the gateway replaces the completion."""
        response = measured_chat(
            subscription=output_guarded_subscription,
            api_key=output_guarded_api_key,
            prompt=PII_PROMPT,
            nemo={"response": "blocked"},
            model_requests=1,
        )
        assert response.status_code == 200
        body = response.json()
        assert "choices" not in body and PII_EMAIL not in response.text
        error = body["error"]
        assert error["type"] == "guardrail_violation"
        assert error["code"] == GUARDRAIL_VIOLATION_ERROR_CODE
        assert OUTPUT_RAIL_FLOW in error["message"]

    def test_selection_header_denied(
        self,
        measured_chat: Callable[..., requests.Response],
        input_guarded_subscription: MaaSSubscription,
        input_guarded_api_key: str,
        input_check_header: str,
    ) -> None:
        """Given an input check, when a client tries to disable it, then authorization denies the chat."""
        response = measured_chat(
            subscription=input_guarded_subscription,
            api_key=input_guarded_api_key,
            prompt=CLEAN_PROMPT,
            extra_headers={input_check_header: "false"},
            nemo={},
            model_requests=0,
        )
        assert response.status_code in (401, 403)
        assert CLEAN_PROMPT not in response.text and INPUT_RAIL_FLOW not in response.text

    def test_output_guarded_sse_denied(
        self,
        measured_chat: Callable[..., requests.Response],
        output_guarded_subscription: MaaSSubscription,
        output_guarded_api_key: str,
    ) -> None:
        """Given output protection, when streaming is requested, then MaaS rejects it before any callout."""
        response = measured_chat(
            subscription=output_guarded_subscription,
            api_key=output_guarded_api_key,
            prompt=CLEAN_PROMPT,
            stream=True,
            nemo={},
            model_requests=0,
        )
        assert response.status_code == STREAMING_WITH_OUTPUT_GUARDRAIL_STATUS
        assert response.text == STREAMING_WITH_OUTPUT_GUARDRAIL_MESSAGE

    def test_check_changes_and_removal_apply_to_existing_key(
        self,
        admin_client: DynamicClient,
        request_session_http: requests.Session,
        base_url: str,
        current_client_token: str,
        maas_api_infra_namespace: str,
        guardrails_model_ref: MaaSModelRef,
        guardrails_model_url: str,
        pii_ai_guardrail: AIGuardrail,
        input_guarded_subscription: MaaSSubscription,
        input_check_header: str,
        guardrail_traffic: GuardrailTraffic,
    ) -> None:
        """Given a bound API key, when a check moves to output, is removed, then is detached,
        the same key sees the new phase, then denial, then an unguarded echo on fresh connections.
        """
        wait_for_guardrail_checks_compiled(
            admin_client=admin_client, check_headers=[input_check_header], require_config_hash=True
        )
        deployment = Deployment(
            client=admin_client, name=LEGACY_IPP_POST_PROCESSING_NAME_BASE, namespace=MAAS_GATEWAY_NAMESPACE
        )
        previous_hash = deployment.instance.spec.template.metadata.annotations[NEMO_CALLOUT_HASH_ANNOTATION]
        with maas_api_key_for_subscription(
            request_session_http=request_session_http,
            base_url=base_url,
            ocp_user_token=current_client_token,
            subscription=input_guarded_subscription,
        ) as api_key:
            headers = {**build_maas_headers(token=api_key), "Connection": "close"}
            model = guardrails_model_ref.name
            assert model
            wait_for_chat_response(
                request_session_http=request_session_http,
                model_url=guardrails_model_url,
                headers=headers,
                payload=chat_completion_payload(model=model, prompt=CLEAN_PROMPT),
                is_expected=lambda response: response.status_code == 200 and CLEAN_PROMPT in response.text,
                description="active input check allows a clean echo",
            )
            payload = chat_completion_payload(model=model, prompt=PII_PROMPT)
            wait_for_chat_response(
                request_session_http=request_session_http,
                model_url=guardrails_model_url,
                headers=headers,
                payload=payload,
                is_expected=lambda response: response.status_code == 403 and INPUT_RAIL_FLOW in response.text,
                description="active input check blocks PII",
            )

            with ResourceEditor(
                patches={
                    pii_ai_guardrail: {
                        "spec": {
                            "checks": [{"name": INPUT_CHECK_NAME, "configId": NEMO_PII_CONFIG_ID, "phases": ["Output"]}]
                        }
                    }
                }
            ):
                wait_for_ai_guardrail_bound(ai_guardrail=pii_ai_guardrail)
                wait_for_selected_guardrail_checks(
                    request_session_http=request_session_http,
                    maas_api_infra_namespace=maas_api_infra_namespace,
                    subscription=input_guarded_subscription,
                    model_ref=guardrails_model_ref,
                    expected_check_ids={input_check_header.removeprefix(GUARDRAIL_CHECK_HEADER_PREFIX)},
                )
                wait_for_guardrail_checks_compiled(
                    admin_client=admin_client,
                    check_headers=[input_check_header],
                    require_config_hash=True,
                    previous_config_hash=previous_hash,
                )
                output_block = guardrail_traffic.post(
                    url=guardrails_model_url,
                    headers=headers,
                    payload=payload,
                    nemo={"response": "blocked"},
                    model_requests=1,
                )
                assert output_block.status_code == 200
                output_body = output_block.json()
                assert "choices" not in output_body and PII_EMAIL not in output_block.text
                assert output_body["error"]["code"] == GUARDRAIL_VIOLATION_ERROR_CODE
                assert OUTPUT_RAIL_FLOW in output_body["error"]["message"]

                previous_hash = deployment.instance.spec.template.metadata.annotations[NEMO_CALLOUT_HASH_ANNOTATION]
                pii_ai_guardrail.update(
                    resource_dict={
                        "metadata": {"name": pii_ai_guardrail.name},
                        "spec": {
                            "checks": [
                                {"name": OUTPUT_CHECK_NAME, "configId": NEMO_PII_CONFIG_ID, "phases": ["Output"]}
                            ]
                        },
                    }
                )
                wait_for_ai_guardrail_bound(ai_guardrail=pii_ai_guardrail)
                wait_for_guardrail_unavailable_selection(
                    request_session_http=request_session_http,
                    maas_api_infra_namespace=maas_api_infra_namespace,
                    subscription=input_guarded_subscription,
                    model_ref=guardrails_model_ref,
                )
                # Authorino retains the last valid catalog while a reference is unresolved.
                # Selection must deny immediately; the header disappears after detachment.
                wait_for_guardrail_checks_compiled(
                    admin_client=admin_client,
                    check_headers=[],
                    absent_headers=(input_check_header,),
                    require_config_hash=True,
                    previous_config_hash=previous_hash,
                )
                denied = guardrail_traffic.post(
                    url=guardrails_model_url, headers=headers, payload=payload, nemo={}, model_requests=0
                )
                assert denied.status_code == 403
                reasons = denied.headers.get("x-ext-auth-reason", "").split(",")
                assert "guardrail_unavailable" in {reason.strip() for reason in reasons}
                assert PII_EMAIL not in denied.text

                with ResourceEditor(patches={input_guarded_subscription: {"spec": {"guardrails": []}}}):
                    wait_for_selected_guardrail_checks(
                        request_session_http=request_session_http,
                        maas_api_infra_namespace=maas_api_infra_namespace,
                        subscription=input_guarded_subscription,
                        model_ref=guardrails_model_ref,
                        expected_check_ids=set(),
                    )
                    wait_for_guardrail_header_catalog(
                        admin_client=admin_client,
                        policy_name=MAAS_GATEWAY_AUTH_POLICY_NAME,
                        expected_headers=set(),
                        exact=False,
                        absent_headers=frozenset({input_check_header}),
                    )
                    allowed = guardrail_traffic.post(
                        url=guardrails_model_url, headers=headers, payload=payload, nemo={}, model_requests=1
                    )
                    assert allowed.status_code == 200
                    assert PII_PROMPT in allowed.json()["choices"][0]["message"]["content"]

    @pytest.mark.usefixtures("guardrail_checks_enforced")
    def test_output_guardrail_fails_closed_when_nemo_is_unreachable(
        self,
        admin_client: DynamicClient,
        request_session_http: requests.Session,
        guardrails_model_ref: MaaSModelRef,
        guardrails_model_url: str,
        guardrails_nemo_server: NemoGuardrails,
        pii_ai_guardrail: AIGuardrail,
        output_guarded_api_key: str,
        output_check_header: str,
        guardrail_traffic: GuardrailTraffic,
    ) -> None:
        """Given a working output check, when NeMo loses its serving endpoints,
        then Praxis attempts the check but replaces the model output with an evaluation error.
        """
        headers = {**build_maas_headers(token=output_guarded_api_key), "Connection": "close"}
        model = guardrails_model_ref.name
        assert model
        payload = chat_completion_payload(model=model, prompt=CLEAN_PROMPT)
        wait_for_chat_response(
            request_session_http=request_session_http,
            model_url=guardrails_model_url,
            headers=headers,
            payload=payload,
            is_expected=lambda response: response.status_code == 200 and CLEAN_PROMPT in response.text,
            description="working output-guarded API-key chat",
        )
        allowed = guardrail_traffic.post(
            url=guardrails_model_url, headers=headers, payload=payload, nemo={"response": "passed"}, model_requests=1
        )
        assert allowed.status_code == 200
        assert CLEAN_PROMPT in allowed.json()["choices"][0]["message"]["content"]

        deployment = Deployment(
            client=admin_client, name=LEGACY_IPP_POST_PROCESSING_NAME_BASE, namespace=MAAS_GATEWAY_NAMESPACE
        )
        previous_hash = deployment.instance.spec.template.metadata.annotations[NEMO_CALLOUT_HASH_ANNOTATION]
        binding_status = pii_ai_guardrail.instance.status
        hostname = urlsplit(url=binding_status.providerEndpoint).hostname
        assert hostname, "Accepted guardrail must publish the NeMo service endpoint"
        service = Service(
            client=admin_client,
            name=hostname.split(".")[0],
            namespace=guardrails_nemo_server.instance.status.workloadNamespace,
            ensure_exists=True,
        )
        selector = {"guardrails-e2e": generate_random_name(prefix="no-endpoints")}
        with (
            ResourceEditor(patches={service: {"spec": {"selector": selector}}}),
            # Roll ExtProc so an existing pooled NeMo connection cannot bypass the outage.
            ResourceEditor(patches={pii_ai_guardrail: {"spec": {"provider": {"timeout": "4s"}}}}),
        ):
            for slices in TimeoutSampler(
                wait_timeout=60,
                sleep=2,
                func=lambda: list(
                    EndpointSlice.get(
                        client=admin_client,
                        namespace=service.namespace,
                        label_selector=f"kubernetes.io/service-name={service.name}",
                    )
                ),
            ):
                if not any(
                    endpoint.conditions.get("ready", True)
                    for endpoint_slice in slices
                    for endpoint in endpoint_slice.instance.endpoints or []
                ):
                    break

            wait_for_ai_guardrail_bound(ai_guardrail=pii_ai_guardrail)
            assert pii_ai_guardrail.instance.status.bindingRevision == binding_status.bindingRevision
            wait_for_guardrail_checks_compiled(
                admin_client=admin_client,
                check_headers=[output_check_header],
                require_config_hash=True,
                previous_config_hash=previous_hash,
            )
            # A Service without endpoints can reject the connection or drop it, depending on the dataplane.
            denied = guardrail_traffic.post(
                url=guardrails_model_url,
                headers=headers,
                payload=payload,
                nemo={"response": frozenset({"transport_error", "timeout"})},
                model_requests=1,
            )
            assert denied.status_code == 200
            body = denied.json()
            assert "choices" not in body and CLEAN_PROMPT not in denied.text
            assert body["error"]["type"] == "guardrail_error"
            assert body["error"]["code"] == "evaluation_failed"

    def test_api_translation_rejects_output_guardrails(
        self,
        admin_client: DynamicClient,
        pii_ai_guardrail: AIGuardrail,
        output_guarded_subscription: MaaSSubscription,
        request_session_http: requests.Session,
        maas_api_infra_namespace: str,
        guardrails_model_ref: MaaSModelRef,
    ) -> None:
        """Given a bound output check, when the tenant enables API translation,
        then the controller rejects the policy and MaaS refuses to select it.
        """
        tenant = MaasTenantConfig(
            client=admin_client,
            namespace=output_guarded_subscription.namespace,
            name=DEFAULT_MAAS_TENANT_NAME,
            ensure_exists=True,
        )
        with ResourceEditor(patches={tenant: {"spec": {"apiTranslation": {"enabled": True}}}}):
            for policy in TimeoutSampler(wait_timeout=300, sleep=5, func=lambda: pii_ai_guardrail.instance):
                if any(
                    condition.type == "Accepted"
                    and condition.status == "False"
                    and condition.reason == "OutputChecksUnsupported"
                    and condition.observedGeneration == policy.metadata.generation
                    for condition in (policy.status or {}).get("conditions", [])
                ):
                    break
            selection = wait_for_guardrail_unavailable_selection(
                request_session_http=request_session_http,
                maas_api_infra_namespace=maas_api_infra_namespace,
                subscription=output_guarded_subscription,
                model_ref=guardrails_model_ref,
            )
            assert "selectedGuardrailChecks" not in selection
        wait_for_ai_guardrail_bound(ai_guardrail=pii_ai_guardrail)
