"""Verify stream continuity and tenant access across payload-processor rollouts."""

import json
import os
import re
import sys
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from threading import Event
from typing import Any
from uuid import uuid4

import pytest
import requests
from kubernetes.dynamic import DynamicClient
from ocp_resources.deployment import Deployment
from ocp_resources.pod import Pod
from ocp_resources.resource import ResourceEditor
from ocp_resources.secret import Secret
from timeout_sampler import TimeoutSampler

from tests.ai_gateway.image_constants import AiGatewayImages
from tests.ai_gateway.models_as_a_service.multitenancy.external_model.utils import (
    SA_SERVICE_CA,
    TENANT_EXTERNAL_MODEL_READY_TIMEOUT,
    admitted_user_namespace,
    external_model_stack,
    gateway_ref,
    serve_external_model_in_tenant,
    wait_for_credential_copy,
    wait_for_no_credential_copy,
    wait_until,
)
from tests.ai_gateway.models_as_a_service.praxis.constants import PRAXIS_POST_PROCESSING_CONTAINER_CONFIG_ARG
from tests.ai_gateway.models_as_a_service.praxis.utils import (
    legacy_ipp_post_processing_deployment_name,
    legacy_ipp_pre_processing_deployment_name,
)
from tests.ai_gateway.models_as_a_service.upgrade.utils import legacy_migration_upstream
from tests.ai_gateway.models_as_a_service.utils import maas_http_session
from utilities.constants import MAAS_GATEWAY_NAMESPACE
from utilities.logger import RedactedString
from utilities.resources.external_model import ExternalModel
from utilities.resources.external_provider import ExternalProvider
from utilities.resources.maastenantconfig import MaasTenantConfig

ROLLOUT_TOKEN_LIMIT = 100000
PRAXIS_ROLLOUT_IMAGE = AiGatewayImages.PRAXIS_ROLLOUT


def _post_receipt(session: requests.Session, served: dict[str, Any], api_key: str | None = None) -> int:
    """Send one request without retries and validate every successful provider receipt.

    Args:
        session: Thread-local HTTP session.
        served: Model, gateway, and expected upstream identity.
        api_key: Foreign key for a negative request; None uses the model's own key.

    Returns:
        The response status code.
    """
    nonce = uuid4().hex
    response = session.post(
        url=served["url"],
        headers={"Authorization": f"Bearer {api_key or served['api_key']}"},
        json={"model": served["model"]["client_name"], "messages": [{"role": "user", "content": nonce}]},
        verify=os.environ.get("REQUESTS_CA_BUNDLE") or True,
        timeout=(10, 10),
    )
    with response:
        if response.status_code == 200:
            try:
                receipt = json.loads(response.json()["choices"][0]["message"]["content"])
            except ValueError, KeyError, IndexError, TypeError:
                raise AssertionError("Successful inference returned no valid provider receipt") from None
            assert receipt == {"provider": served["endpoint"], "nonce": nonce}, "Incorrect provider served inference"
        return response.status_code


def _observe_stream(served: dict[str, Any], progress: Event, stop: Event) -> int:
    """Verify provider identity and ordered stream receipts until the caller stops observation.

    Args:
        served: Model, gateway, and expected upstream identity.
        progress: Set for each chunk; cleared by the caller to require fresh progress.
        stop: Set only after post-rollout traffic has been verified.

    Returns:
        The number of validated stream chunks.
    """
    nonce = uuid4().hex
    count = 0
    try:
        with (
            maas_http_session() as session,
            session.post(
                url=served["url"],
                headers={"Authorization": f"Bearer {served['api_key']}"},
                json={
                    "model": served["model"]["client_name"],
                    "messages": [{"role": "user", "content": nonce}],
                    "stream": True,
                    "max_tokens": 1200,
                },
                stream=True,
                timeout=(10, 15),
            ) as response,
        ):
            assert response.status_code == 200, f"Stream failed with HTTP {response.status_code}"
            assert "text/event-stream" in response.headers.get("Content-Type", "")
            for line in response.iter_lines(chunk_size=1, decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                data = line.removeprefix("data: ")
                assert data != "[DONE]", "Active stream ended before rollout observation finished"
                try:
                    receipt = json.loads(json.loads(data)["choices"][0]["delta"]["content"])
                except ValueError, KeyError, IndexError, TypeError:
                    raise AssertionError("Stream returned an invalid upstream receipt") from None
                assert receipt == {"provider": served["endpoint"], "nonce": nonce, "sequence": count}, (
                    "Stream switched provider or lost/reordered chunks"
                )
                count += 1
                progress.set()
                if stop.is_set():
                    return count
    except requests.RequestException:
        raise AssertionError("Active stream disconnected during rollout") from None
    raise AssertionError("Active stream closed before rollout observation finished")


def _wait_for_processor_rollout(
    deployment: Deployment,
    previous_generation: int,
) -> None:
    """Wait for a new Deployment generation to replace all previous replicas.

    Require a newer observed generation and matching total, updated, available,
    and ready replica counts so old surge replicas cannot still receive traffic.

    Args:
        deployment: Deployment being rolled out.
        previous_generation: Deployment generation observed before the rollout.
    """
    for instance in TimeoutSampler(
        wait_timeout=240,
        sleep=2,
        func=lambda: deployment.instance,
    ):
        generation = int(instance.metadata.generation or 0)
        desired_replicas = int(instance.spec.replicas or 0)
        status = instance.status

        if (
            generation > previous_generation
            and int(status.observedGeneration or 0) >= generation
            and int(status.replicas or 0) == desired_replicas
            and int(status.updatedReplicas or 0) == desired_replicas
            and int(status.availableReplicas or 0) == desired_replicas
            and int(status.readyReplicas or 0) == desired_replicas
        ):
            return


@contextmanager
def _processor_rollout(
    admin_client: DynamicClient,
    models: list[dict[str, Any]],
    target: str,
    image: str | None = None,
) -> Generator[None]:
    """Temporarily roll out selected processors and wait for replacement replicas.

    Args:
        admin_client: Client used to access processor Deployments.
        models: Served models whose tenants' processors should roll out.
        target: Processing, preprocessing, or both processors.
        image: Optional replacement image for the processing container.

    Yields:
        Control after the requested rollouts finish, before restoring their templates.
    """
    patches = {}
    generations = {}
    for served in models:
        tenant = served["case"]["tenant_label_name"]
        names = []
        if target in ("processing", "both"):
            names.append(legacy_ipp_post_processing_deployment_name(aitenant_name=tenant))
        if target in ("preprocessing", "both"):
            names.append(legacy_ipp_pre_processing_deployment_name(aitenant_name=tenant))
        for name in names:
            deployment = Deployment(
                client=admin_client, namespace=MAAS_GATEWAY_NAMESPACE, name=name, ensure_exists=True
            )
            current = deployment.instance.to_dict()
            generations[deployment] = current["metadata"]["generation"]
            template: dict[str, Any] = {"metadata": {"annotations": {"maas-test.opendatahub.io/rollout": uuid4().hex}}}
            if image is not None:
                containers = current["spec"]["template"]["spec"]["containers"]
                processing = [
                    container
                    for container in containers
                    if PRAXIS_POST_PROCESSING_CONTAINER_CONFIG_ARG in (container.get("args") or [])
                ]
                assert len(processing) == 1, "Image update requires an identifiable processing container"
                current_image = processing[0]["image"]
                current_digests = (
                    {current_image.rsplit("sha256:", 1)[-1]}
                    if "@sha256:" in current_image
                    else {
                        status.imageID.rsplit("sha256:", 1)[-1]
                        for pod in Pod.get(
                            client=admin_client,
                            namespace=deployment.namespace,
                            label_selector=",".join(
                                f"{key}={value}" for key, value in current["spec"]["selector"]["matchLabels"].items()
                            ),
                        )
                        for status in (pod.instance.status.get("containerStatuses") or [])
                        if status.name == processing[0]["name"] and "sha256:" in (status.get("imageID") or "")
                    }
                )
                assert current_digests, "Cannot determine the running processing image digest"
                assert image.rsplit("sha256:", 1)[-1] not in current_digests, "Image update must use a different digest"
                template["spec"] = {
                    "containers": [
                        {**container, "image": image} if container["name"] == processing[0]["name"] else container
                        for container in containers
                    ]
                }
            patches[deployment] = {"spec": {"template": template}}
    editors = []
    try:
        for deployment, patch in patches.items():
            editor = ResourceEditor(patches={deployment: patch})
            # Register before applying: an update can fail after reaching the API.
            editors.append((deployment, editor))
            editor.update(backup_resources=True)
        for deployment, generation in generations.items():
            _wait_for_processor_rollout(deployment=deployment, previous_generation=generation)
            if image is not None:
                containers = deployment.instance.spec.template.spec.containers
                assert any(
                    container.image == image and PRAXIS_POST_PROCESSING_CONTAINER_CONFIG_ARG in (container.args or [])
                    for container in containers
                ), "Controller replaced the requested processing image"
        yield
    finally:
        primary_error = sys.exception()
        cleanup_errors = []
        for deployment, editor in reversed(editors):
            try:
                generation = deployment.instance.metadata.generation
                if generation > generations[deployment]:
                    editor.restore()
                    _wait_for_processor_rollout(deployment=deployment, previous_generation=generation)
            except Exception as error:  # ruff: ignore[catch-exception-or-base-exception] -- attempt all restorations and preserve the primary error
                cleanup_errors.append(error)
        if cleanup_errors:
            if primary_error is not None:
                primary_error.add_note(f"Restoring processor deployments also failed ({len(cleanup_errors)} errors)")
            else:
                raise ExceptionGroup("Failed to restore processor deployments", cleanup_errors)


def _assert_inference(session: requests.Session, served: dict[str, Any]) -> None:
    """Require a successful inference response with the expected provider receipt.

    Args:
        session: HTTP session used for inference requests.
        served: Model and expected upstream identity.
    """
    assert _post_receipt(session=session, served=served) == 200


def _assert_tenant_access(session: requests.Session, models: list[dict[str, Any]]) -> None:
    """Check successful inference and reject the other tenant's key.

    Args:
        session: HTTP session used for inference requests.
        models: The two independently served tenant models.
    """
    for index, served in enumerate(models):
        _assert_inference(session=session, served=served)
        foreign_status = _post_receipt(session=session, served=served, api_key=models[1 - index]["api_key"])
        assert foreign_status == 403, f"Foreign tenant key returned HTTP {foreign_status}, expected 403"


def _wait_for_baseline(session: requests.Session, models: list[dict[str, Any]], isolation: bool = True) -> None:
    """Wait for baseline routing, retrying transient transport failures but never certificate errors.

    Args:
        session: HTTP session used for inference requests.
        models: Models whose initial readiness should be checked.
        isolation: Also check foreign-key rejection when using two tenants.
    """

    def check() -> None:
        try:
            if isolation:
                _assert_tenant_access(session=session, models=models)
            else:
                _assert_inference(session=session, served=models[0])
        except requests.exceptions.SSLError:
            raise
        except requests.ConnectionError, requests.Timeout:
            raise AssertionError("Baseline inference transport is not ready") from None

    wait_until(check=check, timeout=TENANT_EXTERNAL_MODEL_READY_TIMEOUT, what="baseline tenant inference")


@pytest.fixture(scope="class")
def rollout_models(
    admin_client: DynamicClient,
    request: pytest.FixtureRequest,
    tenant_external_model_tenants: dict[str, dict[str, str]],
    current_client_token: str,
) -> Generator[list[dict[str, Any]], Any, Any]:
    """Tenant models backed by independently credentialed, streaming TLS upstreams."""
    models = []
    with maas_http_session() as session, ExitStack() as stack, ExitStack() as access_stack:
        tenant_count = getattr(request, "param", {}).get("tenant_count", 2)
        cases = list(tenant_external_model_tenants.values())[:tenant_count]
        for case in cases:
            tenant_config = MaasTenantConfig(client=admin_client, namespace=case["tenant_ns"], name="default-tenant")
            stack.enter_context(
                cm=ResourceEditor(patches={tenant_config: {"spec": {"apiTranslation": {"enabled": True}}}})
            )
            namespace = stack.enter_context(
                cm=admitted_user_namespace(admin_client, "e2e-rollout", case["gateway_name"], teardown=True)
            )
            model_namespace = namespace.name
            assert model_namespace is not None
            credential = RedactedString(value=f"rollout-{uuid4().hex}")
            server_key = stack.enter_context(
                cm=Secret(
                    client=admin_client,
                    namespace=model_namespace,
                    name="upstream-key",
                    string_data={"api-key": str(credential)},
                    teardown=True,
                )
            )
            endpoint = stack.enter_context(
                cm=legacy_migration_upstream(
                    client=admin_client,
                    namespace=model_namespace,
                    credential_secret=server_key,
                    post_upgrade=False,
                    teardown=True,
                )
            )
            model = stack.enter_context(
                cm=external_model_stack(
                    admin_client=admin_client,
                    name="rollout-model",
                    namespace=model_namespace,
                    gateway_refs=[gateway_ref(gateway_name=case["gateway_name"])],
                    credential=str(credential),
                    endpoint=endpoint,
                    provider_path="/v1/chat/completions",
                    provider_config={"tls.caCertificates": SA_SERVICE_CA},
                    teardown=True,
                )
            )
            access = access_stack.enter_context(
                cm=serve_external_model_in_tenant(
                    admin_client=admin_client,
                    request_session_http=session,
                    ocp_token=current_client_token,
                    tenant=case,
                    model_name=model["name"],
                    model_namespace=model["namespace"],
                    token_limit=ROLLOUT_TOKEN_LIMIT,
                    teardown=True,
                )
            )
            wait_for_credential_copy(
                admin_client=admin_client,
                tenant_namespace=case["tenant_ns"],
                source_secret_name=model["secret_name"],
                source_namespace=model["secret_namespace"],
            )
            model["credential"] = credential
            models.append({
                "case": case,
                "model": model,
                "api_key": RedactedString(value=access["api_key"]),
                "endpoint": endpoint,
                "url": f"{case['gateway_url']}/{model['namespace']}/{model['client_name']}/v1/chat/completions",
            })
        try:
            yield models
        finally:
            access_stack.close()
            for served in models:
                model = served["model"]
                external_model = ExternalModel(client=admin_client, namespace=model["namespace"], name=model["name"])
                provider = ExternalProvider(
                    client=admin_client, namespace=model["provider_namespace"], name=model["provider"]
                )
                if external_model.exists:
                    external_model.delete(wait=True)
                if provider.exists:
                    provider.delete(wait=True)
                wait_for_no_credential_copy(
                    admin_client=admin_client,
                    tenant_namespace=served["case"]["tenant_ns"],
                    source_secret_name=model["secret_name"],
                    source_namespace=model["secret_namespace"],
                )


@pytest.mark.tier1
@pytest.mark.usefixtures(
    "maas_subscription_controller_enabled_latest",
    "authorino_tls_configured",
    "maas_gateway_api",
    "aitenant_infra_namespace",
)
class TestPayloadProcessorRollout:
    """Verify stream continuity and tenant access during processor replacement."""

    @pytest.mark.parametrize("rollout_models", [{"tenant_count": 1}], indirect=True, ids=["test_single_tenant"])
    @pytest.mark.parametrize(
        "target",
        [
            pytest.param("processing", id="test_processing_restart"),
            pytest.param("preprocessing", id="test_preprocessing_restart"),
            pytest.param("both", id="test_both_processors_restart"),
        ],
    )
    def test_existing_stream_survives_restart(
        self,
        admin_client: DynamicClient,
        rollout_models: list[dict[str, Any]],
        request_session_http: requests.Session,
        target: str,
    ) -> None:
        """Given an active stream, when processors restart, then the same stream continues in order."""
        served = rollout_models[0]
        _wait_for_baseline(session=request_session_http, models=rollout_models, isolation=False)
        progress = Event()
        stop = Event()
        with ThreadPoolExecutor(max_workers=1) as executor:
            stream = executor.submit(_observe_stream, served=served, progress=progress, stop=stop)  # noqa: FCN001
            try:
                assert progress.wait(timeout=60), "Stream must deliver content before restart"
                with _processor_rollout(admin_client=admin_client, models=rollout_models, target=target):
                    progress.clear()
                    assert progress.wait(timeout=15), "The original stream stopped after restart"
                    progress.clear()
                    assert progress.wait(timeout=15), "The original stream did not sustain progress after restart"
                    assert not stream.done(), "The original stream ended during restart"
                    stop.set()
            finally:
                primary_error = sys.exception()
                stop.set()
                try:
                    stream.result(timeout=45)
                except Exception as stream_error:
                    if primary_error is None:
                        raise
                    primary_error.add_note(
                        f"Collecting the stream result also failed: {type(stream_error).__name__}: {stream_error}"
                    )

    def test_tenant_access_survives_restart(
        self,
        admin_client: DynamicClient,
        rollout_models: list[dict[str, Any]],
        request_session_http: requests.Session,
    ) -> None:
        """Given two tenants, when both processors restart, then inference and tenant isolation still work."""
        _wait_for_baseline(session=request_session_http, models=rollout_models)
        with _processor_rollout(admin_client=admin_client, models=rollout_models, target="both"):
            _assert_tenant_access(session=request_session_http, models=rollout_models)

    @pytest.mark.skipif(not PRAXIS_ROLLOUT_IMAGE, reason="PRAXIS_ROLLOUT_IMAGE is required for an image update")
    def test_tenant_access_survives_image_update(
        self,
        admin_client: DynamicClient,
        rollout_models: list[dict[str, Any]],
        request_session_http: requests.Session,
    ) -> None:
        """Given two tenants, when the processing image changes, then inference and tenant isolation still work."""
        assert re.fullmatch(r".+@sha256:[0-9a-f]{64}", PRAXIS_ROLLOUT_IMAGE), "Supply a digest-pinned Praxis image"
        _wait_for_baseline(session=request_session_http, models=rollout_models)
        with _processor_rollout(
            admin_client=admin_client, models=rollout_models, target="processing", image=PRAXIS_ROLLOUT_IMAGE
        ):
            _assert_tenant_access(session=request_session_http, models=rollout_models)
