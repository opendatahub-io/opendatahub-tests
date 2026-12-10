"""Utilities for LLM Deployment (LLMD) resources."""

import json
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, ClassVar, Protocol

import pytest
import structlog
from kubernetes.client.exceptions import ApiException
from kubernetes.dynamic import DynamicClient
from kubernetes.dynamic.exceptions import ResourceNotFoundError
from ocp_resources.gateway import Gateway
from ocp_resources.node import Node
from ocp_resources.route import Route
from timeout_sampler import TimeoutWatch
from urllib3.exceptions import HTTPError

from utilities.constants import Timeout
from utilities.image_constants import SharedImages
from utilities.infra import is_disconnected_cluster
from utilities.llmd_constants import (
    KServeGateway,
    LLMDGateway,
)
from utilities.resources.llm_inference_service import LLMInferenceService

LOGGER = structlog.get_logger(name=__name__)


class LLMISvcConfigProtocol(Protocol):
    """Structural contract for class-based LLMInferenceService configurations."""

    name: ClassVar[str]
    model_name: ClassVar[str | None]
    storage_uri: ClassVar[str]
    replicas: ClassVar[int]
    container_image: ClassVar[str | None]
    base_refs: ClassVar[list[dict[str, str]] | None]

    def container_resources(self) -> dict[str, Any]: ...

    def container_env(self) -> list[dict[str, str]]: ...

    def startup_probe(self) -> dict[str, Any]: ...

    def liveness_probe(self) -> dict[str, Any]: ...

    def readiness_probe(self) -> dict[str, Any]: ...

    def template_volumes(self) -> list[dict[str, Any]] | None: ...

    def prefill_config(self) -> dict[str, Any] | None: ...

    def annotations(self) -> dict[str, str]: ...

    def labels(self) -> dict[str, str]: ...

    def router_config(self) -> dict[str, Any]: ...

    def worker_config(self) -> dict[str, Any] | None: ...

    def parallelism_config(self) -> dict[str, Any] | None: ...

    def kv_cache_offloading(self) -> dict[str, Any] | None: ...

    def format_describe(self, namespace: str = "") -> str: ...


@contextmanager
def create_llmd_gateway(
    client: DynamicClient,
    name: str = LLMDGateway.DEFAULT_NAME,
    namespace: str = LLMDGateway.DEFAULT_NAMESPACE,
    gateway_class_name: str = LLMDGateway.DEFAULT_GATEWAY_CLASS,
    listeners: list[dict[str, Any]] | None = None,
    infrastructure: dict[str, Any] | None = None,
    wait_for_condition: bool = True,
    timeout: int = 300,
    teardown: bool = True,
) -> Generator[Gateway]:
    """
    Context manager to create and manage a Gateway resource using ocp_resources.

    Args:
        client: Kubernetes dynamic client
        name: Gateway name
        namespace: Gateway namespace
        gateway_class_name: The name of the GatewayClass resource
        listeners: List of listener configurations
        infrastructure: Infrastructure configuration
        wait_for_condition: Whether to wait for the gateway to be programmed
        timeout: Timeout in seconds for waiting
        teardown: Whether to clean up the resource

    Yields:
        Gateway: The created Gateway resource
    """
    if listeners is None:
        listeners = [
            {
                "name": "http",
                "port": 80,
                "protocol": "HTTP",
                "allowedRoutes": {"namespaces": {"from": "All"}},
            }
        ]

    if infrastructure is None:
        infrastructure = {"labels": {KServeGateway.LABEL: KServeGateway.INGRESS_GATEWAY}}
    existing_gateway = Gateway(
        client=client,
        name=name,
        namespace=namespace,
        api_group=KServeGateway.API_GROUP,
    )
    if existing_gateway.exists:
        LOGGER.info(f"Reusing existing Gateway {name} in namespace {namespace}")
        if wait_for_condition:
            existing_gateway.wait_for_condition(
                condition="Programmed",
                status="True",
                timeout=timeout,
            )
        yield existing_gateway
    elif is_disconnected_cluster(client=client):
        raise RuntimeError(
            f"Gateway {name} in namespace {namespace} does not exist on a disconnected cluster. "
            "The gateway must be pre-created by CI using configure-llmd-gateway.sh."
        )
    else:
        gateway_body = {
            "apiVersion": f"{KServeGateway.API_GROUP}/v1",
            "kind": "Gateway",
            "metadata": {
                "name": name,
                "namespace": namespace,
            },
            "spec": {
                "gatewayClassName": gateway_class_name,
                "listeners": listeners,
                "infrastructure": infrastructure,
            },
        }

        with Gateway(
            client=client,
            teardown=teardown,
            kind_dict=gateway_body,
            api_group="gateway.networking.k8s.io",
        ) as gateway:
            if wait_for_condition:
                LOGGER.info(f"Waiting for Gateway {name} to be programmed...")
                gateway.wait_for_condition(
                    condition="Programmed",
                    status="True",
                    timeout=timeout,
                )
                LOGGER.info(f"Gateway {name} is programmed and ready")

            yield gateway


def _get_llm_config_references(enable_prefill_decode: bool = False, disable_scheduler: bool = False) -> dict[str, str]:
    """
    Get LLMInferenceServiceConfig references based on configuration type.

    Uses existing cluster configs instead of hardcoding complex configurations:
    - kserve-config-llm-template: Standard main template
    - kserve-config-llm-scheduler: Scheduler configuration
    - kserve-config-llm-prefill-template: Prefill template
    - kserve-config-llm-decode-template: Decode template

    Args:
        enable_prefill_decode: Enable prefill/decode pattern
        disable_scheduler: Disable scheduler (no-scheduler pattern)

    Returns:
        Dict with config references for the specified pattern
    """
    base_configs = {
        "template_ref": "kserve-config-llm-template",
    }

    if enable_prefill_decode:
        base_configs.update({
            "prefill_template_ref": "kserve-config-llm-prefill-template",
            "decode_template_ref": "kserve-config-llm-decode-template",
            "scheduler_ref": "kserve-config-llm-scheduler",
        })
    elif not disable_scheduler:
        base_configs["scheduler_ref"] = "kserve-config-llm-scheduler"

    return base_configs


@contextmanager
def create_llmisvc_from_config(
    config_cls: LLMISvcConfigProtocol,
    namespace: str,
    client: DynamicClient,
    service_account: str | None = None,
    teardown: bool = True,
) -> Generator[LLMInferenceService]:
    """Create an LLMInferenceService from an LLM-d configuration class.

    Args:
        config_cls: Resolved LLM-d configuration class.
        namespace: Namespace in which to create the service.
        client: Kubernetes dynamic client.
        service_account: Optional service account for model storage access.
        teardown: Whether to delete the service when the context exits.

    Yields:
        The created LLMInferenceService.
    """
    model: dict[str, Any] = {"uri": config_cls.storage_uri}
    if config_cls.model_name:
        model["name"] = config_cls.model_name

    main_container: dict[str, Any] = {"name": "main"}
    main_container.update({
        key: value
        for key, value in {
            "image": config_cls.container_image,
            "resources": config_cls.container_resources(),
            "env": config_cls.container_env(),
            "startupProbe": config_cls.startup_probe(),
            "livenessProbe": config_cls.liveness_probe(),
            "readinessProbe": config_cls.readiness_probe(),
        }.items()
        if value
    })

    template: dict[str, Any] = {"containers": [main_container]}
    if service_account:
        template["serviceAccountName"] = service_account

    volumes = config_cls.template_volumes()
    if volumes:
        template["volumes"] = volumes

    prefill = config_cls.prefill_config()
    if prefill and service_account and "template" in prefill:
        prefill["template"]["serviceAccountName"] = service_account

    LOGGER.info(f"\n{config_cls.format_describe(namespace=namespace)}")
    with LLMInferenceService(
        client=client,
        name=config_cls.name,
        namespace=namespace,
        annotations=config_cls.annotations(),
        label=config_cls.labels(),
        teardown=teardown,
        model=model,
        replicas=config_cls.replicas,
        router=config_cls.router_config(),
        template=template,
        base_refs=config_cls.base_refs,
        prefill=prefill,
        worker=config_cls.worker_config(),
        parallelism=config_cls.parallelism_config(),
        kv_cache_offloading=config_cls.kv_cache_offloading(),
    ) as llm_service:
        yield llm_service


def skip_vllm_cpu_on_arm64(client: DynamicClient, container_image: str | None) -> None:
    """Skip CPU vLLM deployments when the cluster runs on arm64.

    ``SharedImages.VLLM_CPU`` (registry.redhat.io/rhaiis/vllm-cpu-rhel9)
    publishes an amd64-only manifest. On arm64 nodes the pod is unschedulable
    (no matching manifest for linux/arm64), the LLMInferenceService never
    becomes Ready, and the test fails on a 15-minute setup timeout that gives
    no hint of the real cause.

    The check only runs for the CPU vLLM image; GPU runtimes are unaffected.

    TODO: Remove this skip and the arm64 special case once a multi-arch
    (amd64 + arm64) vLLM CPU image is available. When it is, update
    ``SharedImages.VLLM_CPU`` to that image and delete this helper and its
    call in ``create_llmisvc``.

    Args:
        client: Kubernetes dynamic client.
        container_image: Container image requested for the LLMInferenceService.
    """
    if container_image != SharedImages.VLLM_CPU:
        return

    try:
        architectures = {node.instance.status.nodeInfo.architecture for node in Node.get(client=client)}
    except (ApiException, HTTPError, ResourceNotFoundError, AttributeError) as error:
        LOGGER.warning(f"Unable to determine cluster architecture: {error}; not skipping")
        return

    if architectures == {"arm64"}:
        pytest.skip(
            reason=(
                "arm64 cluster detected: the vLLM CPU image is amd64-only, so the "
                "LLMInferenceService cannot become Ready. Remove this skip when a "
                "multi-arch vLLM CPU image is available."
            )
        )


@contextmanager
def create_llmisvc(
    client: DynamicClient,
    name: str,
    namespace: str,
    storage_uri: str | None = None,
    storage_key: str | None = None,
    storage_path: str | None = None,
    replicas: int = 1,
    wait: bool = True,
    enable_auth: bool = False,
    router_config: dict[str, Any] | None = None,
    container_image: str | None = None,
    container_resources: dict[str, Any] | None = None,
    container_env: list[dict[str, str]] | None = None,
    liveness_probe: dict[str, Any] | None = None,
    readiness_probe: dict[str, Any] | None = None,
    image_pull_secrets: list[str] | None = None,
    service_account: str | None = None,
    volumes: list[dict[str, Any]] | None = None,
    volume_mounts: list[dict[str, Any]] | None = None,
    annotations: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
    timeout: int = Timeout.TIMEOUT_15MIN,
    teardown: bool = True,
    model_name: str | None = None,
    prefill_config: dict[str, Any] | None = None,
    disable_scheduler: bool = False,
    enable_prefill_decode: bool = False,
) -> Generator[LLMInferenceService, Any]:
    """
    Create LLMInferenceService object following the pattern of create_isvc.

    Args:
        client: DynamicClient object
        name: LLMInferenceService name
        namespace: Namespace name
        storage_uri: Storage URI (e.g., 'oci://quay.io/user/model:tag'); alt to storage_key/storage_path  # noqa: IMG001
        storage_key: S3 secret name for authentication (alternative to storage_uri)
        storage_path: S3 path to model (alternative to storage_uri)
        replicas: Number of replicas
        wait: Wait for LLMInferenceService to be ready
        enable_auth: Enable authentication
        router_config: Router configuration (scheduler, route, gateway)
        container_image: Container image
        container_resources: Container resource requirements
        container_env: Container environment variables
        liveness_probe: Liveness probe configuration
        readiness_probe: Readiness probe configuration
        image_pull_secrets: Image pull secrets
        service_account: Service account name
        volumes: Volume configurations
        volume_mounts: Volume mount configurations
        annotations: Additional annotations
        labels: Additional labels
        timeout: Timeout for waiting
        teardown: Whether to clean up on exit
        model_name: Model name (spec.model.name field)
        prefill_config: Prefill configuration for prefill/decode pattern
        disable_scheduler: Disable scheduler in router configuration
        enable_prefill_decode: Enable prefill/decode configuration

    Yields:
        LLMInferenceService: LLMInferenceService object
    """
    skip_vllm_cpu_on_arm64(client=client, container_image=container_image)

    if labels is None:
        labels = {}

    if annotations is None:
        annotations = {}

    if storage_uri:
        model_config = {
            "uri": storage_uri,
        }
    elif storage_key and storage_path:
        # LLMInferenceService requires full URI, construct it from bucket + path
        model_config = {
            "uri": f"s3://ods-ci-wisdom/{storage_path}",
        }
    else:
        raise ValueError("Provide either storage_uri or (storage_key and storage_path) for the model")

    if model_name:
        model_config["name"] = model_name

    config_refs = _get_llm_config_references(
        enable_prefill_decode=enable_prefill_decode, disable_scheduler=disable_scheduler
    )

    if router_config is None:
        if disable_scheduler:
            router_config = {"route": {}}
        elif enable_prefill_decode:
            router_config = {"scheduler": {"configRef": config_refs["scheduler_ref"]}, "route": {}, "gateway": {}}
        else:
            router_config = {"scheduler": {"configRef": config_refs["scheduler_ref"]}, "route": {}, "gateway": {}}

    if container_resources is None:
        raise ValueError("container_resources must be provided for LLMInferenceService")

    if container_env is None:
        container_env = [{"name": "VLLM_LOGGING_LEVEL", "value": "DEBUG"}]
        # CPU vLLM tuning. The previous pierdipi image also needed
        # VLLM_ADDITIONAL_ARGS="--ssl-ciphers ECDHE+AESGCM:DHE+AESGCM" for FIPS;
        # the supported rhaiis/vllm-cpu-rhel9 build is FIPS-capable and rejects
        # that flag ("vllm: error: unrecognized arguments: --ssl-ciphers ...").
        if container_image == SharedImages.VLLM_CPU:
            container_env.append({"name": "VLLM_CPU_KVCACHE_SPACE", "value": "4"})
    template_config: dict[str, Any] = {"configRef": config_refs["template_ref"]}

    if any([
        container_image,
        container_resources,
        container_env,
        liveness_probe,
        readiness_probe,
        volumes,
        service_account,
    ]):
        main_container: dict[str, Any] = {"name": "main"}

        if container_image:
            main_container["image"] = container_image
        if container_resources:
            main_container["resources"] = container_resources
        if container_env:
            main_container["env"] = container_env
        if liveness_probe:
            main_container["livenessProbe"] = liveness_probe
        if readiness_probe:
            main_container["readinessProbe"] = readiness_probe
        if volume_mounts:
            main_container["volumeMounts"] = volume_mounts

        template_config["containers"] = [main_container]

        if volumes:
            template_config["volumes"] = volumes
        if service_account:
            template_config["serviceAccountName"] = service_account
        if image_pull_secrets:
            template_config["imagePullSecrets"] = [{"name": secret} for secret in image_pull_secrets]

    if enable_auth:
        annotations["security.opendatahub.io/enable-auth"] = "true"
    else:
        annotations["security.opendatahub.io/enable-auth"] = "false"

    LOGGER.info(f"Creating LLMInferenceService {name} in namespace {namespace}")

    spec_config = {
        "model": model_config,
        "replicas": replicas,
        "router": router_config,
        "template": template_config,
    }

    if enable_prefill_decode and prefill_config:
        prefill_env: list[dict[str, str]] = container_env if container_env is not None else []
        prefill_template = {
            "containers": [
                {
                    "name": "main",
                    "resources": container_resources,
                    "env": prefill_env,
                }
            ]
        }

        if service_account:
            prefill_template["serviceAccountName"] = service_account  # type: ignore[assignment]

        spec_config["prefill"] = {
            "replicas": prefill_config.get("replicas", 1),
            "template": prefill_template,
        }

    with LLMInferenceService(
        client=client,
        name=name,
        namespace=namespace,
        annotations=annotations,
        label=labels,
        teardown=teardown,
        **spec_config,
    ) as llm_service:
        timeout_watch = TimeoutWatch(timeout=timeout)

        if wait:
            LOGGER.info(f"Waiting for LLMInferenceService {name} to be ready...")
            llm_service.wait_for_condition(
                condition="Ready",
                status="True",
                timeout=timeout_watch.remaining_time(),
            )
            LOGGER.info(f"LLMInferenceService {name} is ready")

        yield llm_service


def get_llm_inference_url(llm_service: LLMInferenceService) -> str:
    """
    Get the base inference URL for an LLMInferenceService.

    Handles both connected clusters (status.url / gateway-external address)
    and disconnected clusters (gateway Route).

    Args:
        llm_service: The LLMInferenceService resource

    Returns:
        str: Base URL to which callers append /v1/chat/completions etc.
    """
    if is_disconnected_cluster(client=llm_service.client):
        return _get_disconnected_inference_url(llm_service=llm_service)

    status = llm_service.instance.status or {}

    if status.get("url"):
        url = status["url"]
        LOGGER.debug(f"Using status.url for {llm_service.name}: {url}")
        return url

    for addr in status.get("addresses") or []:
        if addr.get("name") == "gateway-external" and addr.get("url"):
            url = addr["url"]
            LOGGER.debug(f"Using gateway-external address for {llm_service.name}: {url}")
            return url

    raise ValueError(
        f"No inference URL found for LLMInferenceService {llm_service.name}. Status: {json.dumps(status, indent=2)}"
    )


def _get_disconnected_inference_url(llm_service: LLMInferenceService) -> str:
    """Build inference URL using the gateway Route for disconnected clusters.

    On disconnected clusters the gateway uses ClusterIP instead of LoadBalancer,
    so status.url is not reachable. Resolves via the gateway Route instead.
    """
    route = Route(
        client=llm_service.client,
        name=LLMDGateway.DEFAULT_NAME,
        namespace=LLMDGateway.DEFAULT_NAMESPACE,
    )
    if not route.exists:
        raise RuntimeError(
            f"Gateway Route {LLMDGateway.DEFAULT_NAME} not found in {LLMDGateway.DEFAULT_NAMESPACE}. "
            "Disconnected clusters require the gateway Route to be configured."
        )
    host = route.instance.spec.host
    if not host:
        raise RuntimeError(
            f"Gateway Route {LLMDGateway.DEFAULT_NAME} in {LLMDGateway.DEFAULT_NAMESPACE} "
            "has no host set. Ensure the Route is fully configured."
        )
    return f"https://{host}/{llm_service.namespace}/{llm_service.name}"
