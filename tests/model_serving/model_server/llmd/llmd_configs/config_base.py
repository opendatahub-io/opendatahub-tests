"""Base configuration class for LLMInferenceService resources."""

import os
from typing import Any

import pytest
import structlog
from kubernetes.dynamic import DynamicClient

from tests.model_serving.model_server.llmd.constants import LLMD_TESTS_SUPPORTED_ACCELERATORS
from tests.model_serving.model_server.llmd.utils import (
    detect_accelerators,
    find_matching_llminferenceserviceconfig,
    log_accelerator_selection,
    log_base_refs_selection,
)
from tests.model_serving.model_server.utils import (
    CONNECTION_PATH_ANNOTATION,
    CONNECTIONS_ANNOTATION,
    get_worker_architecture,
    is_arm64_cluster,
    skip_test,
)
from utilities.constants import Labels
from utilities.infra import is_disconnected_cluster
from utilities.resources.llm_inference_service import LLMInferenceService

LOGGER = structlog.get_logger(name=__name__)

# Spyre LLMInferenceServiceConfig CRs share accelerator/topology annotations across architectures,
# so the CR is chosen by its name suffix. Keys are kubernetes.io/arch values.
SPYRE_CR_ARCH_SUFFIX = {"amd64": "x86", "ppc64le": "ppc64le", "s390x": "s390x"}


class LLMISvcConfig:
    """Base configuration for an LLMInferenceService resource.

    Subclass and override class attributes or classmethods for each test scenario.
    Pass the class directly to create_llmisvc_from_config — no instantiation needed.
    """

    name = ""
    model_name = None
    storage_uri = ""
    replicas = 1
    container_image = None
    enable_auth = False
    wait_timeout = 420
    base_refs = None
    # Whether to wait for Ready (and workload pods) after creation. Smoke/injection-only
    # variants set this to False since they never schedule a pod.
    wait = True

    # default values for expectation pods count
    expected_vllm_pod_count = 1
    expected_inference_pool_pod_count = 1

    # ── ConnectionsAPI storage-strategy axis ──────────────────────────────
    # When True, storage is driven by a ConnectionsAPI connection Secret (resolved by the
    # `connection_secret_fixture` fixture) instead of a static `storage_uri`. `connection_secret_name`
    # and `connection_bucket` are bound at fixture-time via `with_overrides` — never set directly on
    # a class body.
    use_connection: bool = False
    connection_secret_fixture: str | None = None
    connection_path: str | None = None
    connection_secret_name: str | None = None
    connection_bucket: str | None = None

    @classmethod
    def container_resources(cls):
        return {}

    @classmethod
    def container_env(cls):
        """Base environment variables for the vLLM container.

        Subclasses may either:
        - Call super().container_env() + [...] to extend the base env vars (used by CpuConfig)
        - Return a fresh list to fully replace (used by prefix cache configs that need
          exclusive control over VLLM_ADDITIONAL_ARGS)
        """
        return [
            {"name": "VLLM_LOGGING_LEVEL", "value": "DEBUG"},
        ]

    @classmethod
    def router_config(cls):
        return {
            "scheduler": {"configRef": "kserve-config-llm-scheduler"},
            "route": {},
            "gateway": {},
        }

    @classmethod
    def annotations(cls):
        result = {
            "prometheus.io/port": "8000",
            "prometheus.io/path": "/metrics",
            "security.opendatahub.io/enable-auth": str(cls.enable_auth).lower(),
        }

        # ConnectionsAPI annotations. Not set unless `use_connection` is set.
        if not cls.use_connection:
            return result
        assert cls.connection_secret_name is not None, "connection_secret_name must be bound via with_overrides"
        result[CONNECTIONS_ANNOTATION] = cls.connection_secret_name
        if cls.connection_path:
            result[CONNECTION_PATH_ANNOTATION] = cls.connection_path

        return result

    @classmethod
    def verify_injection(cls, llmisvc: LLMInferenceService) -> None:
        """Assert the ConnectionsAPI webhook injected the expected fields. No-op for static configs.

        `use_connection` subclasses must override this — the base implementation only guards
        against a connection config that forgets to, rather than asserting anything itself.
        """
        assert not cls.use_connection, f"{cls.__name__} sets use_connection=True but never overrides verify_injection"

    @classmethod
    def prefill_config(cls):
        return None

    @classmethod
    def kv_cache_offloading(cls):
        return None

    @classmethod
    def template_volumes(cls):
        return None

    _node_selector: dict[str, str] | None = None

    @classmethod
    def template_node_selector(cls) -> dict[str, str] | None:
        return cls._node_selector

    @classmethod
    def worker_config(cls):
        return None

    @classmethod
    def parallelism_config(cls):
        return None

    @classmethod
    def labels(cls):
        return {}

    @classmethod
    def describe(cls, namespace: str = ""):
        """Return a formatted config summary for log output."""
        border = "=" * 60
        lines = [
            border,
            f"  Config: {cls.__name__}",
            border,
            f"  namespace:       {namespace}",
            f"  name:            {cls.name}",
            f"  storage_uri:     {cls.storage_uri}",
            f"  replicas:        {cls.replicas}",
            f"  container_image: {cls.container_image or '(default)'}",
            f"  auth:            {cls.annotations().get('security.opendatahub.io/enable-auth', 'false')}",
            f"  resources:       {cls.container_resources() or '(none)'}",
            f"  wait_timeout:    {cls.wait_timeout}",
        ]
        return lines

    @classmethod
    def format_describe(cls, namespace: str = ""):
        """Return a formatted config summary for log output."""
        border = "=" * 60
        lines = cls.describe(namespace=namespace)
        lines.append(border + "\n")
        return "\n".join(lines)

    @classmethod
    def with_overrides(cls, **overrides):
        """Create a derived config class with overridden attributes."""
        return type(f"{cls.__name__}_custom", (cls,), overrides)

    # ── Probes ─────────────────────────────────────────────────────────
    # Probes are set permissively so they never interfere with tests.
    # The test's wait_timeout is the only gate for pass/fail.
    # Override in a subclass only if a test explicitly validates probe behavior.

    @classmethod
    def startup_probe(cls) -> dict:
        return {
            "httpGet": {"path": "/health", "port": 8000, "scheme": "HTTPS"},
            "initialDelaySeconds": 0,
            "periodSeconds": 10,
            "timeoutSeconds": 5,
            "failureThreshold": 360,
        }

    @classmethod
    def liveness_probe(cls) -> dict:
        return {
            "httpGet": {"path": "/health", "port": 8000, "scheme": "HTTPS"},
            "initialDelaySeconds": 3600,
            "periodSeconds": 60,
            "timeoutSeconds": 60,
            "failureThreshold": 10,
        }

    @classmethod
    def readiness_probe(cls) -> dict:
        return {
            "httpGet": {"path": "/health", "port": 8000, "scheme": "HTTPS"},
            "initialDelaySeconds": 0,
            "periodSeconds": 10,
            "timeoutSeconds": 5,
            "failureThreshold": 360,
        }


class CpuConfig(LLMISvcConfig):
    """CPU inference configuration using a versioned CPU LLMInferenceServiceConfig."""

    accelerator_config_name_regex = r"^(?!.*fast-)"

    @classmethod
    def build(cls, client: DynamicClient) -> type:
        """Resolve all cluster-dependent CPU configuration.

        1. Skip on ARM64 and ppc64le clusters, where llm-d CPU inference is not enabled.
        2. Skip on disconnected clusters when the model storage is HuggingFace.
        3. Resolve the matching CPU ``LLMInferenceServiceConfig`` CR (base_refs).
        4. Return a derived config class with ``base_refs`` bound.
        """
        supported_topology = "workload-single-node"

        if is_arm64_cluster(client=client):
            skip_test(reason="llm-d CPU inference is not supported on arm64 clusters")

        if cls.storage_uri.startswith("hf://") and is_disconnected_cluster(client=client):
            skip_test(reason="HuggingFace storage not available on disconnected clusters")

        # The LLMInferenceServiceConfig for CPU inference is found by
        # accelerators=[] and topologies=['workload-single-node']
        result = find_matching_llminferenceserviceconfig(
            client=client,
            accelerator=None,
            topology=supported_topology,
            name_regex=cls.accelerator_config_name_regex,
        )
        log_base_refs_selection(
            accelerator=None,
            topology=supported_topology,
            name_regex=cls.accelerator_config_name_regex,
            result=result,
        )

        if not result.matched:
            pytest.fail(
                "No LLMInferenceServiceConfig matched the CPU base-ref selection. See logs above for details.",
                pytrace=False,
            )

        overrides: dict[str, Any] = {"base_refs": [{"name": result.matched}]}
        if get_worker_architecture(client=client) == "ppc64le":
            ppc64le_image = (
                os.environ.get("LLMD_CPU_PPC64LE_IMAGE")
                or "registry.redhat.io/rhaii/vllm-cpu-pz-rhel9@sha256:f501128481850a44d3226edf59709550b079e6729eef4e293d05b07234dd11c9"
            )
            overrides["container_image"] = cls.container_image or ppc64le_image
            overrides["_node_selector"] = {"kubernetes.io/arch": "ppc64le"}

        return cls.with_overrides(**overrides)

    @classmethod
    def container_env(cls):
        # vLLM arguments to reduce engine startup time
        # --max-num-seqs 20
        # --max-model-len 128
        # --enforce-eager
        return super().container_env() + [
            {
                "name": "VLLM_ADDITIONAL_ARGS",
                "value": "--max-num-seqs 20 --max-model-len 128 --enforce-eager --ssl-ciphers ECDHE+AESGCM:DHE+AESGCM",
            },
        ]

    @classmethod
    def container_resources(cls):
        return {
            "limits": {"cpu": "4", "memory": "16Gi"},
            "requests": {"cpu": "2", "memory": "8Gi"},
        }


class GpuConfig(LLMISvcConfig):
    """GPU inference base. Call build(client) to detect accelerator, skip, and bind."""

    enable_auth = False
    wait_timeout = 600

    # default GPU requirements
    min_gpus_per_node = 1
    min_nodes = 1
    min_total_gpus = 1
    supported_accelerators = LLMD_TESTS_SUPPORTED_ACCELERATORS

    # supported-topologies values must be consistent with the samples
    # API and Dashboard usage.  See odh-model-controller docs:
    # features/samples/llm-d/llm-d-ui-flow-mechanics.md
    # features/llm-d/samples/samples-api.md
    supported_topology = "workload-single-node"

    # Default accelerator resource name used when the cluster has NVIDIA GPUs.
    # Overridden by build() after accelerator detection (e.g. "amd.com/gpu" on AMD clusters).
    accelerator = "nvidia.com/gpu"

    # Excludes fast-image CRs by default. Fast image subclasses override
    # with a positive regex (e.g. ".*fast-1$").
    accelerator_config_name_regex = "^(?!.*fast-)"

    # When True, pytest.skip instead of pytest.fail when no CR matches.
    # Fast image subclasses set this to True.
    optional_base_refs = False

    # When True, the llmisvc fixture validates AWS credentials before deploying (S3-backed configs).
    validate_aws_config = False

    # Prefix-cache test knobs; accelerator-specific configs override them (e.g. Spyre).
    verify_cache_hits = True
    insecure_tls = False
    prefix_cache_prompt = None

    # Resolved by _select_base_refs at build time; set explicitly to skip discovery.
    base_refs = None

    @classmethod
    def build(cls, client: DynamicClient) -> type:
        """Resolve all cluster-dependent config.

        1. Skip on disconnected clusters when the model storage is HuggingFace.
        2. Detect which GPU accelerator to use.
        3. Resolve which LLMInferenceServiceConfig CR (base_refs) to use.
        4. Return a derived config class with both bound.
        """
        if cls.storage_uri.startswith("hf://") and is_disconnected_cluster(client=client):
            skip_test(reason="HuggingFace storage not available on disconnected clusters")
        accelerator = cls._select_accelerator(client=client)
        base_refs = (
            cls.base_refs
            if cls.base_refs is not None
            else cls._select_base_refs(client=client, accelerator=accelerator)
        )
        return cls.with_overrides(accelerator=accelerator, base_refs=base_refs)

    @classmethod
    def _select_accelerator(cls, client: DynamicClient) -> str:
        """Select the GPU accelerator to use for this test.

        Scans worker nodes, filters to ``cls.supported_accelerators``, and
        picks the type with the most total GPUs (node count as tiebreaker).
        Skips the test if no accelerator meets ``min_gpus_per_node``, ``min_nodes``,
        and ``min_total_gpus``.

        Uses ``cls.supported_accelerators``, ``cls.min_gpus_per_node``,
        ``cls.min_nodes``, and ``cls.min_total_gpus`` to filter and qualify.

        Args:
            client: Kubernetes dynamic client.

        Returns:
            The accelerator resource name (e.g. ``nvidia.com/gpu``).
        """
        # detected_nodes is a list of {"name": node_name, "resources": {resource: count}}
        detected_nodes = detect_accelerators(client=client)

        # Keep only accelerator types that this config supports (e.g. nvidia.com/gpu, amd.com/gpu)
        supported_nodes = []
        for node in detected_nodes:
            supported = {
                resource_name: resource_count
                for resource_name, resource_count in node["resources"].items()
                if resource_name in cls.supported_accelerators
            }
            if supported:
                supported_nodes.append(supported)

        # For each accelerator type, count total nodes/GPUs and qualifying nodes/GPUs.
        candidates: dict[str, dict[str, int]] = {}
        for node in supported_nodes:
            for resource_name, resource_count in node.items():
                if resource_name not in candidates:
                    candidates[resource_name] = {
                        "total_gpus": 0,
                        "total_nodes": 0,
                        "qualifying_gpus": 0,
                        "qualifying_nodes": 0,
                    }
                candidates[resource_name]["total_gpus"] += resource_count
                candidates[resource_name]["total_nodes"] += 1
                if resource_count >= cls.min_gpus_per_node:
                    candidates[resource_name]["qualifying_gpus"] += resource_count
                    candidates[resource_name]["qualifying_nodes"] += 1

        # Keep only accelerator types with enough qualifying nodes for the current test
        qualified = {
            resource_name: node_stats
            for resource_name, node_stats in candidates.items()
            if node_stats["qualifying_nodes"] >= cls.min_nodes and node_stats["qualifying_gpus"] >= cls.min_total_gpus
        }

        # Skip the test if no accelerator type meets the requirements
        if not qualified:
            supported = ", ".join(cls.supported_accelerators)
            if not detected_nodes:
                cluster_state = "No GPU nodes detected in the cluster."
            else:
                if candidates:
                    gpu_summary = {r: (s["total_gpus"], s["total_nodes"]) for r, s in candidates.items()}
                else:
                    gpu_summary: dict[str, tuple[int, int]] = {}
                    for node in detected_nodes:
                        for r, count in node["resources"].items():
                            gpus, nodes = gpu_summary.get(r, (0, 0))
                            gpu_summary[r] = (gpus + count, nodes + 1)
                parts = [f"{r}: {gpus} GPU(s) across {nodes} node(s)" for r, (gpus, nodes) in gpu_summary.items()]
                cluster_state = "Detected " + ", ".join(parts) + "."
            reason = (
                f"No supported accelerator found for {cls.__name__}.\n"
                f"  This test can run on [{supported}] and requires:\n"
                f"  - at least {cls.min_gpus_per_node} GPU(s) per node\n"
                f"  - at least {cls.min_nodes} node(s) with GPU\n"
                f"  - at least {cls.min_total_gpus} GPU(s) in total\n"
                f"  {cluster_state}"
            )
            skip_test(reason=reason)

        # Pick the accelerator type with the most qualifying GPUs, then most nodes as tiebreaker
        selected_resource = max(
            qualified,
            key=lambda resource_name: (
                qualified[resource_name]["qualifying_gpus"],
                qualified[resource_name]["qualifying_nodes"],
            ),
        )
        selected_stats = qualified[selected_resource]
        log_accelerator_selection(
            config_name=cls.__name__,
            detected_nodes=detected_nodes,
            selected=selected_resource,
            qualifying_gpus=selected_stats["qualifying_gpus"],
            qualifying_nodes=selected_stats["qualifying_nodes"],
        )
        return selected_resource

    @classmethod
    def _select_base_refs(cls, client: DynamicClient, accelerator: str) -> list[dict[str, str]]:
        """Select the LLMInferenceServiceConfig CR (base_refs) for this test.

        - **NVIDIA** (non-optional): returns ``[]`` — the controller uses
          the built-in CUDA template.
        - **Non-NVIDIA** (non-optional): discovers the matching CR.
          Fails if not found (no built-in fallback).
        - **optional_base_refs=True**: discovers the CR.
          Skips if not found.

        Uses ``cls.accelerator_config_name_regex`` and ``cls.supported_topology``
        to filter CRs.

        Args:
            client: Kubernetes dynamic client.
            accelerator: The accelerator resource name from ``_select_accelerator``.

        Returns:
            ``[{"name": cr_name}]`` if a CR is selected, or ``[]`` for default CUDA.
        """
        is_nvidia = accelerator == Labels.Nvidia.NVIDIA_COM_GPU
        name_regex = cls.accelerator_config_name_regex

        if is_nvidia and not cls.optional_base_refs:
            log_base_refs_selection(
                accelerator=accelerator,
                topology=cls.supported_topology,
                name_regex=name_regex,
            )
            return []

        if accelerator == Labels.Spyre.SPYRE_COM_GPU:
            architecture = get_worker_architecture(client=client)
            suffix = SPYRE_CR_ARCH_SUFFIX.get(architecture)
            if suffix is None:
                skip_test(reason=f"No Spyre LLMInferenceServiceConfig for worker architecture {architecture!r}")
            name_regex = rf"(?=.*ibm-spyre-{suffix}$){name_regex}"

        result = find_matching_llminferenceserviceconfig(
            client=client,
            accelerator=accelerator,
            topology=cls.supported_topology,
            name_regex=name_regex,
        )
        log_base_refs_selection(
            accelerator=accelerator,
            topology=cls.supported_topology,
            name_regex=name_regex,
            result=result,
        )

        if result.matched:
            return [{"name": result.matched}]

        if cls.optional_base_refs:
            reason = (
                f"No LLMInferenceServiceConfig CR matching '{name_regex}'\n"
                f"  accelerator='{accelerator}' topology='{cls.supported_topology}'\n"
                f"  optional_base_refs=True — skipping. See logs above for details."
            )
            skip_test(reason=reason)

        pytest.fail(
            f"No LLMInferenceServiceConfig CR matched accelerator='{accelerator}'"
            f" topology='{cls.supported_topology}'. See logs above for details.",
            pytrace=False,
        )

    @classmethod
    def describe(cls, namespace: str = ""):
        """Extend base describe with GPU-specific fields."""
        lines = super().describe(namespace=namespace)
        lines += [
            f"  gpu_resource:    {cls.gpu_resource_name()}",
            f"  base_refs:       {cls.base_refs or '(default CUDA)'}",
        ]
        return lines

    @classmethod
    def gpu_resource_name(cls):
        """Return the Kubernetes GPU resource name (e.g. nvidia.com/gpu, amd.com/gpu)."""
        return cls.accelerator

    @classmethod
    def container_resources(cls):
        """Return resource requests and limits including the detected GPU resource."""
        gpu_name = cls.gpu_resource_name()
        return {
            "limits": {"cpu": "2", "memory": "16Gi", gpu_name: "1"},
            "requests": {"cpu": "1", "memory": "8Gi", gpu_name: "1"},
        }
