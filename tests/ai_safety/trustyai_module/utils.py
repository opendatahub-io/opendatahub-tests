from ocp_resources.config_map import ConfigMap
from ocp_resources.deployment import Deployment

from tests.ai_safety.trustyai_module.constants import (
    CONDITION_PROVISIONING_SUCCEEDED,
    CONDITION_READY,
)
from utilities.resources.trustyai_module import TrustyAI


def get_condition_status(trustyai_module: TrustyAI, condition_type: str) -> str | None:
    """Return the status string for a module condition type, if present."""
    conditions = trustyai_module.instance.status.conditions or []
    for condition in conditions:
        if condition.type == condition_type:
            return condition.status
    return None


def validate_trustyai_module_ready(trustyai_module: TrustyAI, timeout: int = 300) -> None:
    """Wait until the TrustyAI module CR reports Ready=True."""
    trustyai_module.wait_for_condition(condition=CONDITION_READY, status="True", timeout=timeout)


def validate_trustyai_module_provisioning_succeeded(trustyai_module: TrustyAI) -> None:
    """Assert the module operator finished applying manifests."""
    status = get_condition_status(
        trustyai_module=trustyai_module,
        condition_type=CONDITION_PROVISIONING_SUCCEEDED,
    )
    assert status == "True", (
        f"Expected {CONDITION_PROVISIONING_SUCCEEDED}=True on TrustyAI/{trustyai_module.name}, got {status!r}"
    )


def validate_trustyai_module_observed_generation(trustyai_module: TrustyAI) -> None:
    """Assert status.observedGeneration tracks the current spec generation."""
    observed_generation = trustyai_module.instance.status.observedGeneration
    metadata_generation = trustyai_module.instance.metadata.generation
    assert observed_generation == metadata_generation, (
        f"Expected observedGeneration={metadata_generation} on TrustyAI/{trustyai_module.name}, "
        f"got {observed_generation}"
    )


def validate_deployment_available(deployment: Deployment, timeout: int = 300) -> None:
    """Wait until a Deployment reports Available=True."""
    deployment.wait_for_condition(condition="Available", status="True", timeout=timeout)


def validate_configmap_exists(configmap: ConfigMap) -> None:
    """Assert a ConfigMap exists in the cluster."""
    assert configmap.exists, f"ConfigMap {configmap.name} does not exist in namespace {configmap.namespace}"


# Probes whose target port the kubelet connects to, spelled as the API fields the resource
# instance carries: `Deployment.instance` is a dynamic object that keeps the API keys, so
# the model aliases (`liveness_probe`) read as None. An exec probe runs a command and has
# no port, so it is not checked here.
PORT_PROBES: tuple[str, ...] = ("livenessProbe", "readinessProbe", "startupProbe")


def validate_probes_target_declared_ports(deployment: Deployment) -> None:
    """Validate every probe on every container targets a port that container declares.

    Kubernetes accepts a probe aimed at a port the container does not declare, so the two
    are never cross-checked and the mistake only surfaces at runtime, as a probe that never
    succeeds. A probe may name a declared port by number or by port name.

    Args:
        deployment (Deployment): Deployment whose pod template is validated.

    Raises:
        AssertionError: If a probe targets a port its own container does not declare.
    """
    for container in deployment.instance.spec.template.spec.containers:
        declared_ports = [port.containerPort for port in container.ports or []]
        declared_names = [port.name for port in container.ports or [] if port.name]
        for probe_name in PORT_PROBES:
            probe = getattr(container, probe_name, None)
            if probe is None:
                continue
            handler = probe.httpGet or probe.tcpSocket or probe.grpc
            if handler is None:
                continue
            target = handler.port
            assert target in declared_ports or (isinstance(target, str) and target in declared_names), (
                f"Deployment {deployment.namespace}/{deployment.name}: container {container.name!r} probes "
                f"{probe_name} on port {target!r}, which the container does not declare; "
                f"declared ports are {declared_ports}"
            )
