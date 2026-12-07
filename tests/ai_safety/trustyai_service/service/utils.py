import re
from typing import Any

from kubernetes.dynamic import DynamicClient
from kubernetes.dynamic.exceptions import ApiException
from ocp_resources.pod import Pod
from ocp_resources.resource import ResourceEditor
from ocp_resources.trustyai_service import TrustyAIService
from simple_logger.logger import get_logger
from timeout_sampler import TimeoutExpiredError, TimeoutSampler

from utilities.constants import TRUSTYAI_SERVICE_NAME, Timeout

LOGGER = get_logger(name=__name__)

TRUSTYAI_DB_MIGRATION_COMPLETE_LOG: str = r".+INFO.+Migration complete, the PVC is now safe to remove\."


def _trustyai_pod_state_summary(client: DynamicClient, trustyai_service: TrustyAIService) -> str:
    """Describe the TrustyAI service pods for a failure message.

    Args:
        client: The Kubernetes dynamic client.
        trustyai_service: The TrustyAI service whose pods should be described.

    Returns:
        One entry per pod with its phase and the state of each container, so a pod
        that is still starting can be told apart from one that keeps crashing.
    """
    pods = list(
        Pod.get(
            dyn_client=client,
            namespace=trustyai_service.namespace,
            label_selector=f"app.kubernetes.io/instance={trustyai_service.name}",
        )
    )
    if not pods:
        return "no TrustyAI service pods found"

    summary = []
    for pod in pods:
        pod_status = _pod_status(pod=pod)
        if pod_status is None:
            continue
        containers = []
        for container_status in pod_status.get("containerStatuses") or []:
            state = container_status.get("state") or {}
            state_name = next(iter(state), "unknown")
            state_detail = state.get(state_name) or {}
            reason = state_detail.get("reason") or state_detail.get("message") or ""
            containers.append(
                f"{container_status.get('name')}={state_name}"
                f"{f'/{reason}' if reason else ''}"
                f"(ready={container_status.get('ready')}, restarts={container_status.get('restartCount')})"
            )
        summary.append(f"{pod.name} phase={pod_status.get('phase')} [{' '.join(containers) or 'no containers'}]")
    return "; ".join(summary) or "all TrustyAI service pods disappeared"


def _pod_status(pod: Pod) -> dict[str, Any] | None:
    """Return a pod's status, or None when the pod disappeared during a rollout.

    Args:
        pod: The pod to read.

    Returns:
        The status dict, or None if the pod no longer exists.
    """
    try:
        return pod.instance.to_dict().get("status") or {}
    except ApiException:
        return None


def _running_trustyai_pods(client: DynamicClient, trustyai_service: TrustyAIService) -> list[Pod]:
    """Return the TrustyAI service pods whose service container is running.

    PVC-to-DB migration replaces the pod: the previous pod is terminating and its
    replacement can still be scheduling or pulling the image. Reading logs from
    such a pod raises a 400 "is waiting to start" error, so only pods with a
    running service container are inspected.

    Args:
        client: The Kubernetes dynamic client.
        trustyai_service: The TrustyAI service whose pods should be filtered.

    Returns:
        The pods that currently have a running TrustyAI service container.
    """
    running_pods = []
    for pod in Pod.get(
        dyn_client=client,
        namespace=trustyai_service.namespace,
        label_selector=f"app.kubernetes.io/instance={trustyai_service.name}",
    ):
        container_statuses = (_pod_status(pod=pod) or {}).get("containerStatuses") or []
        service_container = next(
            (status for status in container_statuses if status.get("name") == TRUSTYAI_SERVICE_NAME), None
        )
        if service_container and "running" in (service_container.get("state") or {}):
            running_pods.append(pod)
    return running_pods


def _migration_complete_in_pod_logs(pod: Pod) -> bool:
    """Check whether a pod logged the migration completion line.

    Args:
        pod: A pod whose TrustyAI service container is running.

    Returns:
        True if the migration completion line is present in the container logs.
    """
    try:
        return bool(re.search(TRUSTYAI_DB_MIGRATION_COMPLETE_LOG, pod.log(container=TRUSTYAI_SERVICE_NAME)))
    except ApiException:
        # The container can restart between the state check and the log read.
        return False


def wait_for_trustyai_db_migration_complete_log(
    client: DynamicClient,
    trustyai_service: TrustyAIService,
    timeout: int = Timeout.TIMEOUT_10MIN,
) -> None:
    """Wait until the TrustyAI service logs the PVC-to-DB migration completion line.

    Pods are re-selected on every attempt, so a pod replaced by the migration
    rollout is picked up instead of the terminating one.

    Args:
        client: The Kubernetes dynamic client.
        trustyai_service: The TrustyAI service whose migration is in progress.
        timeout: Seconds to wait for the completion line.

    Raises:
        RuntimeError: if the completion line is not logged within `timeout`. The
            message lists the pods' container states so the failure can be
            attributed without cluster access.
    """
    last_state_summary = "no TrustyAI service pod had a running service container"

    def _migration_complete() -> bool:
        nonlocal last_state_summary
        last_state_summary = _trustyai_pod_state_summary(client=client, trustyai_service=trustyai_service)
        return any(
            _migration_complete_in_pod_logs(pod=pod)
            for pod in _running_trustyai_pods(client=client, trustyai_service=trustyai_service)
        )

    try:
        for is_complete in TimeoutSampler(
            wait_timeout=timeout,
            sleep=5,
            func=_migration_complete,
            exceptions_dict={ApiException: []},
        ):
            if is_complete:
                LOGGER.info(f"TrustyAI service {trustyai_service.name} reported PVC to DB migration completion")
                return
    except TimeoutExpiredError as exc:
        raise RuntimeError(
            f"TrustyAI service {trustyai_service.namespace}/{trustyai_service.name} did not log the PVC to DB "
            f"migration completion within {timeout}s: {last_state_summary}"
        ) from exc


def patch_trustyai_service_cr(trustyai_service: TrustyAIService, patches: dict[str, Any]) -> TrustyAIService:
    ResourceEditor(patches={trustyai_service: patches}).update()
    return trustyai_service
