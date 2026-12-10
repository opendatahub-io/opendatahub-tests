from kubernetes.dynamic import DynamicClient
from ocp_resources.cluster_role import ClusterRole
from ocp_resources.cluster_role_binding import ClusterRoleBinding
from ocp_resources.deployment import Deployment
from ocp_resources.service_account import ServiceAccount
from timeout_sampler import TimeoutExpiredError, TimeoutSampler

MAAS_CONTROLLER_RESOURCE_NAME = "maas-controller"
MAAS_CONTROLLER_TEARDOWN_COMPLETED_ANNOTATION = "maas.opendatahub.io/teardown-completed"


def get_surviving_maas_controller_resources(
    admin_client: DynamicClient,
    applications_namespace: str,
) -> list[str]:
    """Return 'Kind/name' strings for any maas-controller bundle resources still present on the cluster.

    MaaS CRDs are intentionally retained after disable and are not checked here.
    """
    surviving: list[str] = []

    resource_checks: list[tuple[str, bool]] = [
        (
            f"Deployment/{MAAS_CONTROLLER_RESOURCE_NAME}",
            Deployment(
                client=admin_client,
                name=MAAS_CONTROLLER_RESOURCE_NAME,
                namespace=applications_namespace,
            ).exists,
        ),
        (
            f"ServiceAccount/{MAAS_CONTROLLER_RESOURCE_NAME}",
            ServiceAccount(
                client=admin_client,
                name=MAAS_CONTROLLER_RESOURCE_NAME,
                namespace=applications_namespace,
            ).exists,
        ),
        (
            f"ClusterRole/{MAAS_CONTROLLER_RESOURCE_NAME}",
            ClusterRole(
                client=admin_client,
                name=MAAS_CONTROLLER_RESOURCE_NAME,
            ).exists,
        ),
        (
            f"ClusterRoleBinding/{MAAS_CONTROLLER_RESOURCE_NAME}",
            ClusterRoleBinding(
                client=admin_client,
                name=MAAS_CONTROLLER_RESOURCE_NAME,
            ).exists,
        ),
    ]

    for resource_label, exists in resource_checks:
        if exists:
            surviving.append(resource_label)

    return surviving


def get_maas_controller_teardown_completed(
    admin_client: DynamicClient,
    applications_namespace: str,
) -> bool | None:
    """Return the maas-controller self-teardown state from its Deployment annotation.

    Args:
        admin_client: Cluster-admin client.
        applications_namespace: Namespace where maas-controller runs.

    Returns:
        True if maas-controller reported teardown completion, False if teardown is still
        pending, or None if the Deployment is already gone (nothing left to wait on).
    """
    controller_deployment = Deployment(
        client=admin_client,
        name=MAAS_CONTROLLER_RESOURCE_NAME,
        namespace=applications_namespace,
    )
    if not controller_deployment.exists:
        return None
    annotations = controller_deployment.instance.metadata.annotations or {}
    return annotations.get(MAAS_CONTROLLER_TEARDOWN_COMPLETED_ANNOTATION) == "true"


def wait_for_maas_controller_bundle_removed(
    admin_client: DynamicClient,
    applications_namespace: str,
    timeout: int = 600,
    sleep: int = 10,
) -> None:
    """Wait for maas-controller self-teardown and AI Gateway GC to remove the bundle.

    Disabling MaaS is asynchronous: AI Gateway keeps the maas-controller bundle until the
    controller reports ``maas.opendatahub.io/teardown-completed`` on its own Deployment, then
    garbage-collects the bundle resources. DSC reports Ready=True throughout, so callers must
    wait for the actual resources instead of relying on DSC readiness alone.

    Args:
        admin_client: Cluster-admin client.
        applications_namespace: Namespace where maas-controller runs.
        timeout: Maximum seconds to wait for all bundle resources to be removed.
        sleep: Seconds between checks.

    Raises:
        AssertionError: If bundle resources survive the timeout. The message includes the
            teardown-completed annotation state to distinguish an in-flight teardown from a
            product GC defect.
    """
    surviving_resources: list[str] = []
    try:
        for surviving in TimeoutSampler(
            wait_timeout=timeout,
            sleep=sleep,
            func=lambda: get_surviving_maas_controller_resources(
                admin_client=admin_client,
                applications_namespace=applications_namespace,
            ),
        ):
            surviving_resources = surviving
            if not surviving:
                return
    except TimeoutExpiredError as error:
        teardown_completed = get_maas_controller_teardown_completed(
            admin_client=admin_client,
            applications_namespace=applications_namespace,
        )
        raise AssertionError(
            f"maas-controller bundle resources still present {timeout}s after "
            f"modelsAsAService was set to Removed: {', '.join(surviving_resources)}. "
            f"teardown-completed annotation: {teardown_completed!r}"
        ) from error
