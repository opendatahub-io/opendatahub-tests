import os

import structlog
from kubernetes.dynamic import DynamicClient
from kubernetes.dynamic.exceptions import ResourceNotFoundError, ResourceNotUniqueError
from ocp_resources.cluster_service_version import ClusterServiceVersion
from ocp_resources.namespace import Namespace
from ocp_resources.operator_group import OperatorGroup
from ocp_resources.resource import skip_existing_resource_creation_teardown
from ocp_resources.subscription import Subscription
from pytest_testconfig import config as py_config
from timeout_sampler import TimeoutExpiredError

from utilities.constants import Timeout
from utilities.infra import get_product_version

LOGGER = structlog.get_logger(name=__name__)


def get_cluster_service_version(client: DynamicClient, prefix: str, namespace: str) -> ClusterServiceVersion:
    csvs = ClusterServiceVersion.get(client=client, namespace=namespace)
    LOGGER.info(f"Looking for {prefix} CSV in namespace {namespace}")
    matching_csvs = [csv for csv in csvs if csv.name.startswith(prefix)]

    if not matching_csvs:
        raise ResourceNotFoundError(f"No ClusterServiceVersion found starting with prefix '{prefix}'")

    if len(matching_csvs) > 1:
        raise ResourceNotUniqueError(
            f"Multiple ClusterServiceVersions found"
            f" starting with prefix '{prefix}':"
            f" {[csv.name for csv in matching_csvs]}"
        )
    LOGGER.info(f"Found cluster service version: {matching_csvs[0].name}")
    return matching_csvs[0]


def get_csv_related_images(admin_client: DynamicClient, csv_name: str | None = None) -> list[dict[str, str]]:
    """Get relatedImages from the CSV.

    Args:
        admin_client: The kubernetes client
        csv_name: Optional CSV name. If not provided, will use {operator_name}.{version}
                 where operator_name is determined by the distribution (rhods-operator for OpenShift AI,
                 opendatahub-operator for Open Data Hub)

    Returns:
        List of related images from the CSV
    """

    if csv_name is None:
        distribution = py_config["distribution"]
        operator_name = "opendatahub-operator" if distribution == "upstream" else "rhods-operator"
        csv_name = f"{operator_name}.{get_product_version(admin_client=admin_client)}"

    return get_cluster_service_version(
        client=admin_client,
        prefix=csv_name,
        namespace=py_config["applications_namespace"],
    ).instance.spec.relatedImages


def uninstall_operator(
    admin_client: DynamicClient,
    name: str,
    timeout: int = Timeout.TIMEOUT_5MIN,
    operator_namespace: str | None = None,
    clean_up_namespace: bool = True,
) -> None:
    """Uninstall an operator installed by OLM.

    Mirrors ``ocp_utilities.operators.uninstall_operator`` but calls
    ``Operator.get(client=...)``, which openshift-python-wrapper >= 11.0.155 requires.
    The helper in openshift-python-utilities 6.0.16 still passes ``dyn_client=`` and
    therefore raises ``TypeError: Resource.get() missing 1 required positional
    argument: 'client'``, leaving the operator, its CSV and its namespace behind.

    Args:
        admin_client: Cluster client with admin privileges.
        name: Name of the operator (its Subscription name) to uninstall.
        timeout: Budget in seconds for each teardown step: the Subscription, then the
            namespace or the operator's CSVs, depending on ``clean_up_namespace``.
        operator_namespace: Namespace holding the Subscription and OperatorGroup.
            Defaults to the operator name.
        clean_up_namespace: Delete the operator namespace after the Subscription is gone.
            If False, keep the namespace and delete the operator's CSVs instead.

    Raises:
        TimeoutExpiredError: If the Subscription is not deleted, or the namespace (or,
            with ``clean_up_namespace=False``, the CSV) survives ``timeout``.
    """
    operator_namespace = operator_namespace or name
    subscription = Subscription(client=admin_client, name=name, namespace=operator_namespace)
    if subscription.exists and not subscription.clean_up(wait=True, timeout=timeout):
        raise TimeoutExpiredError(f"Subscription {name} in {operator_namespace} was not deleted within {timeout}s")

    OperatorGroup(client=admin_client, name=name, namespace=operator_namespace).clean_up()

    if clean_up_namespace:
        # Deleting the namespace removes the CSV, Subscription and OperatorGroup with it, so the
        # namespace disappearing is the postcondition; waiting for the CSV separately races with
        # OLM and can fail spuriously while the namespace teardown is in flight.
        # ``operator_namespace`` is used directly: an earlier OLM-driven teardown can leave no
        # ``Operator`` resource to iterate over, and the namespace must not survive the uninstall
        # just because nothing matched ``name``.
        namespace = Namespace(client=admin_client, name=operator_namespace)
        if namespace.exists and not namespace.clean_up(timeout=timeout):
            raise TimeoutExpiredError(f"Namespace {operator_namespace} was not deleted within {timeout}s")
    else:
        # The namespace is kept, so remove this operator's CSVs explicitly: OLM does not always
        # record ``status.installedCSV`` on the Subscription, and a CSV left behind blocks a later
        # reinstall of the same operator.
        for csv in ClusterServiceVersion.get(client=admin_client, namespace=operator_namespace):
            if not csv.name.startswith(name):
                continue
            # ``clean_up`` honours SKIP_RESOURCE_TEARDOWN for debug runs, ``delete`` does not; keep the
            # exclusion and only poll when the CSV is actually expected to go. Firing the delete without
            # waiting keeps a single ``timeout`` budget per CSV instead of stacking a blocking call on top.
            skip_teardown = os.environ.get("SKIP_RESOURCE_TEARDOWN")
            retained_for_debug = bool(skip_teardown) and bool(
                skip_existing_resource_creation_teardown(
                    resource=csv,
                    export_str="SKIP_RESOURCE_TEARDOWN",
                    user_exported_args=skip_teardown,
                    check_exists=False,
                )
            )
            csv.clean_up(wait=False, timeout=timeout)
            if not retained_for_debug and not csv.wait_deleted(timeout=timeout):
                raise TimeoutExpiredError(f"CSV {csv.name} in {operator_namespace} was not deleted within {timeout}s")
