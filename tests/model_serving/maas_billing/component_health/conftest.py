import pytest
from kubernetes.dynamic import DynamicClient
from ocp_resources.namespace import Namespace

from tests.model_serving.maas_billing.utils import _wait_for_maas_tenant_config_exists
from utilities.resources.maastenantconfig import MaasTenantConfig

MAAS_TENANT_CONFIG_NAME = "default-tenant"
MAAS_TENANT_CONFIG_WAIT_TIMEOUT = 300


@pytest.fixture(scope="class")
def default_maas_tenant_config(
    admin_client: DynamicClient,
    maas_subscription_namespace: Namespace,
) -> MaasTenantConfig:
    """Return the default MaasTenantConfig CR, waiting for it to exist."""
    return _wait_for_maas_tenant_config_exists(
        admin_client=admin_client,
        namespace=maas_subscription_namespace.name,
        timeout=MAAS_TENANT_CONFIG_WAIT_TIMEOUT,
    )
