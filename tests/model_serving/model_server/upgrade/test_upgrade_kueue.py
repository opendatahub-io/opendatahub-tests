import pytest
from kubernetes.dynamic import DynamicClient
from ocp_resources.data_science_cluster import DataScienceCluster

from tests.model_serving.model_server.upgrade.utils import get_kueue_upgrade_settings_problems
from tests.model_serving.model_server.utils import skip_test
from utilities.kueue_utils import is_kueue_operator_installed

pytestmark = [pytest.mark.kueue]


@pytest.mark.post_upgrade
class TestKueuePostUpgrade:
    """Post-upgrade: verify the upgrade kept the Kueue settings the Kueue upgrade tests rely on."""

    def test_kueue_settings_preserved_post_upgrade(
        self, admin_client: DynamicClient, dsc_resource: DataScienceCluster
    ) -> None:
        """Verify DSC Kueue is still Unmanaged and the required Kueue frameworks are still enabled."""
        if not is_kueue_operator_installed(admin_client):
            skip_test(reason="Kueue operator is not installed, skipping Kueue upgrade tests")

        problems = get_kueue_upgrade_settings_problems(admin_client=admin_client, dsc=dsc_resource)
        assert not problems, f"Kueue settings changed by the upgrade: {'; '.join(problems)}"
