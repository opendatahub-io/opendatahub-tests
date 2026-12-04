"""Migration guards for operator-maintained legacy IPP configuration."""

from typing import Any

import pytest
from kubernetes.dynamic import DynamicClient
from ocp_resources.config_map import ConfigMap
from ocp_resources.deployment import Deployment
from ocp_resources.resource import ResourceEditor
from ocp_resources.service import Service
from timeout_sampler import TimeoutSampler

from tests.ai_gateway.models_as_a_service.praxis.constants import (
    DEFAULT_LEGACY_IPP_WAIT_TIMEOUT_SECONDS,
    LEGACY_IPP_CUSTOM_CONFIG_DATA_KEY,
    LEGACY_IPP_CUSTOM_PRE_CONFIG_DATA_KEY,
    LEGACY_IPP_POLL_INTERVAL_SECONDS,
    PRAXIS_PAYLOAD_PROCESSING_TYPE_VALUE,
)
from tests.ai_gateway.models_as_a_service.praxis.utils import (
    gateway_namespace_and_name_for_aitenant,
    legacy_ipp_plugins_configmap_name,
    legacy_ipp_post_processing_deployment_name,
    legacy_ipp_pre_processing_deployment_name,
    maas_tenant_config_for_aitenant,
    set_maastenantconfig_payload_processing_type_annotation,
    verify_praxis_payload_processing_active_for_aitenant,
)
from utilities.resources.aitenant import AITenant
from utilities.resources.envoy_filter import EnvoyFilter
from utilities.resources.maastenantconfig import MaasTenantConfig

MANAGED_ANNOTATION = "opendatahub.io/managed"
MIGRATION_ANNOTATION = "maas.opendatahub.io/payload-processing-migration"
FORCE_MIGRATION_ANNOTATION = "maas.opendatahub.io/force-payload-processing-migration"
CUSTOM_CONFIG_KEY = "operator-extra.yaml"
CUSTOM_CONFIG_VALUE = "owner: migration-safety-test\n"


def _wait_for_reconciliation(
    tenant_config: MaasTenantConfig,
    ready_status: str,
    migration_status: str | None = None,
) -> dict[str, Any]:
    """Wait for a Ready condition acknowledging the current tenant generation.

    Args:
        tenant_config: Authoritative tenant configuration.
        ready_status: Expected Ready condition status.
        migration_status: Expected migration marker, or None when no marker is expected.

    Returns:
        The reconciled resource, including its current conditions.
    """

    def current_config() -> dict[str, Any]:
        """Fetch fresh status for each poll."""
        return tenant_config.instance.to_dict()

    for current in TimeoutSampler(
        wait_timeout=DEFAULT_LEGACY_IPP_WAIT_TIMEOUT_SECONDS,
        sleep=LEGACY_IPP_POLL_INTERVAL_SECONDS,
        func=current_config,
    ):
        annotations = current["metadata"].get("annotations") or {}
        marker = annotations.get(MIGRATION_ANNOTATION)
        if marker != migration_status:
            continue
        for condition in (current.get("status") or {}).get("conditions") or []:
            if (
                condition["type"] == "Ready"
                and condition["status"] == ready_status
                and condition.get("observedGeneration") == current["metadata"]["generation"]
            ):
                return current
    raise AssertionError("Tenant reconciliation did not acknowledge the current generation")


@pytest.mark.usefixtures("maas_subscription_controller_enabled_latest", "aitenant_infra_namespace")
class TestPraxisMigrationSafety:
    """Preserve operator edits until an explicit, successful migration decision."""

    @pytest.mark.tier1
    def test_unmanaged_legacy_plugins_survive_reconciliation(
        self,
        admin_client: DynamicClient,
        ready_aitenant_legacy_ipp: AITenant,
    ) -> None:
        """Given unmanaged IPP configuration, when the tenant reconciles, then operator edits survive."""
        aitenant = ready_aitenant_legacy_ipp
        namespace, _ = gateway_namespace_and_name_for_aitenant(aitenant=aitenant)
        config_map = ConfigMap(
            client=admin_client,
            namespace=namespace,
            name=legacy_ipp_plugins_configmap_name(aitenant_name=aitenant.name),
            ensure_exists=True,
        )
        original_uid = str(config_map.instance.metadata.uid)
        data = dict(config_map.instance.data)
        data[CUSTOM_CONFIG_KEY] = CUSTOM_CONFIG_VALUE
        ResourceEditor(
            patches={config_map: {"metadata": {"annotations": {MANAGED_ANNOTATION: "false"}}, "data": data}}
        ).update()
        tenant_config = maas_tenant_config_for_aitenant(admin_client=admin_client, aitenant=aitenant)
        enabled = bool(
            ((tenant_config.instance.to_dict().get("spec") or {}).get("apiTranslation") or {}).get("enabled")
        )
        ResourceEditor(patches={tenant_config: {"spec": {"apiTranslation": {"enabled": not enabled}}}}).update()
        _wait_for_reconciliation(tenant_config=tenant_config, ready_status="True")
        current = config_map.instance
        assert str(current.metadata.uid) == original_uid, "Unmanaged plugins ConfigMap was replaced"
        assert dict(current.data) == data, "Tenant reconciliation overwrote operator-maintained configuration"
        assert current.metadata.annotations[MANAGED_ANNOTATION] == "false"

    @pytest.mark.tier1
    @pytest.mark.parametrize(
        "resolution",
        [
            pytest.param("restore", id="test_restore_product_defaults"),
            pytest.param("force", id="test_force_custom_configuration_migration"),
        ],
    )
    def test_custom_configuration_blocks_until_resolved(
        self,
        admin_client: DynamicClient,
        ready_aitenant_legacy_ipp: AITenant,
        resolution: str,
    ) -> None:
        """Given custom IPP configuration, when migration is blocked, then legacy resources remain until resolved."""
        aitenant = ready_aitenant_legacy_ipp
        namespace, _ = gateway_namespace_and_name_for_aitenant(aitenant=aitenant)
        config_map = ConfigMap(
            client=admin_client,
            namespace=namespace,
            name=legacy_ipp_plugins_configmap_name(aitenant_name=aitenant.name),
            ensure_exists=True,
        )
        original_data = dict(config_map.instance.data)
        custom_data = {**original_data, CUSTOM_CONFIG_KEY: CUSTOM_CONFIG_VALUE}
        ResourceEditor(
            patches={config_map: {"metadata": {"annotations": {MANAGED_ANNOTATION: "false"}}, "data": custom_data}}
        ).update()
        processing = legacy_ipp_post_processing_deployment_name(aitenant_name=aitenant.name)
        preprocessing = legacy_ipp_pre_processing_deployment_name(aitenant_name=aitenant.name)
        resources = [
            config_map,
            Deployment(client=admin_client, namespace=namespace, name=processing, ensure_exists=True),
            Deployment(client=admin_client, namespace=namespace, name=preprocessing, ensure_exists=True),
            Service(client=admin_client, namespace=namespace, name=processing, ensure_exists=True),
            Service(client=admin_client, namespace=namespace, name=preprocessing, ensure_exists=True),
            EnvoyFilter(client=admin_client, namespace=namespace, name=processing, ensure_exists=True),
        ]
        snapshots = [(resource, resource.instance.to_dict()) for resource in resources]

        def assert_legacy_resources_preserved() -> None:
            """Check legacy identities, deployment templates, and operator-maintained data."""
            for resource, before in snapshots:
                assert resource.exists, f"Blocked migration deleted {resource.kind}/{resource.name}"
                current = resource.instance.to_dict()
                assert current["metadata"]["uid"] == before["metadata"]["uid"], (
                    f"Blocked migration replaced {resource.kind}/{resource.name}"
                )
                if resource.kind == "Deployment":
                    assert current["spec"]["template"] == before["spec"]["template"], (
                        f"Blocked migration changed deployment/{resource.name}"
                    )
            assert dict(config_map.instance.data) == custom_data, "Blocked migration changed the custom configuration"

        tenant_config = maas_tenant_config_for_aitenant(admin_client=admin_client, aitenant=aitenant)
        set_maastenantconfig_payload_processing_type_annotation(
            admin_client=admin_client,
            aitenant=aitenant,
            annotation_value=PRAXIS_PAYLOAD_PROCESSING_TYPE_VALUE,
        )
        blocked = _wait_for_reconciliation(
            tenant_config=tenant_config, ready_status="False", migration_status="blocked"
        )
        ready = next(condition for condition in blocked["status"]["conditions"] if condition["type"] == "Ready")
        assert FORCE_MIGRATION_ANNOTATION in ready.get("message", ""), "Blocked migration omitted the recovery hint"
        assert_legacy_resources_preserved()

        ResourceEditor(
            patches={
                tenant_config: {
                    "metadata": {"annotations": {FORCE_MIGRATION_ANNOTATION: "false"}},
                    "spec": {"apiTranslation": {"enabled": False}},
                }
            }
        ).update()
        _wait_for_reconciliation(tenant_config=tenant_config, ready_status="False", migration_status="blocked")
        assert_legacy_resources_preserved()

        if resolution == "restore":
            ResourceEditor(patches={config_map: {"data": {CUSTOM_CONFIG_KEY: None}}}).update()
        ResourceEditor(
            patches={
                tenant_config: {
                    "metadata": {
                        "annotations": {FORCE_MIGRATION_ANNOTATION: "true" if resolution == "force" else None}
                    },
                    "spec": {"apiTranslation": {"enabled": True}},
                }
            }
        ).update()
        verify_praxis_payload_processing_active_for_aitenant(admin_client=admin_client, aitenant=aitenant)
        migrated = _wait_for_reconciliation(tenant_config=tenant_config, ready_status="True")
        if resolution == "force":
            warnings = [
                condition.get("message", "")
                for condition in migrated["status"]["conditions"]
                if condition["type"] == "Degraded" and condition["status"] == "True"
            ]
            assert any("forced migration" in warning and "compatibility loss" in warning for warning in warnings), (
                "Forced migration must retain its compatibility warning"
            )
        migrated_data = dict(config_map.instance.data)
        assert CUSTOM_CONFIG_KEY not in migrated_data
        assert LEGACY_IPP_CUSTOM_CONFIG_DATA_KEY not in migrated_data
        assert LEGACY_IPP_CUSTOM_PRE_CONFIG_DATA_KEY not in migrated_data
