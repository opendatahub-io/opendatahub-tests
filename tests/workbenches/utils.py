"""Shared helpers for workbenches tests."""

from typing import Any

import pytest
from kubernetes.dynamic import DynamicClient
from ocp_resources.deployment import Deployment

from utilities.constants import DscComponents

# TestOps skip-allowlist prefixes. Must be the first token of pytest.skip() reasons
# so JUnit ``<skipped message>`` can be classified. See rhods-qe-tools
# jira/skip_allowlist.yaml (prefix has no trailing colon; a colon may follow).
SKIP_EXPECTED_CONNECTED_ONLY = "SKIP_EXPECTED_CONNECTED_ONLY"
SKIP_EXPECTED_DOWNSTREAM_ONLY = "SKIP_EXPECTED_DOWNSTREAM_ONLY"
SKIP_EXPECTED_EUS_ONLY = "SKIP_EXPECTED_EUS_ONLY"
SKIP_EXPECTED_IMAGE_BUMP_ONLY = "SKIP_EXPECTED_IMAGE_BUMP_ONLY"
SKIP_EXPECTED_LEGACY_WORKBENCHES = "SKIP_EXPECTED_LEGACY_WORKBENCHES"
SKIP_EXPECTED_TEST_DEPENDENCY_FAILURE = "SKIP_EXPECTED_TEST_DEPENDENCY_FAILURE"
SKIP_EXPECTED_WORKBENCHES_NOT_MANAGED = "SKIP_EXPECTED_WORKBENCHES_NOT_MANAGED"


def expected_skip(prefix: str, detail: str) -> str:
    """Build a skip reason that starts with a TestOps allow-list prefix.

    Args:
        prefix: Allow-list token such as ``SKIP_EXPECTED_DOWNSTREAM_ONLY``.
        detail: Human-readable explanation that follows the prefix.

    Returns:
        A skip message of the form ``{prefix}: {detail}``.
    """
    return f"{prefix}: {detail}"


def skip_if_workbenches_not_managed(dsc: dict[str, Any]) -> None:
    """Skip a test that needs the DSC to manage Workbenches.

    Args:
        dsc: DataScienceCluster API snapshot.
    """
    management_state = dsc.get("spec", {}).get("components", {}).get("workbenches", {}).get("managementState")
    if management_state != DscComponents.ManagementState.MANAGED:
        pytest.skip(
            expected_skip(
                prefix=SKIP_EXPECTED_WORKBENCHES_NOT_MANAGED,
                detail=f"Workbenches is not managed in {dsc['metadata']['name']}: managementState={management_state!r}",
            )
        )


def workbenches_operator_is_deployed(client: DynamicClient, applications_namespace: str) -> bool:
    """Check for the standalone operator; legacy releases also have a Workbenches CR.

    Args:
        client: Cluster client used to list Deployments.
        applications_namespace: Resolved applications namespace where the module is deployed.

    Returns:
        Whether the standalone Workbenches Operator Deployment exists.
    """
    deployments = Deployment.get(
        client=client,
        namespace=applications_namespace,
        label_selector="app.kubernetes.io/name=workbenches-operator",
    )
    return next(deployments, None) is not None
