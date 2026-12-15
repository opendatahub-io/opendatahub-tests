"""Validate images deployed for the RHOAI Workbenches control plane."""

import pytest
from kubernetes.dynamic import DynamicClient
from ocp_resources.data_science_cluster import DataScienceCluster
from ocp_resources.deployment import Deployment
from pytest_testconfig import config as py_config

from utilities.constants import DscComponents
from utilities.general import validate_image_format

pytestmark = [pytest.mark.downstream_only, pytest.mark.smoke]


@pytest.mark.parametrize(
    "deployment_name, csv_image_name",
    [
        pytest.param(
            "odh-notebook-controller-manager", "odh_notebook_controller_image", id="test_odh_notebook_controller"
        ),
        pytest.param(
            "notebook-controller-deployment", "odh_kf_notebook_controller_image", id="test_notebook_controller"
        ),
        pytest.param("workspaces-controller", "odh_workbenches_controller_image", id="test_workbenches_controller"),
        pytest.param("workbenches-operator", "odh_workbenches_operator_image", id="test_workbenches_operator"),
    ],
)
def test_workbenches_control_plane_images(
    admin_client: DynamicClient,
    dsc_resource: DataScienceCluster,
    csv_images_by_name: dict[str, str],
    related_images_refs: set[str],
    deployment_name: str,
    csv_image_name: str,
) -> None:
    """Given RHOAI with Workbenches and Workbenches V2 enabled,
    When inspecting the controller and operator Deployment pod templates,
    Then all images are digest-pinned Red Hat registry images listed in the installed CSV,
    and the manager image matches its designated CSV entry.
    """
    if deployment_name == "workspaces-controller":
        components = dsc_resource.instance.spec.components or {}
        workbenches = components.get("workbenches") or {}
        workbenches_v2 = workbenches.get("workbenchesV2") or {}
        state = workbenches_v2.get("managementState")
        assert state == DscComponents.ManagementState.MANAGED, (
            f"DataScienceCluster {dsc_resource.name}: spec.components.workbenches.workbenchesV2.managementState "
            f"is {state or 'unset'}; expected Managed to validate the workspaces-controller Deployment image"
        )

    namespace = py_config["applications_namespace"]
    deployment = Deployment(client=admin_client, name=deployment_name, namespace=namespace)
    assert deployment.exists, f"Deployment {namespace}/{deployment_name} was not found"

    pod_spec = deployment.instance.spec.template.spec
    manager = next((container for container in pod_spec.containers if container.name == "manager"), None)
    assert manager is not None, f"Deployment {namespace}/{deployment_name} has no manager container"
    assert csv_image_name in csv_images_by_name, f"The installed CSV's spec.relatedImages is missing {csv_image_name}"

    expected_manager_image = csv_images_by_name[csv_image_name]
    assert manager.image == expected_manager_image, (
        f"Deployment {namespace}/{deployment_name}: manager image {manager.image} does not match "
        f"CSV entry {csv_image_name}: {expected_manager_image}"
    )

    validation_errors = []
    for container in [*pod_spec.containers, *(pod_spec.initContainers or [])]:
        image = container.image
        is_valid, error = validate_image_format(image=image)
        if not is_valid:
            validation_errors.append(f"{container.name}: {error}")
        if image not in related_images_refs:
            validation_errors.append(
                f"{container.name}: image {image} is not in the installed CSV's spec.relatedImages"
            )

    assert not validation_errors, f"Deployment {namespace}/{deployment_name}:\n" + "\n".join(validation_errors)
