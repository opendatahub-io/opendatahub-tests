"""Validate the image of the auth proxy injected into a RHOAI notebook pod."""

import pytest
from kubernetes.dynamic import DynamicClient
from ocp_resources.notebook import Notebook
from ocp_resources.pod import Pod

from utilities.constants import Timeout
from utilities.general import validate_image_format

pytestmark = [pytest.mark.downstream_only, pytest.mark.smoke, pytest.mark.no_image_registry_mirroring]


@pytest.mark.parametrize(
    "unprivileged_model_namespace, users_persistent_volume_claim, default_notebook",
    [
        pytest.param(
            {"name": "test-auth-proxy-image"},
            {"name": "test-auth-proxy-image"},
            {"namespace": "test-auth-proxy-image", "name": "test-auth-proxy-image"},
            id="test_notebook_with_auth_proxy",
        )
    ],
    indirect=True,
)
def test_notebook_auth_proxy_image(
    unprivileged_client: DynamicClient,
    default_notebook: Notebook,
    csv_images_by_name: dict[str, str],
) -> None:
    """Given a newly created RHOAI Notebook,
    When its pod is created,
    Then the injected auth proxy image is digest-pinned, from the Red Hat registry, and matches its CSV entry.
    """
    pod = Pod(client=unprivileged_client, name=f"{default_notebook.name}-0", namespace=default_notebook.namespace)
    pod.wait(timeout=Timeout.TIMEOUT_2MIN)

    proxy = next((container for container in pod.instance.spec.containers if container.name == "kube-rbac-proxy"), None)
    assert proxy is not None, f"Pod {pod.namespace}/{pod.name} has no kube-rbac-proxy container"

    csv_image_name = "odh_kube_rbac_proxy_image"
    assert csv_image_name in csv_images_by_name, f"The installed CSV's spec.relatedImages is missing {csv_image_name}"
    expected_image = csv_images_by_name[csv_image_name]
    assert proxy.image == expected_image, (
        f"Pod {pod.namespace}/{pod.name}: auth proxy image {proxy.image} does not match "
        f"CSV entry {csv_image_name}: {expected_image}"
    )
    is_valid, error = validate_image_format(image=proxy.image)
    assert is_valid, f"Pod {pod.namespace}/{pod.name}: {error}"
