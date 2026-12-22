"""Live regression coverage for the dashboard's built-in image visibility toggle."""

import pytest
from kubernetes.dynamic import DynamicClient
from ocp_resources.data_science_cluster import DataScienceCluster
from ocp_resources.image_stream import ImageStream
from pytest_testconfig import config as py_config
from timeout_sampler import TimeoutExpiredError, TimeoutSampler

from tests.workbenches.utils import skip_if_workbenches_not_managed, workbenches_operator_is_deployed

HIDDEN_ANNOTATION = "opendatahub.io/notebook-image-hidden"
DESCRIPTION_ANNOTATION = "opendatahub.io/notebook-image-desc"


@pytest.mark.tier3
def test_workbench_imagestream_visibility_survives_reconcile(
    admin_client: DynamicClient, dsc_resource: DataScienceCluster
) -> None:
    """Given a built-in TrustyAI image shipped hidden by default.

    When the dashboard's JSON patch shows the image and the operator repairs
    drift in its description.
    Then the image remains visible.

    RHAI-136831: run serially because this temporarily changes shared image metadata.
    """
    skip_if_workbenches_not_managed(dsc=dsc_resource.instance.to_dict())
    namespace = py_config["applications_namespace"]
    if not workbenches_operator_is_deployed(client=admin_client, applications_namespace=namespace):
        pytest.skip(f"Modular Workbenches Operator Deployment is not present in {namespace}")

    # These are the names used in the shipped ODH and RHOAI manifests. The default
    # is known from the manifests, not inferred from the current visibility.
    for name in ("jupyter-trustyai-notebook", "odh-trustyai-notebook"):
        imagestream = ImageStream(client=admin_client, namespace=namespace, name=name)
        original = imagestream.exists
        if original is not None:
            break
    else:
        pytest.skip(f"Built-in TrustyAI ImageStream is not present in {namespace}")

    metadata = original.to_dict()["metadata"]
    target = f"ImageStream {namespace}/{imagestream.name}"
    assert metadata.get("labels", {}).get("app.kubernetes.io/part-of") == "workbenches", (
        f"{target} does not match the Workbenches Operator's watch selector"
    )
    assert any(
        entry.get("manager") == "workbenches-operator"
        and entry.get("operation") == "Apply"
        and f"f:{DESCRIPTION_ANNOTATION}" in entry.get("fieldsV1", {}).get("f:metadata", {}).get("f:annotations", {})
        for entry in metadata.get("managedFields", [])
    ), f"{target} description is not owned by the Workbenches Operator"

    annotations = metadata["annotations"]
    description = annotations[DESCRIPTION_ANNOTATION]
    drifted_description = f"{description} (temporary RHAI-136831 reconcile probe)"
    uid = metadata["uid"]
    try:
        patched = imagestream.api.patch(
            name=imagestream.name,
            namespace=namespace,
            content_type="application/json-patch+json",
            body=[
                {"op": "test", "path": "/metadata/uid", "value": uid},
                {"op": "add", "path": "/metadata/annotations/opendatahub.io~1notebook-image-hidden", "value": "false"},
                {
                    "op": "replace",
                    "path": "/metadata/annotations/opendatahub.io~1notebook-image-desc",
                    "value": drifted_description,
                },
            ],
        ).to_dict()["metadata"]["annotations"]
        assert patched[HIDDEN_ANNOTATION] == "false" and patched[DESCRIPTION_ANNOTATION] == drifted_description, (
            f"{target} did not accept the visibility and description patch"
        )

        # A status update alone proves nothing. Read both values from the same
        # snapshot in which the operator has restored its manifest description.
        try:
            for current in TimeoutSampler(wait_timeout=180, sleep=2, func=lambda: imagestream.instance):
                current_metadata = current.to_dict()["metadata"]
                assert current_metadata["uid"] == uid, f"{target} was replaced during reconciliation"
                current_annotations = current_metadata.get("annotations", {})
                if current_annotations.get(DESCRIPTION_ANNOTATION) == description:
                    hidden = current_annotations.get(HIDDEN_ANNOTATION)
                    assert hidden == "false", f"{target} reconciled but reset {HIDDEN_ANNOTATION} to {hidden!r}"
                    break
        except TimeoutExpiredError:
            pytest.fail(f"{target}: Workbenches Operator did not restore the description within 180 seconds")
    finally:
        # Merge-patch null removes the key if it did not exist before the test.
        imagestream.api.patch(
            name=imagestream.name,
            namespace=namespace,
            content_type="application/merge-patch+json",
            body={
                "metadata": {
                    "uid": uid,
                    "annotations": {
                        HIDDEN_ANNOTATION: annotations.get(HIDDEN_ANNOTATION),
                        DESCRIPTION_ANNOTATION: description,
                    },
                }
            },
        )
