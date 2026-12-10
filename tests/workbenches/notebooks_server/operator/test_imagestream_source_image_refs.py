"""Validate image sources for RHOAI notebook and pipeline runtime ImageStreams."""

import re

import pytest
from kubernetes.dynamic import DynamicClient
from ocp_resources.image_stream import ImageStream
from pytest_testconfig import config as py_config

from utilities.general import validate_image_format
from utilities.infra import get_product_version

pytestmark = [pytest.mark.downstream_only, pytest.mark.smoke]


def _validate_tag_source(
    tag_ref: str,
    source: dict[str, str],
    required_csv_refs: set[str] | None,
) -> list[str]:
    """Check an ImageStream tag's source image and return any validation errors.

    Args:
        tag_ref: ImageStream name and tag, used in failure messages.
        source: Tag's `spec.tags[].from` fields.
        required_csv_refs: Allowed CSV image references, or None for a format-only check.

    Returns:
        Descriptions of invalid image sources.
    """
    image = source.get("name")
    if source.get("kind") != "DockerImage" or not image:
        return [f"{tag_ref}: expected a DockerImage source with an image reference"]

    errors = []
    is_valid, error = validate_image_format(image=image)
    if not is_valid:
        errors.append(f"{tag_ref}: {error}")
    if required_csv_refs is not None and image not in required_csv_refs:
        errors.append(f"{tag_ref}: image {image} is not in the installed CSV's spec.relatedImages")
    return errors


def test_notebook_imagestream_image_sources(admin_client: DynamicClient, related_images_refs: set[str]) -> None:
    """Given the notebook ImageStreams shipped by RHOAI in the applications namespace,
    When inspecting the declared source image of each tag,
    Then all sources use digest-pinned Red Hat registry images, active streams have a current release tag,
    and any current release tag matches the CSV.
    """
    product_version = get_product_version(admin_client=admin_client)
    release_tag = f"{product_version.major}.{product_version.minor}"
    namespace = py_config["applications_namespace"]
    imagestreams = list(
        ImageStream.get(
            client=admin_client,
            namespace=namespace,
            label_selector="opendatahub.io/notebook-image=true,app.kubernetes.io/part-of=workbenches",
        )
    )
    assert imagestreams, f"No Workbenches notebook ImageStreams found in {namespace}"

    validation_errors: list[str] = []
    for imagestream in imagestreams:
        instance = imagestream.instance
        tags = instance.spec.tags or []
        annotations = instance.metadata.annotations or {}
        is_frozen = (
            annotations.get("opendatahub.io/deprecated") == "true"
            and annotations.get("opendatahub.io/notebook-image-hidden") == "true"
        )
        if not tags:
            validation_errors.append(f"{imagestream.name}: no image tags declared")
        elif not is_frozen and not any(tag.name == release_tag for tag in tags):
            validation_errors.append(f"{imagestream.name}: missing current RHOAI release tag {release_tag}")

        for tag in tags:
            # Once RHOAI ships just two notebook images, check each current tag against its named CSV entry.
            # Keep the membership check for releases with a larger catalog and format-only checks for older tags.
            validation_errors.extend(
                _validate_tag_source(
                    tag_ref=f"{imagestream.name}:{tag.name}",
                    source=tag.get("from") or {},
                    required_csv_refs=related_images_refs if tag.name == release_tag else None,
                )
            )

    assert not validation_errors, "\n".join(validation_errors)


def test_runtime_imagestream_image_sources(admin_client: DynamicClient, related_images_refs: set[str]) -> None:
    """Given the Workbenches pipeline runtime ImageStreams shipped by RHOAI,
    When inspecting the source image of each tag,
    Then all sources use digest-pinned Red Hat registry images and unversioned streams match the CSV.
    """
    namespace = py_config["applications_namespace"]
    imagestreams = list(
        ImageStream.get(
            client=admin_client,
            namespace=namespace,
            label_selector="opendatahub.io/runtime-image=true,app.kubernetes.io/part-of=workbenches",
        )
    )
    assert imagestreams, f"No Workbenches pipeline runtime ImageStreams found in {namespace}"

    validation_errors: list[str] = []
    current_streams = []
    for imagestream in imagestreams:
        # Historical releases have calendar-version suffixes, e.g. runtime-minimal-2025-2.
        is_historical = re.search(r"-\d{4}-\d+$", imagestream.name) is not None
        if not is_historical:
            current_streams.append(imagestream.name)

        tags = imagestream.instance.spec.tags or []
        if not tags:
            validation_errors.append(f"{imagestream.name}: no image tags declared")

        for tag in tags:
            validation_errors.extend(
                _validate_tag_source(
                    tag_ref=f"{imagestream.name}:{tag.name}",
                    source=tag.get("from") or {},
                    required_csv_refs=None if is_historical else related_images_refs,
                )
            )

    assert current_streams, f"No unversioned Workbenches pipeline runtime ImageStreams found in {namespace}"
    assert not validation_errors, "\n".join(validation_errors)
