import pytest
from ocp_resources.resource import get_client

from tests.model_serving.model_server.utils import is_power_cluster
from utilities.path_utils import resolve_repo_path

# Directories or files (relative to the repo root) that cannot run on Power (ppc64le) clusters.
# Add an entry here to deselect more tests on Power.
POWER_UNSUPPORTED_PATHS: tuple[str, ...] = (
    "tests/model_serving/model_runtime/openvino",
    "tests/model_serving/model_runtime/mlserver/gpu",
)


def _power_cluster_detected() -> bool:
    """Return True when the cluster workers are Power (ppc64le); False if the cluster is unreachable."""
    try:
        return is_power_cluster(client=get_client())
    except Exception:  # noqa: BLE001
        return False


def pytest_collection_modifyitems(items: list[pytest.Item], config: pytest.Config) -> None:
    """Deselect tests under ``POWER_UNSUPPORTED_PATHS`` when the cluster workers are Power (ppc64le)."""
    if config.option.collectonly or config.option.setupplan:
        return

    unsupported_paths = [resolve_repo_path(source=relative_path) for relative_path in POWER_UNSUPPORTED_PATHS]
    matching_items = [item for item in items if any(item.path.is_relative_to(path) for path in unsupported_paths)]
    if not matching_items or not _power_cluster_detected():
        return

    config.hook.pytest_deselected(items=matching_items)
    items[:] = [item for item in items if item not in matching_items]

