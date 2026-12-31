from typing import Any

import pytest

from tests.ogx.server_config import build_ogx_server_config
from tests.ogx.utils import dummy_files_factory, dummy_vector_io_factory


@pytest.mark.ogx
def test_build_ogx_server_config_default() -> None:
    """Verify that default OGX server configuration omits network spec and sets default workload resources."""
    config = build_ogx_server_config(
        vector_io_provider_deployment_config_factory=dummy_vector_io_factory,
        files_provider_config_factory=dummy_files_factory,
        is_disconnected_cluster=False,
        params={},
    )

    assert config["distribution"] == {"name": "rh"}
    assert "network" not in config
    assert config["workload"]["resources"]["requests"] == {"cpu": "1", "memory": "1Gi"}
    assert config["workload"]["resources"]["limits"] == {"cpu": "2", "memory": "2Gi"}


@pytest.mark.ogx
def test_build_ogx_server_config_custom_network() -> None:
    """Verify that custom network specification in params is included in the returned configuration."""
    network_spec: dict[str, Any] = {"policy": {"enabled": True}}
    config = build_ogx_server_config(
        vector_io_provider_deployment_config_factory=dummy_vector_io_factory,
        files_provider_config_factory=dummy_files_factory,
        is_disconnected_cluster=False,
        params={"network": network_spec},
    )

    assert config["network"] == network_spec


@pytest.mark.ogx
@pytest.mark.tier1
def test_build_ogx_server_config_forwards_embedding_dimension(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that the configured embedding dimension is forwarded to the OGX server workload."""
    monkeypatch.setattr("tests.ogx.server_config.OGX_CORE_EMBEDDING_DIMENSION", "1536")
    config = build_ogx_server_config(
        vector_io_provider_deployment_config_factory=dummy_vector_io_factory,
        files_provider_config_factory=dummy_files_factory,
        is_disconnected_cluster=False,
        params={},
    )

    env_vars = config["workload"]["overrides"]["env"]
    embedding_dimension_vars = [var for var in env_vars if var["name"] == "EMBEDDING_DIMENSION"]
    assert embedding_dimension_vars == [{"name": "EMBEDDING_DIMENSION", "value": "1536"}]


@pytest.mark.ogx
@pytest.mark.tier1
def test_build_ogx_server_config_omits_embedding_dimension_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that EMBEDDING_DIMENSION is not set when no embedding dimension is configured."""
    monkeypatch.setattr("tests.ogx.server_config.OGX_CORE_EMBEDDING_DIMENSION", "")
    config = build_ogx_server_config(
        vector_io_provider_deployment_config_factory=dummy_vector_io_factory,
        files_provider_config_factory=dummy_files_factory,
        is_disconnected_cluster=False,
        params={},
    )

    env_names = {var["name"] for var in config["workload"]["overrides"]["env"]}
    assert "EMBEDDING_DIMENSION" not in env_names
