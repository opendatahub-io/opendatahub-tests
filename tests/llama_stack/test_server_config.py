import os
from typing import Any, Dict, Generator

import pytest


@pytest.mark.llama_stack
@pytest.mark.tier1
@pytest.mark.parametrize(
    "llama_stack_server_config",
    [{"embedding_dimension": "1536"}],
    indirect=True,
)
def test_llama_stack_server_config_forwards_embedding_dimension_param(
    llama_stack_server_config: Dict[str, Any],
) -> None:
    """Verify that the embedding_dimension parameter is forwarded to the llama-stack server workload."""
    env_vars = llama_stack_server_config["containerSpec"]["env"]
    embedding_dimension_vars = [var for var in env_vars if var["name"] == "EMBEDDING_DIMENSION"]
    assert embedding_dimension_vars == [{"name": "EMBEDDING_DIMENSION", "value": "1536"}]


class TestEmbeddingDimensionFromEnvironment:
    """Runs the config fixture with LLS_CORE_EMBEDDING_DIMENSION set in the environment."""

    @pytest.fixture(autouse=True, scope="class")
    def _set_embedding_dimension_env(self) -> Generator[None, None, None]:
        os.environ["LLS_CORE_EMBEDDING_DIMENSION"] = "1536"
        yield
        os.environ.pop("LLS_CORE_EMBEDDING_DIMENSION", None)

    @pytest.mark.llama_stack
    @pytest.mark.tier1
    def test_llama_stack_server_config_forwards_embedding_dimension_env(
        self,
        llama_stack_server_config: Dict[str, Any],
    ) -> None:
        """Verify that LLS_CORE_EMBEDDING_DIMENSION is forwarded to the llama-stack server workload."""
        env_vars = llama_stack_server_config["containerSpec"]["env"]
        embedding_dimension_vars = [var for var in env_vars if var["name"] == "EMBEDDING_DIMENSION"]
        assert embedding_dimension_vars == [{"name": "EMBEDDING_DIMENSION", "value": "1536"}]


class TestEmbeddingDimensionOmittedByDefault:
    """Runs the config fixture with LLS_CORE_EMBEDDING_DIMENSION unset in the environment."""

    @pytest.fixture(autouse=True, scope="class")
    def _unset_embedding_dimension_env(self) -> Generator[None, None, None]:
        saved_value = os.environ.pop("LLS_CORE_EMBEDDING_DIMENSION", None)
        yield
        if saved_value is not None:
            os.environ["LLS_CORE_EMBEDDING_DIMENSION"] = saved_value

    @pytest.mark.llama_stack
    @pytest.mark.tier1
    def test_llama_stack_server_config_omits_embedding_dimension_by_default(
        self,
        llama_stack_server_config: Dict[str, Any],
    ) -> None:
        """Verify that EMBEDDING_DIMENSION is not set when no embedding dimension is configured."""
        env_vars = llama_stack_server_config["containerSpec"]["env"]
        env_names = [var["name"] for var in env_vars]
        assert "EMBEDDING_DIMENSION" not in env_names
