from typing import cast

import pytest
from llama_stack_client import LlamaStackClient
from llama_stack_client.types import Model

from tests.llama_stack.constants import ModelInfo
from tests.llama_stack.utils import resolve_embedding_dimension


class DummyEmbeddingModel:
    """Minimal stand-in for a llama_stack_client Model exposing only the identifier."""

    def __init__(self, identifier: str) -> None:
        self.identifier: str = identifier


class DummyEmbeddingsResponse:
    """Minimal stand-in for an EmbeddingsResponse exposing the embeddings list."""

    def __init__(self, embeddings: list[list[float]]) -> None:
        self.embeddings: list[list[float]] = embeddings


class DummyInferenceApi:
    """Minimal stand-in for the inference API returning fixed-size embeddings."""

    def __init__(self, dimension: int) -> None:
        self.dimension: int = dimension

    def embeddings(self, *, model_id: str, contents: list[str]) -> DummyEmbeddingsResponse:
        assert model_id, "the dimension probe must target the embedding model"
        assert contents, "the dimension probe must send probe content"
        return DummyEmbeddingsResponse(embeddings=[[0.0] * self.dimension])


class DummyLlamaStackClient:
    """Minimal stand-in for a LlamaStackClient exposing only the inference API."""

    def __init__(self, dimension: int) -> None:
        self.inference: DummyInferenceApi = DummyInferenceApi(dimension)


def _build_model_info(embedding_dimension: int) -> ModelInfo:
    """Build a ModelInfo as the llama_stack_models fixture would return it."""
    embedding_model = DummyEmbeddingModel(identifier="vllm-embedding/text-embedding-3-small")
    return ModelInfo(
        model_id="vllm-inference/llama-3.2-3b",
        embedding_model=cast(Model, embedding_model),
        embedding_dimension=embedding_dimension,
    )


@pytest.mark.llama_stack
@pytest.mark.tier1
@pytest.mark.parametrize(
    ("metadata_dimension", "actual_dimension", "expected_dimension"),
    [
        # Server metadata disagrees with the provider's actual output (stale default)
        pytest.param(768, 1536, 1536, id="test_stale_metadata_uses_actual_dimension"),
        # Server metadata matches the provider's actual output
        pytest.param(768, 768, 768, id="test_matching_metadata_keeps_dimension"),
    ],
)
def test_resolve_embedding_dimension(
    metadata_dimension: int,
    actual_dimension: int,
    expected_dimension: int,
) -> None:
    """
    Given a model whose registered embedding_dimension may disagree with the server's
    actual embedding output,
    When resolve_embedding_dimension is called,
    Then the returned ModelInfo uses the actual embedding length.
    """
    model_info = _build_model_info(embedding_dimension=metadata_dimension)
    result = resolve_embedding_dimension(
        llama_stack_client=cast(LlamaStackClient, DummyLlamaStackClient(dimension=actual_dimension)),
        model_info=model_info,
    )
    assert result.embedding_dimension == expected_dimension
    assert result.model_id == model_info.model_id
    assert result.embedding_model == model_info.embedding_model
