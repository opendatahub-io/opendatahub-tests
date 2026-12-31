from typing import cast

import pytest
from ogx_client import OgxClient

from tests.ogx.constants import ModelInfo
from tests.ogx.utils import resolve_embedding_dimension, select_ogx_model


class DummyModel:
    def __init__(self, model_id: str, model_type: str = "llm") -> None:
        self.id: str = model_id
        self.custom_metadata: dict[str, str | int] = {"model_type": model_type}


class DummyProvider:
    def __init__(self, provider_id: str) -> None:
        self.provider_id: str = provider_id


@pytest.mark.ogx
@pytest.mark.tier1
@pytest.mark.parametrize(
    ("configured_model", "available_models", "expected_model_id"),
    [
        # Exact match preferred over substring or position
        (
            "Qwen3.8-27B",
            [
                DummyModel(model_id="vllm-inference/Qwen3.8-27B-Vision"),
                DummyModel(model_id="Qwen3.8-27B"),
            ],
            "Qwen3.8-27B",
        ),
        # Substring fallback when exact match is not found
        (
            "Qwen3.8-27B",
            [
                DummyModel(model_id="vllm-inference/Other-Vision-3.2"),
                DummyModel(model_id="vllm-inference/Qwen3.8-27B"),
            ],
            "vllm-inference/Qwen3.8-27B",
        ),
        # Unmatched configured model falls back to qwen model or first non-vision LLM
        (
            "NonExistentModel",
            [
                DummyModel(model_id="vllm-inference/Other-Vision-3.2"),
                DummyModel(model_id="vllm-inference/Qwen3.8-27B"),
            ],
            "vllm-inference/Qwen3.8-27B",
        ),
        # No configured model selects non-vision qwen model over qwen vision model
        (
            "",
            [
                DummyModel(model_id="vllm-inference/Qwen2.5-VL-7B-Instruct"),
                DummyModel(model_id="vllm-inference/Qwen3.8-27B"),
            ],
            "vllm-inference/Qwen3.8-27B",
        ),
        # No configured model selects qwen model if present
        (
            "",
            [
                DummyModel(model_id="vllm-inference/Other-Vision-3.2"),
                DummyModel(model_id="vllm-inference/Qwen3.8-27B"),
            ],
            "vllm-inference/Qwen3.8-27B",
        ),
        # Vision-only models fall back to first LLM model
        (
            "",
            [
                DummyModel(model_id="vllm-inference/Other-Vision-3.2"),
            ],
            "vllm-inference/Other-Vision-3.2",
        ),
    ],
)
def test_ogx_models_selection(
    configured_model: str,
    available_models: list[DummyModel],
    expected_model_id: str,
) -> None:
    """
    Given configured model name, list of available models, and expected result,
    When select_ogx_model is called,
    Then it returns the expected model ID based on model selection priority rules.
    """
    mock_providers = [DummyProvider(provider_id="sentence-transformers")]

    embedding_model = DummyModel(model_id="sentence-transformers/all-MiniLM-L6-v2", model_type="embedding")
    embedding_model.custom_metadata["embedding_dimension"] = 384
    embedding_model.custom_metadata["provider_id"] = "sentence-transformers"
    available_models.append(embedding_model)

    result = select_ogx_model(
        models=available_models,
        providers=mock_providers,
        configured_model=configured_model,
    )
    assert result.model_id == expected_model_id


@pytest.mark.ogx
@pytest.mark.tier1
def test_ogx_models_selection_no_llm_raises_value_error() -> None:
    """
    Given a list of models with no LLM model,
    When select_ogx_model is called,
    Then it raises a ValueError indicating no LLM models were found.
    """
    mock_providers = [DummyProvider(provider_id="sentence-transformers")]
    embedding_model = DummyModel(model_id="sentence-transformers/all-MiniLM-L6-v2", model_type="embedding")
    embedding_model.custom_metadata["embedding_dimension"] = 384
    embedding_model.custom_metadata["provider_id"] = "sentence-transformers"

    with pytest.raises(ValueError, match="No LLM models found in OGX client"):
        select_ogx_model(
            models=[embedding_model],
            providers=mock_providers,
            configured_model="",
        )


@pytest.mark.ogx
@pytest.mark.tier1
def test_ogx_models_selection_no_embedding_model_raises_value_error() -> None:
    """
    Given a list of models with an LLM model but no embedding model matching the provider,
    When select_ogx_model is called,
    Then it raises a ValueError indicating no embedding model was found for the provider.
    """
    mock_providers = [DummyProvider(provider_id="sentence-transformers")]
    llm_model = DummyModel(model_id="vllm-inference/Qwen3.8-27B", model_type="llm")

    with pytest.raises(ValueError, match="No embedding model found for provider: sentence-transformers"):
        select_ogx_model(
            models=[llm_model],
            providers=mock_providers,
            configured_model="",
        )


class DummyEmbeddingItem:
    def __init__(self, embedding: list[float]) -> None:
        self.embedding: list[float] = embedding


class DummyEmbeddingsResponse:
    def __init__(self, data: list[DummyEmbeddingItem]) -> None:
        self.data: list[DummyEmbeddingItem] = data


class DummyEmbeddingsApi:
    def __init__(self, dimension: int) -> None:
        self.dimension: int = dimension

    def create(self, model: str, input: str, encoding_format: str) -> DummyEmbeddingsResponse:
        assert encoding_format == "float", "the dimension probe must request float encoding"
        return DummyEmbeddingsResponse(data=[DummyEmbeddingItem(embedding=[0.0] * self.dimension)])


class DummyOgxClient:
    def __init__(self, dimension: int) -> None:
        self.embeddings: DummyEmbeddingsApi = DummyEmbeddingsApi(dimension)


def _build_model_info(embedding_dimension: int) -> ModelInfo:
    mock_providers = [DummyProvider(provider_id="sentence-transformers")]
    embedding_model = DummyModel(model_id="sentence-transformers/all-MiniLM-L6-v2", model_type="embedding")
    embedding_model.custom_metadata["embedding_dimension"] = embedding_dimension
    embedding_model.custom_metadata["provider_id"] = "sentence-transformers"
    llm_model = DummyModel(model_id="vllm-inference/Qwen3.8-27B")
    return select_ogx_model(
        models=[llm_model, embedding_model],
        providers=mock_providers,
        configured_model="",
    )


@pytest.mark.ogx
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
    Given a model whose registered embedding_dimension disagrees with the server's
    actual embedding output,
    When resolve_embedding_dimension is called,
    Then the returned ModelInfo uses the actual embedding length.
    """
    model_info = _build_model_info(embedding_dimension=metadata_dimension)
    result = resolve_embedding_dimension(
        ogx_client=cast(OgxClient, DummyOgxClient(dimension=actual_dimension)),
        model_info=model_info,
    )
    assert result.embedding_dimension == expected_dimension
    assert result.model_id == model_info.model_id
    assert result.embedding_model == model_info.embedding_model
