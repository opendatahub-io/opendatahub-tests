"""Local LIME and SHAP explainer contract tests against a deployed model.

Scope and limits:

- Enablement is test-side. The explainers are off by default and the
  TrustyAIService CR exposes no field for the transport allowlist, so the
  fixture patches the generated Deployment. These tests prove service behaviour
  when configured; they do not prove that an administrator can enable the
  feature through the operator.
- Model access is the narrow case: unauthenticated, plain HTTP, cluster
  internal. Auth tokens, client certificates, and custom CA bundles are covered
  by the provider unit tests, not here.
- Every explanation requests all stored features, so attributions are asserted
  as an exact feature set rather than a subset.
- ``prediction_output`` is compared against an independent KServe V2 call to the
  deployed model for the same stored row.
"""

from http import HTTPStatus

import pytest
from kubernetes.dynamic import DynamicClient
from ocp_resources.inference_service import InferenceService
from ocp_resources.trustyai_service import TrustyAIService

from tests.ai_safety.trustyai_service.explainability.utils import (
    LOCAL_EXPLAINER_HTTP_TIMEOUT,
    assert_credential_absent,
    build_local_explanation_payload,
    lime_explainer_config,
    request_lime_explanation,
    request_shap_explanation,
    shap_explainer_config,
    trustyai_client,
)

UNKNOWN_PREDICTION_ID: str = "missing-prediction-id"
CREDENTIAL_SECRET: str = "s3cr3t-canary-value"
CREDENTIAL_BEARING_MODEL_URL: str = f"https://user:{CREDENTIAL_SECRET}@model.example"  # pragma: allowlist secret


@pytest.mark.parametrize(
    "model_namespace, trustyai_service",
    [
        pytest.param(
            {"name": "test-local-explainers-pvc"},
            {"storage": "pvc"},
            id="test_pvc_storage",
        ),
    ],
    indirect=True,
)
@pytest.mark.ai_safety
@pytest.mark.tier2
@pytest.mark.rawdeployment
class TestLocalExplainersPvc:
    """Verify local explanation contracts against PVC-backed stored data."""

    def test_local_lime_returns_regression_attributions(
        self,
        admin_client: DynamicClient,
        current_client_token: str,
        explainability_trustyai_service: TrustyAIService,
        explainability_gaussian_credit_model: InferenceService,
        explainability_model_url: str,
        explainability_prediction_id: str,
        explainability_model_prediction: float,
    ) -> None:
        """Given stored target data, when LIME is requested, then finite attributions are returned."""
        request_lime_explanation(
            admin_client=admin_client,
            current_client_token=current_client_token,
            trustyai_service=explainability_trustyai_service,
            model_name=explainability_gaussian_credit_model.name,
            model_url=explainability_model_url,
            prediction_id=explainability_prediction_id,
            expected_prediction=explainability_model_prediction,
        )

    def test_local_shap_preserves_identity_additivity(
        self,
        admin_client: DynamicClient,
        current_client_token: str,
        explainability_trustyai_service: TrustyAIService,
        explainability_gaussian_credit_model: InferenceService,
        explainability_model_url: str,
        explainability_prediction_id: str,
        explainability_model_prediction: float,
    ) -> None:
        """Given stored target data, when SHAP is requested, then identity-link additivity holds."""
        request_shap_explanation(
            admin_client=admin_client,
            current_client_token=current_client_token,
            trustyai_service=explainability_trustyai_service,
            model_name=explainability_gaussian_credit_model.name,
            model_url=explainability_model_url,
            prediction_id=explainability_prediction_id,
            expected_prediction=explainability_model_prediction,
        )

    @pytest.mark.parametrize("algorithm", ["lime", "shap"])
    def test_local_explanation_unknown_prediction_returns_data_missing(
        self,
        admin_client: DynamicClient,
        current_client_token: str,
        explainability_trustyai_service: TrustyAIService,
        explainability_gaussian_credit_model: InferenceService,
        explainability_model_url: str,
        explainability_prediction_id: str,
        algorithm: str,
    ) -> None:
        """Given stored data and an unknown ID, when explained, then the mapped error is data_missing.

        The upload fixture keeps stored data present, so `data_missing` can only
        mean the prediction ID is unknown, not that the model has no data.
        """
        assert explainability_prediction_id != UNKNOWN_PREDICTION_ID
        response = trustyai_client(
            admin_client=admin_client,
            current_client_token=current_client_token,
            trustyai_service=explainability_trustyai_service,
        ).request_local_explanation(
            algorithm=algorithm,
            payload=build_local_explanation_payload(
                model_url=explainability_model_url,
                model_name=explainability_gaussian_credit_model.name,
                prediction_id=UNKNOWN_PREDICTION_ID,
                explainer_config=lime_explainer_config() if algorithm == "lime" else shap_explainer_config(),
            ),
            timeout=LOCAL_EXPLAINER_HTTP_TIMEOUT,
        )

        assert response.status_code == HTTPStatus.NOT_FOUND, response.text
        error_detail = response.json().get("detail")
        assert isinstance(error_detail, dict), response.text
        assert error_detail.get("code") == "data_missing", response.text

    @pytest.mark.parametrize("algorithm", ["lime", "shap"])
    def test_local_explanation_does_not_reflect_model_credentials(
        self,
        admin_client: DynamicClient,
        current_client_token: str,
        explainability_trustyai_service: TrustyAIService,
        explainability_gaussian_credit_model: InferenceService,
        algorithm: str,
    ) -> None:
        """Given a credential-bearing model URL, when explained, then the 422 response is sanitized."""
        payload = build_local_explanation_payload(
            model_url=CREDENTIAL_BEARING_MODEL_URL,
            model_name=explainability_gaussian_credit_model.name,
            prediction_id=UNKNOWN_PREDICTION_ID,
            explainer_config=lime_explainer_config() if algorithm == "lime" else shap_explainer_config(),
        )
        response = trustyai_client(
            admin_client=admin_client,
            current_client_token=current_client_token,
            trustyai_service=explainability_trustyai_service,
        ).request_local_explanation(
            algorithm=algorithm,
            payload=payload,
            timeout=LOCAL_EXPLAINER_HTTP_TIMEOUT,
        )

        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY, response.text
        validation_errors = response.json().get("detail")
        assert isinstance(validation_errors, list), response.text
        for error in validation_errors:
            assert "input" not in error
            assert "ctx" not in error
        assert_credential_absent(payload=response.json(), credential=CREDENTIAL_SECRET)


@pytest.mark.parametrize(
    "model_namespace, trustyai_service",
    [
        pytest.param(
            {"name": "test-local-explainers-db"},
            {"storage": "db"},
            id="test_db_storage",
        ),
    ],
    indirect=True,
)
@pytest.mark.ai_safety
@pytest.mark.tier2
@pytest.mark.rawdeployment
class TestLocalExplainersDb:
    """Verify the local explanation storage read path against database-backed data."""

    def test_local_lime_returns_regression_attributions(
        self,
        admin_client: DynamicClient,
        current_client_token: str,
        explainability_trustyai_service: TrustyAIService,
        explainability_gaussian_credit_model: InferenceService,
        explainability_model_url: str,
        explainability_prediction_id: str,
        explainability_model_prediction: float,
    ) -> None:
        """Given database-backed target data, when LIME is requested, then finite attributions are returned."""
        request_lime_explanation(
            admin_client=admin_client,
            current_client_token=current_client_token,
            trustyai_service=explainability_trustyai_service,
            model_name=explainability_gaussian_credit_model.name,
            model_url=explainability_model_url,
            prediction_id=explainability_prediction_id,
            expected_prediction=explainability_model_prediction,
        )

    def test_local_shap_preserves_identity_additivity(
        self,
        admin_client: DynamicClient,
        current_client_token: str,
        explainability_trustyai_service: TrustyAIService,
        explainability_gaussian_credit_model: InferenceService,
        explainability_model_url: str,
        explainability_prediction_id: str,
        explainability_model_prediction: float,
    ) -> None:
        """Given database-backed target data, when SHAP is requested, then identity-link additivity holds."""
        request_shap_explanation(
            admin_client=admin_client,
            current_client_token=current_client_token,
            trustyai_service=explainability_trustyai_service,
            model_name=explainability_gaussian_credit_model.name,
            model_url=explainability_model_url,
            prediction_id=explainability_prediction_id,
            expected_prediction=explainability_model_prediction,
        )
