"""Fixtures for the local LIME and SHAP explainer contract tests."""

from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
from kubernetes.dynamic import DynamicClient
from ocp_resources.config_map import ConfigMap
from ocp_resources.inference_service import InferenceService
from ocp_resources.namespace import Namespace
from ocp_resources.serving_runtime import ServingRuntime
from ocp_resources.trustyai_service import TrustyAIService

from tests.ai_safety.trustyai_service.constants import (
    EXPLAINABILITY_TRAINING_DATA,
    GAUSSIAN_CREDIT_MODEL,
    GAUSSIAN_CREDIT_MODEL_RESOURCES,
    GAUSSIAN_CREDIT_MODEL_STORAGE_URI,
    XGBOOST,
)
from tests.ai_safety.trustyai_service.explainability.utils import (
    configure_local_explainers,
    first_training_features,
    get_deployed_model_prediction,
    get_internal_model_url,
    upload_training_data_and_get_prediction_id,
)
from tests.ai_safety.trustyai_service.trustyai_service_utils import (
    TrustyAIServiceClient,
    wait_for_isvc_deployment_registered_by_trustyai_service,
)
from utilities.constants import KServeDeploymentType
from utilities.inference_utils import create_isvc


@pytest.fixture(scope="class")
def explainability_gaussian_credit_model(
    pytestconfig: pytest.Config,
    admin_client: DynamicClient,
    model_namespace: Namespace,
    trustyai_service: TrustyAIService,
    mlserver_runtime: ServingRuntime,
    kserve_raw_config: ConfigMap,
    kserve_logger_ca_bundle: ConfigMap,
    teardown_resources: bool,
) -> Generator[InferenceService, Any, Any]:
    """Provides an internal unauthenticated model endpoint for local explanations.

    The local explainer connects to the deployed model directly, so the model is
    deployed without authentication or an external route. The registration wait
    ensures the operator-applied payload-capture patch has rolled out before
    explanations start, keeping the model pod stable during the test.
    """
    # Dependency only: keeps the service available for the KServe logger webhook.
    del trustyai_service
    if pytestconfig.option.post_upgrade:
        pytest.skip("Local explainer tests create their own unauthenticated model")

    model_namespace_name = model_namespace.name
    runtime_name = mlserver_runtime.name
    assert model_namespace_name is not None
    assert runtime_name is not None

    with create_isvc(
        client=admin_client,
        namespace=model_namespace_name,
        name=GAUSSIAN_CREDIT_MODEL,
        deployment_mode=KServeDeploymentType.RAW_DEPLOYMENT,
        model_format=XGBOOST,
        runtime=runtime_name,
        storage_uri=GAUSSIAN_CREDIT_MODEL_STORAGE_URI,
        enable_auth=False,
        external_route=False,
        wait_for_predictor_pods=False,
        resources=GAUSSIAN_CREDIT_MODEL_RESOURCES,
        teardown=teardown_resources,
    ) as isvc:
        wait_for_isvc_deployment_registered_by_trustyai_service(
            client=admin_client,
            isvc=isvc,
            runtime_name=runtime_name,
        )
        yield isvc


@pytest.fixture(scope="class")
def explainability_model_url(
    admin_client: DynamicClient,
    explainability_gaussian_credit_model: InferenceService,
    mlserver_runtime: ServingRuntime,
) -> str:
    """Provides the cluster-local KServe server root used by local explainers."""
    runtime_name = mlserver_runtime.name
    assert runtime_name is not None
    return get_internal_model_url(
        client=admin_client,
        inference_service=explainability_gaussian_credit_model,
        runtime_name=runtime_name,
    )


@pytest.fixture(scope="class")
def explainability_trustyai_service(
    admin_client: DynamicClient,
    trustyai_service: TrustyAIService,
    explainability_model_url: str,
) -> Generator[TrustyAIService, Any, Any]:
    """Provides a TrustyAI service with local explainers enabled for the test."""
    with configure_local_explainers(
        client=admin_client,
        trustyai_service=trustyai_service,
        model_url=explainability_model_url,
    ):
        yield trustyai_service


@pytest.fixture(scope="class")
def explainability_model_prediction(
    admin_client: DynamicClient,
    explainability_gaussian_credit_model: InferenceService,
) -> float:
    """Provides the deployed model's own prediction for the stored instance row.

    Computed once per class so each explanation can be compared against an
    independent KServe V2 call rather than only against itself.
    """
    return get_deployed_model_prediction(
        client=admin_client,
        inference_service=explainability_gaussian_credit_model,
        feature_row=first_training_features(),
    )


@pytest.fixture(scope="class")
def explainability_prediction_id(
    admin_client: DynamicClient,
    current_client_token: str,
    explainability_trustyai_service: TrustyAIService,
    explainability_gaussian_credit_model: InferenceService,
) -> str:
    """Provides one organic prediction ID created by the explainability data upload."""
    client = TrustyAIServiceClient(
        token=current_client_token,
        service=explainability_trustyai_service,
        client=admin_client,
    )
    model_name = explainability_gaussian_credit_model.name
    assert model_name is not None
    return upload_training_data_and_get_prediction_id(
        client=client,
        data_path=Path(EXPLAINABILITY_TRAINING_DATA),
        model_name=model_name,
    )
