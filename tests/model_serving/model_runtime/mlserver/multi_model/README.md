# MLServer Multi-Model Serving Tests

End-to-end tests for MLServer multi-model serving on the static resident-model path.

Main suite overview: [`mlserver/README.md`](../README.md) | Test plan: [test-plans-data v1.2.0](https://gitlab.com/redhat/rhel-ai/agentic-ci/test-plans-data/-/tree/main/RHAISTRAT/20261113-140848-RHAISTRAT-3033/multi_model_serving_predictive_ai_tp)

## Scope

Validates the 10-model static resident set (3 sklearn, 2 xgboost, 2 lightgbm, 3 onnx) and the negative/upgrade scenarios that characterize MLServer's handling of malformed configuration, unsupported implementations, missing artifacts, resource and storage exhaustion, and operator upgrade preservation.

## S3 Bucket Inputs

The suite sources model artifacts from the shared QE bucket (the same bucket used by `mlserver/s3`, `mlserver/gpu`, etc.) via `MODELS_S3_BUCKET_*` + `s3_models_storage_uri`. Six prefixes must be staged in the bucket (populated via the existing QE population process; no model data is committed to the repo):

All scenario prefixes live under one dedicated namespace, separate from the
single-model dirs the other mlserver suites use under `mlserver/model_repository/`:

```text
mlserver/multi_model_repository/
├── resident_set/        — 10-model happy path (sklearn-iris-{1..3}, xgb-classifier-{1,2},
│                          lgbm-classifier-{1,2}, onnx-iris-{1..3}); also serves the CUDA,
│                          single-model regression, and fleet subsets
├── multi_version/       — shared-model v1.0 + v2.0 for name/version disambiguation
├── one_failed_model/    — 9 valid + 1 bad artifact reference (nonexistent.joblib)
├── malformed_settings/  — 2 valid + bad-model with broken JSON
├── unsupported_impl/    — 2 valid + custom.MyModel (custom-model/)
└── missing_artifact/    — 2 valid + missing-model (nonexistent.joblib)
```

`one_failed_model` and `missing_artifact` intentionally share the same failure artifact (`./nonexistent.joblib`) to cover different model-set sizes (10 vs 3) — keep both prefixes.

## Prerequisites

Same as `mlserver/s3` (consumed by `valid_aws_config`):

* S3 bucket name, region, endpoint URL, AWS access/secret keys

## Running Tests

```bash
OC_BINARY_PATH=/usr/local/bin/oc uv run pytest tests/model_serving/model_runtime/mlserver/multi_model \
  --aws-access-key-id=<aws-access-key-id> \
  --aws-secret-access-key=<aws-secret-access-key> \
  --models-s3-bucket-name=<bucket-name> \
  --models-s3-bucket-region=<region> \
  --models-s3-bucket-endpoint=<endpoint-url> \
  --ci-s3-bucket-endpoint=<endpoint-url>
```

Run a tier:

```bash
uv run pytest tests/model_serving/model_runtime/mlserver/multi_model -m tier1 --collect-only
```

Slow tests (e.g. `TC-E2E-003` 5 min stability wait) carry `@pytest.mark.slow`.

## Layout

```text
tests/model_serving/model_runtime/mlserver/
├── conftest.py  # shared runtime, ISVC, PVC, staging, and service-account fixtures
└── multi_model/
    ├── conftest.py  # scenario-only fixtures (empty storage, invalid creds, exhaustion, fleets, upgrade snapshot)
    ├── constant.py  # S3 prefixes, model names, payloads, timeouts
    ├── utils.py     # V2 helpers + pod/image utilities
    ├── test_e2e_multi_model_serving.py
    ├── test_neg_multi_model_serving.py
    ├── test_nfr_multi_model_serving.py
    ├── test_upg_multi_model_serving.py
    └── README.md
```

The suite reuses the shared `mlserver_serving_runtime`, `mlserver_pvc_inference_service`,
`mlserver_model_service_account`, `mlserver_model_pvc`, and
`mlserver_pvc_downloaded_model_data` fixtures. The local `multi_model/conftest.py`
only holds scenarios that cannot be expressed as fixture parameters.

Fleet tests (`TC-NFR-002`) size themselves to measured free capacity (min 10:1 single:multi,
up to the AC-18 full scale of 50:5) and fail loudly when the cluster is too small — see
`get_fleet_sizes`. The `FLEET_RESOURCE_PROFILE` env var selects the fleet sizing profile:
`production` (default) uses the suite-standard 1 CPU / 2Gi requests so the efficiency evidence
represents standard deployments; `compact` uses measured-need sizing for capacity-constrained
clusters. The active profile and achieved fleet sizes are recorded with the capacity plan. The
multi-model fleet stages from `S3` (each ISVC self-stages via its own storage-initializer),
matching the single-model fleet's storage choice; the `PVC` path is validated for the
single-replica reader scenario by the E2E suite, per the STRAT's storage boundary.
