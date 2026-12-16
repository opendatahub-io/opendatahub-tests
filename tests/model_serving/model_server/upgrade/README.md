# Model Serving Upgrade Tests

These tests verify that model-serving workloads and their Kueue integration survive a RHOAI operator upgrade.

## How it works

Tests are split into two phases using pytest markers:

- `@pytest.mark.pre_upgrade` — deploy resources, run inference, capture baselines to ConfigMaps
- `@pytest.mark.post_upgrade` — verify resources survived, compare against baselines, run inference again

The CI pipeline runs pre-upgrade tests on the source branch, upgrades the operator, and runs post-upgrade tests on the target branch. Scenarios that compare pre- and post-upgrade state save their baselines in ConfigMaps in their own namespaces. Auth scenarios store bearer tokens separately in Secrets in the same namespace.

Leave the test resources and baselines intact between phases. Running pre-upgrade again before post-upgrade skips each scenario whose namespace already exists (`create_upgrade_namespace`).

## Baselines

Scenarios that compare pre- and post-upgrade state follow one pattern:

- **Pre-upgrade:** `test_save_<scenario>_baseline` saves the baseline in the ConfigMap `upgrade-test-baseline` in the scenario's own namespace. It depends on the scenario's "exists" test. Auth scenarios save their bearer token in the Secret `upgrade-test-auth-token` in the same namespace.
- **Post-upgrade:** `test_baseline_exists_post_upgrade` checks that the ConfigMap survived. Each comparison test reads its values with `load_resource_baseline`, which skips the test when the ConfigMap is missing.

A missing baseline then gives one clear failure, the comparisons skip with the reason, and the other checks (exists, inference) still show whether the workload works.

Rules. Follow them when changing these tests; do not work around them:

- **MUST save baselines in an explicit `test_save_*_baseline` pre-upgrade test** that depends on the scenario's "exists" test. Do not save baselines in fixtures or fixture teardown.
- **MUST keep each baseline in its own scenario namespace.** Do not share a baseline ConfigMap or token Secret between scenarios.
- **MUST add `test_baseline_exists_post_upgrade` to every scenario that saves a baseline.** A missing baseline must fail exactly this one test.
- **MUST read baselines with `load_resource_baseline` inside each comparison test.** Do not make checks that don't compare against the baseline depend on it.

## Kueue setup

The Kueue scenarios (`test_upgrade_kserve_kueue_raw.py`, `test_upgrade_llmd_auth_kueue.py`, `test_upgrade_admission_check.py`) share one session fixture, `upgrade_kueue`. In pre-upgrade it sets the DSC Kueue component to `Unmanaged` and enables the frameworks in `UPGRADE_KUEUE_FRAMEWORKS` (currently `BatchJob`). Post-upgrade does not touch Kueue. If the upgrade changed these settings, `test_kueue_settings_preserved_post_upgrade` fails and the Kueue tests that use `upgrade_kueue` skip with the reason.

**Decision: the Kueue changes are never undone**, not even with `--delete-pre-upgrade-resources`. The cluster stays `Unmanaged` with the required frameworks enabled. Other suites, including suites from other repos, run on the same cluster, and we can't know what they need. Restoring could also remove frameworks added by the upgrade or by other teams.

Rules. Follow them when changing these tests; do not work around them:

- **MUST change Kueue only in `upgrade_kueue`.** Do not add another fixture or helper that changes the DSC Kueue state or the Kueue CR. If a scenario needs another framework, add it to `UPGRADE_KUEUE_FRAMEWORKS`.
- **MUST NOT restore or remove Kueue settings.** Do not add code that saves and restores the DSC Kueue state or the Kueue frameworks.
- **MUST NOT add Kueue handling for repeated or interrupted pre-upgrade runs.** Pre/post runs work in pairs; a repeated pre-upgrade run skips at the namespace fixtures, and nothing else should hide it.

## Running locally

See [docs/UPGRADE.md](../../../../docs/UPGRADE.md) for general upgrade test instructions.

```bash
# Pre-upgrade (run on source version cluster)
uv run pytest --pre-upgrade tests/model_serving/model_server/upgrade/

# Post-upgrade (run after operator upgrade)
uv run pytest --post-upgrade tests/model_serving/model_server/upgrade/

# List the tests selected for each phase without running them
uv run pytest --collect-only -q --pre-upgrade tests/model_serving/model_server/upgrade/
uv run pytest --collect-only -q --post-upgrade tests/model_serving/model_server/upgrade/
```

To run a single scenario, replace the directory with the corresponding `test_upgrade*.py` file. Use collection on the branch you plan to run to see which scenarios it covers.

## Known limitations

- **2.25.x → 3.x cross-major upgrades** use a separate pipeline and test suite.
- **OVMS → MLServer migration window (RHOAIENG-95304)**: this branch deploys MLServer (ONNX models). Until the oldest supported pre-upgrade release branch also deploys MLServer, post-upgrade lanes may face ISVCs that were created by an OVMS branch (`openvino_ir` format). The helpers `get_upgrade_isvc_inference_config`, `get_upgrade_isvc_metrics_query`, and `get_upgrade_modelcar_storage_uri` in `utils.py` select the matching payload/metric/ModelCar by the ISVC's model format (and storage URI, since the S3 MNIST ONNX model and the `MLSERVER_ONNX` ResNet-50 ModelCar share the `onnx` format but need different payloads), so post-upgrade verification works for both. Remove the `openvino_ir` branches of these helpers once the oldest supported pre-upgrade branch deploys MLServer.
- **CPU-only**: This suite does not cover upgrades of GPU-accelerated model deployments.

## Maintenance

Owned by the **Serving Orchestration** team.

- Keep resource names and namespaces consistent across source and target branches so post-upgrade tests can find the pre-upgrade resources.
- If a new post-upgrade check needs resources or baseline data that the source suite doesn't create, backport that setup to the oldest supported source branch before enabling the check on that path.
