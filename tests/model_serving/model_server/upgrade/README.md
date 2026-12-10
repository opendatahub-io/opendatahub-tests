# Model Serving Upgrade Tests

These tests verify that model-serving workloads and their Kueue integration survive a RHOAI operator upgrade.

## How it works

Tests are split into two phases using pytest markers:

- `@pytest.mark.pre_upgrade` — deploy resources, run inference, capture baselines to ConfigMaps
- `@pytest.mark.post_upgrade` — verify resources survived, compare against baselines, run inference again

The CI pipeline runs pre-upgrade tests on the source branch, upgrades the operator, and runs post-upgrade tests on the target branch. Scenarios that compare pre- and post-upgrade state save their baselines in ConfigMaps in their own namespaces. Auth scenarios store bearer tokens separately in Secrets in the same namespace.

Leave the test resources and baselines intact between phases.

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
- **CPU-only**: This suite does not cover upgrades of GPU-accelerated model deployments.

## Maintenance

Owned by the **Serving Orchestration** team.

- Keep resource names and namespaces consistent across source and target branches so post-upgrade tests can find the pre-upgrade resources.
- If a new post-upgrade check needs resources or baseline data that the source suite doesn't create, backport that setup to the oldest supported source branch before enabling the check on that path.
