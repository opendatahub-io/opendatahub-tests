# How to run upgrade tests

Note: product upgrade is out of scope for this project and should be done by the user.

## Run pre-upgrade tests

`SKIP_RESOURCE_TEARDOWN` environment variable is set to skip resources teardown.

```bash
uv run pytest --pre-upgrade

```

To run pre-upgrade tests and delete the resources at the end of the run (useful for debugging pre-upgrade tests)

```bash
uv run pytest --pre-upgrade --delete-pre-upgrade-resources
```

## Run post-upgrade tests

`REUSE_IF_RESOURCE_EXISTS` environment variable is set to reuse resources if they already exist.

```bash
uv run pytest --post-upgrade
```

## Run pre-upgrade and post-upgrade tests

```bash
uv run pytest --pre-upgrade --post-upgrade
```

## To run only specific deployment tests, pass --upgrade-deployment-modes with requested mode(s), for example

```bash
uv run pytest --pre-upgrade --post-upgrade --upgrade-deployment-modes=servelerss
```

```bash
uv run pytest --pre-upgrade --post-upgrade --upgrade-deployment-modes=servelerss,rawdeployment
```

## MaaS legacy external model migration

Install the platform before running these tests. The MaaS project provides an
[installation quickstart](https://opendatahub-io.github.io/models-as-a-service/dev/quickstart/),
[operator setup](https://opendatahub-io.github.io/models-as-a-service/dev/install/platform-setup/),
and [MaaS setup](https://opendatahub-io.github.io/models-as-a-service/dev/install/maas-setup/).
Select the source and target builds for the upgrade being tested.

The shared gateway fixture reuses an existing Route for `maas.<ingress-domain>`.
If none exists, it temporarily adds an edge Route and an HTTP listener for that
hostname, then restores the gateway on teardown. Existing HTTPS listeners and
certificates are preserved.
The temporary HTTP listener has no hostname, so the Gateway DNS controller
does not redirect the Route's hostname to the Gateway load balancer.

Tenant test Gateways use `openshift-default` by default. If the installation
provides a different GatewayClass, set `AITENANT_GATEWAY_CLASS_NAME` to that
existing class before starting pytest. For example, on an ODH installation
providing `maas-gateway-class`:

```bash
export AITENANT_GATEWAY_CLASS_NAME=maas-gateway-class
uv run pytest -v --maxfail=1 --tc=distribution:upstream \
  tests/ai_gateway/models_as_a_service/praxis/test_praxis_migration_safety.py
```

An absent GatewayClass leaves tenant Gateways waiting for a controller and
prevents their Services from being created. The tenant's MaaS API can then
crash-loop because it cannot resolve the Gateway Service, and AITenant setup
times out before the test runs.

Run [the legacy migration suite](../tests/ai_gateway/models_as_a_service/upgrade/test_external_model_legacy_migration.py)
with `--pre-upgrade` on the source release, then `--post-upgrade` after upgrading.
The source environment must serve legacy ExternalModels through IPP.

The suite deploys a small TLS upstream in its test namespace. It checks the
received target model and provider credential and returns a request-specific
receipt. Post-upgrade inference reuses the client key minted before upgrade;
its lifetime is 30 hours. The provider Secret's UID and credential digest are
also compared with the pre-upgrade baseline. The post-upgrade run requires the
original upstream and Secrets and does not recreate them. Older baselines do
not contain the credential snapshot or persisted client key. When adopting these
checks, start on a fresh source cluster, or remove only the previous migration
suite's namespace before running a new pre-upgrade phase on the source release.
Keep all resources from that new run intact for the post-upgrade phase. Simply
rerunning pre-upgrade against an existing baseline is not supported.

These checks verify inference before and after upgrade. They do not measure
traffic continuity during the upgrade or impose a downtime SLA.

For migration guards on an installed release, run
[the Praxis migration safety suite](../tests/ai_gateway/models_as_a_service/praxis/test_praxis_migration_safety.py).
It uses disposable tenants to check that `opendatahub.io/managed=false`
preserves IPP configuration during reconciliation, custom configuration blocks
migration without deleting legacy resources, and migration can proceed after
restoring product defaults or explicitly forcing it. `managed=false` alone does
not prevent cleanup during an explicitly forced migration.

[The payload-processor rollout suite](../tests/ai_gateway/models_as_a_service/multitenancy/external_model/test_tenant_external_model_rollout.py)
checks stream continuity and tenant access separately. The stream cases hold
one tenant's SSE connection open while restarting the processing ExtProc, the
pre-processing ExtProc, or both, and require ordered chunks on the same
connection after rollout. The access case checks successful inference, provider
identity, injected credentials, and foreign-key rejection for two tenants before
and after restarting both processors. It does not measure downtime or check
access continuously during rollout. Teardown verifies the controller-owned
credential copies are removed after their models and providers are deleted.

The separate, optional image-update case checks two-tenant access before and
after replacing the processing image. It requires `PRAXIS_ROLLOUT_IMAGE` to name
a different, compatible Praxis image pinned with `@sha256:`. Set that variable
when generating the test image's OCI image manifest as well, so disconnected
environments can mirror the selected image. Automatic manifest discovery supports
only the registry prefixes listed in `scripts/generate_image_manifest.py`. For a
private registry override, add that digest-pinned image to your mirror inventory
manually and verify it is available in the disconnected cluster.
The tests restore the original Deployment settings and wait for the restored
deployments afterward.

## Workbench image survival (N-1)

Run the workbench image survival suite separately from controller upgrade tests:

```bash
# Pre-upgrade on the source cluster
uv run pytest --pre-upgrade tests/workbenches/notebook_images/upgrade/

# Post-upgrade on the upgraded cluster
uv run pytest --post-upgrade tests/workbenches/notebook_images/upgrade/

# Target a single IDE
uv run pytest --post-upgrade tests/workbenches/notebook_images/upgrade/test_upgrade_jupyterlab.py

# Target Jupyter workbenches with Elyra
uv run pytest tests/workbenches/notebook_images/upgrade/test_upgrade_jupyter_elyra.py
```

Override ImageStream tag selection when needed:

```bash
uv run pytest --pre-upgrade tests/workbenches/notebook_images/upgrade/ --tc workbench_image_tag:3.4
uv run pytest --pre-upgrade tests/workbenches/notebook_images/upgrade/ --tc workbench_upgrade_track:eus
```

See [tests/workbenches/notebook_images/README.md](../tests/workbenches/notebook_images/README.md) for coverage details.
