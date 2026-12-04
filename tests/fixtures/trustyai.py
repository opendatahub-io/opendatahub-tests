from datetime import datetime, timezone
from typing import Generator

import pytest
from kubernetes.dynamic import DynamicClient
from ocp_resources.data_science_cluster import DataScienceCluster
from ocp_resources.deployment import Deployment
from ocp_resources.resource import ResourceEditor
from pytest_testconfig import py_config

from utilities.constants import TRUSTYAI_SERVICE_NAME
from utilities.infra import get_data_science_cluster

TRUSTYAI_OPERATOR_RESTART_ANNOTATION = "trustyai.opendatahub.io/restartedAt"


def restart_trustyai_operator(trustyai_operator_deployment: Deployment) -> None:
    """Force a rolling restart without scaling the Deployment to zero.

    Scaling to 0 races with the platform TrustyAI reconciler: MergeDeployments
    preserves live replicas when opendatahub.io/managed is unset, so a
    force-owned SSA apply can permanently lock Managed TrustyAI at replicas:0.
    """
    restarted_at = datetime.now(tz=timezone.utc).strftime(format="%Y-%m-%dT%H:%M:%SZ")
    template_meta = trustyai_operator_deployment.instance.spec.template.metadata
    annotations = dict(getattr(template_meta, "annotations", None) or {})
    annotations[TRUSTYAI_OPERATOR_RESTART_ANNOTATION] = restarted_at
    ResourceEditor(
        patches={
            trustyai_operator_deployment: {
                "spec": {
                    "template": {
                        "metadata": {
                            "annotations": annotations,
                        }
                    }
                }
            }
        }
    ).update()


@pytest.fixture(scope="class")
def trustyai_operator_deployment(admin_client: DynamicClient) -> Deployment:
    return Deployment(
        client=admin_client,
        name=f"{TRUSTYAI_SERVICE_NAME}-operator-controller-manager",
        namespace=py_config["applications_namespace"],
        ensure_exists=True,
    )


@pytest.fixture(scope="class")
def patched_dsc_lmeval_allow_all(
    admin_client, trustyai_operator_deployment: Deployment
) -> Generator[DataScienceCluster, None, None]:
    """Enable LMEval PermitOnline and PermitCodeExecution flags in the Datascience cluster."""
    dsc = get_data_science_cluster(client=admin_client)
    with ResourceEditor(
        patches={
            dsc: {
                "spec": {
                    "components": {
                        "trustyai": {
                            "eval": {
                                "lmeval": {
                                    "permitCodeExecution": "allow",
                                    "permitOnline": "allow",
                                }
                            }
                        }
                    }
                }
            }
        }
    ):
        # Restart via pod-template annotation so the operator reloads DSC
        # flags. Do not scale to 0: platform MergeDeployments preserves live
        # replicas when opendatahub.io/managed is unset, and a race with the
        # TrustyAI reconciler can force-own replicas:0 leaving Managed TrustyAI
        # permanently NotReady.
        restart_trustyai_operator(
            trustyai_operator_deployment=trustyai_operator_deployment,
        )
        trustyai_operator_deployment.wait_for_replicas()
        yield dsc
