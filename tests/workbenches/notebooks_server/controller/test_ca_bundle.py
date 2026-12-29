import pytest
from kubernetes.dynamic import DynamicClient
from ocp_resources.config_map import ConfigMap
from ocp_resources.namespace import Namespace
from ocp_resources.notebook import Notebook
from ocp_resources.persistent_volume_claim import PersistentVolumeClaim
from ocp_resources.pod import Pod
from ocp_resources.resource import ResourceEditor
from timeout_sampler import TimeoutExpiredError, TimeoutSampler

from tests.workbenches.notebooks_server.controller.utils import (
    CA_BUNDLE_CERT_KEY,
    WORKBENCH_TRUSTED_CA_BUNDLE_NAME,
)
from utilities.constants import Timeout

NOTEBOOK_NAME = "test-ca-bundle"
NOTEBOOK_PVC_SIZE = "1Gi"
# Enough for an idle Jupyter + kube-rbac-proxy sidecar; this test only checks pod identity.
NOTEBOOK_RESOURCES: dict[str, dict[str, str]] = {
    "limits": {"cpu": "500m", "memory": "1Gi"},
    "requests": {"cpu": "100m", "memory": "512Mi"},
}
# Observe that the pod UID stays stable for this window after the CA ConfigMap patch.
UID_STABILITY_OBSERVE_SECONDS = 30
UID_STABILITY_POLL_SECONDS = 5


class TestCaBundleResilience:
    """Verify that CA bundle changes do not cause unnecessary workbench pod restarts."""

    @pytest.mark.tier1
    @pytest.mark.parametrize(
        "unprivileged_model_namespace,users_persistent_volume_claim,default_notebook,notebook_pod",
        [
            pytest.param(
                {
                    "name": NOTEBOOK_NAME,
                    "add-dashboard-label": True,
                },
                {"name": NOTEBOOK_NAME, "size": NOTEBOOK_PVC_SIZE},
                {
                    "namespace": NOTEBOOK_NAME,
                    "name": NOTEBOOK_NAME,
                    "resources": NOTEBOOK_RESOURCES,
                },
                {"timeout": Timeout.TIMEOUT_2MIN},
                id="test_ca_bundle_update_does_not_restart_pod",
            )
        ],
        indirect=True,
    )
    def test_ca_bundle_update_does_not_restart_pod(
        self,
        admin_client: DynamicClient,
        notebook_pod: Pod,
        unprivileged_model_namespace: Namespace,
        users_persistent_volume_claim: PersistentVolumeClaim,
        default_notebook: Notebook,
    ) -> None:
        """Given a notebook is running with a workbench-trusted-ca-bundle ConfigMap,
        When the CA bundle ConfigMap is modified,
        Then the notebook pod should NOT be restarted.
        """
        ca_bundle_cm = ConfigMap(
            client=admin_client,
            name=WORKBENCH_TRUSTED_CA_BUNDLE_NAME,
            namespace=unprivileged_model_namespace.name,
        )
        try:
            for cm_ready in TimeoutSampler(
                wait_timeout=Timeout.TIMEOUT_1MIN,
                sleep=UID_STABILITY_POLL_SECONDS,
                func=lambda: bool(ca_bundle_cm.exists and (ca_bundle_cm.instance.data or {}).get(CA_BUNDLE_CERT_KEY)),
            ):
                if cm_ready:
                    break
        except TimeoutExpiredError as exp:
            raise AssertionError(
                f"ConfigMap '{WORKBENCH_TRUSTED_CA_BUNDLE_NAME}' with key '{CA_BUNDLE_CERT_KEY}' "
                f"not found in '{unprivileged_model_namespace.name}' within {Timeout.TIMEOUT_1MIN}s"
            ) from exp

        pod_before = notebook_pod.instance
        ca_volume_names = {
            volume.name
            for volume in (pod_before.spec.volumes or [])
            if volume.configMap and volume.configMap.name == WORKBENCH_TRUSTED_CA_BUNDLE_NAME
        }
        notebook_container = next(
            (container for container in pod_before.spec.containers if container.name == default_notebook.name),
            None,
        )
        assert notebook_container is not None, (
            f"Notebook container '{default_notebook.name}' not found in pod '{notebook_pod.name}'"
        )
        assert any(mount.name in ca_volume_names for mount in (notebook_container.volumeMounts or [])), (
            f"Notebook container '{default_notebook.name}' in pod '{notebook_pod.name}' "
            f"does not mount ConfigMap '{WORKBENCH_TRUSTED_CA_BUNDLE_NAME}'"
        )

        pod_uid_before = pod_before.metadata.uid
        assert pod_uid_before, f"Pod '{notebook_pod.name}' has no UID"

        cm_data = ca_bundle_cm.instance.data or {}
        original_cert = cm_data.get(CA_BUNDLE_CERT_KEY, "")
        patched_cert = original_cert + "\n# test-ca-bundle-update-marker"

        with ResourceEditor(patches={ca_bundle_cm: {"data": {CA_BUNDLE_CERT_KEY: patched_cert}}}):
            observed_matching_uid = False
            try:
                for current_pod in TimeoutSampler(
                    wait_timeout=UID_STABILITY_OBSERVE_SECONDS,
                    sleep=UID_STABILITY_POLL_SECONDS,
                    func=lambda: notebook_pod.exists,
                    exceptions_dict={},  # The resource wrapper already retries transient API errors.
                ):
                    assert current_pod is not None, (
                        f"Notebook pod '{notebook_pod.name}' disappeared after the CA bundle ConfigMap update"
                    )
                    current_uid = current_pod.metadata.uid
                    assert current_uid == pod_uid_before, (
                        f"Notebook pod '{notebook_pod.name}' was replaced after the CA bundle ConfigMap update. "
                        f"Pod UID before: {pod_uid_before}, after: {current_uid}."
                    )
                    assert not current_pod.metadata.deletionTimestamp, (
                        f"Notebook pod '{notebook_pod.name}' started terminating after the CA bundle ConfigMap update"
                    )
                    observed_matching_uid = True
            except TimeoutExpiredError as exp:
                # With sampler retries disabled, only a normal expiry has no underlying error.
                if exp.last_exp is not None:
                    raise AssertionError(
                        f"Failed to read pod '{notebook_pod.name}' during the observation window"
                    ) from exp.last_exp

            assert observed_matching_uid, f"No UID was read for pod '{notebook_pod.name}' during the observation window"
