import shlex
import time
from collections.abc import Generator

import pytest
from kubernetes.dynamic import DynamicClient
from ocp_resources.cluster_role_binding import ClusterRoleBinding
from ocp_resources.namespace import Namespace
from pyhelper_utils.shell import run_command
from timeout_sampler import TimeoutSampler

from tests.ai_hub.tls_scanner import utils
from tests.ai_hub.tls_scanner.constants import (
    PQC_CHECK,
    RBAC_PROPAGATION_WAIT,
    RESULTS_DIR,
    RESULTS_JSON_FILE,
    RESULTS_JUNIT_FILE,
    RESULTS_VOLUME_NAME,
    SCANNER_CONTAINER_NAME,
    SCANNER_FINAL_TERMINAL_STATE_TIMEOUT,
    SCANNER_NAMESPACE_NAME,
    SCANNER_POD_NAME,
    SCANNER_TERMINAL_STATE_TIMEOUT,
    TLS_SCANNER_IMAGE,
)
from tests.ai_hub.tls_scanner.utils import LOGGER, ScannerRun
from utilities.resources.pod import Pod as ScannerPod


@pytest.fixture(scope="module")
def tls_scan_namespaces(admin_client: DynamicClient) -> list[str]:
    """Namespaces targeted by the TLS scanner."""
    namespaces = utils.scan_namespaces(client=admin_client)
    LOGGER.info(f"TLS scan target namespaces: {namespaces}")
    return namespaces


@pytest.fixture(scope="module")
def tls_scanner_namespace(admin_client: DynamicClient) -> Generator[Namespace]:
    """Dedicated namespace the scanner pod runs in; removed on teardown."""
    # Shared clusters retain scanner resources from crashed prior runs; pods
    # are immutable, so remove a leftover namespace before recreating it.
    run_command(
        command=shlex.split(
            f"oc delete namespace {SCANNER_NAMESPACE_NAME} --ignore-not-found --wait=true --timeout=120s"
        ),
        verify_stderr=False,
    )
    with Namespace(client=admin_client, name=SCANNER_NAMESPACE_NAME) as namespace:
        namespace.wait_for_status(status=Namespace.Status.ACTIVE, timeout=120)
        yield namespace


@pytest.fixture(scope="module")
def tls_scanner_cluster_role_binding(
    admin_client: DynamicClient, tls_scanner_namespace: Namespace
) -> Generator[ClusterRoleBinding]:
    """
    Grant cluster-admin to the scanner namespace default service account.

    The scanner discovers pods and their endpoints cluster-wide, which requires
    the same access the openshift/release step grants.
    """
    # The binding is cluster-scoped: it outlives the namespace teardown above
    # on crashed runs, so remove a leftover with the same deterministic name.
    binding_name = f"{SCANNER_NAMESPACE_NAME}-{SCANNER_POD_NAME}-cluster-admin"
    run_command(
        command=shlex.split(
            f"oc delete clusterrolebinding {binding_name} --ignore-not-found --wait=true --timeout=120s"
        ),
        verify_stderr=False,
    )
    with ClusterRoleBinding(
        client=admin_client,
        name=binding_name,
        cluster_role="cluster-admin",
        subjects=[
            {
                "kind": "ServiceAccount",
                "name": "default",
                "namespace": tls_scanner_namespace.name,
            }
        ],
        label={"app": SCANNER_POD_NAME},
    ) as cluster_role_binding:
        # The binding must exist, and RBAC changes propagate asynchronously —
        # the reference step waits 10 seconds before starting the scanner.
        samples = TimeoutSampler(
            wait_timeout=60,
            sleep=5,
            func=lambda: cluster_role_binding.exists,
        )
        for binding_exists in samples:
            if binding_exists:
                break
        time.sleep(RBAC_PROPAGATION_WAIT)
        yield cluster_role_binding


@pytest.fixture(scope="module")
def tls_scanner_run(
    admin_client: DynamicClient,
    tls_scan_namespaces: list[str],
    tls_scanner_namespace: Namespace,
    tls_scanner_cluster_role_binding: ClusterRoleBinding,
) -> Generator[ScannerRun]:
    """Run the TLS scanner against the AI Hub namespaces and collect its verdict."""
    command, args = utils.build_scanner_command(namespaces=tls_scan_namespaces, pqc_check=PQC_CHECK)

    with ScannerPod(
        client=admin_client,
        name=SCANNER_POD_NAME,
        namespace=tls_scanner_namespace.name,
        containers=[
            {
                "name": SCANNER_CONTAINER_NAME,
                "image": TLS_SCANNER_IMAGE,
                "command": command,
                "args": args,
                "securityContext": {
                    "allowPrivilegeEscalation": False,
                    "runAsNonRoot": True,
                    "runAsUser": 65532,
                    "capabilities": {"drop": ["ALL"]},
                    "seccompProfile": {"type": "RuntimeDefault"},
                },
                "resources": {
                    "requests": {"cpu": "500m", "memory": "512Mi"},
                    "limits": {"cpu": "4", "memory": "4Gi"},
                },
                "volumeMounts": [
                    {
                        "name": RESULTS_VOLUME_NAME,
                        "mountPath": RESULTS_DIR,
                    }
                ],
            }
        ],
        restart_policy="Never",
        volumes=[
            {
                "name": RESULTS_VOLUME_NAME,
                "emptyDir": {},
            }
        ],
        label={"app": SCANNER_POD_NAME},
    ) as pod:
        try:
            scan_done = utils.wait_for_scan_completion(pod=pod, timeout=SCANNER_TERMINAL_STATE_TIMEOUT)
        except Exception:
            # The pod context tears the pod down on the way out; save the
            # scanner diagnostics before they disappear with it and re-raise
            # the original wait error.
            try:
                LOGGER.warning(f"Scanner wait failed; available pod logs:\n{pod.log(container=SCANNER_CONTAINER_NAME)}")
            except Exception as exc:  # noqa: BLE001 - log read is best effort for diagnostics
                LOGGER.warning(f"Could not read scanner logs on wait failure: {exc}")
            raise

        # Copy artifacts out while the pod is still in its keepalive window.
        results = utils.pod_results_file(pod=pod, path=RESULTS_JSON_FILE) if scan_done else ""
        junit = utils.pod_results_file(pod=pod, path=RESULTS_JUNIT_FILE) if scan_done else ""

        terminal_phase = utils.wait_for_terminal_state(pod=pod, timeout=SCANNER_FINAL_TERMINAL_STATE_TIMEOUT)
        LOGGER.info(f"TLS scanner pod terminal phase: {terminal_phase}")

        try:
            logs = pod.log(container=SCANNER_CONTAINER_NAME)
        except Exception as exc:  # noqa: BLE001 - log read is best effort for diagnostics
            LOGGER.warning(f"Could not read scanner logs: {exc}")
            logs = ""

        exit_code = utils.scanner_exit_code(pod=pod)
        if exit_code != 0:
            # No artifact directory convention exists for suites here; log the
            # full JUnit results so per-target findings survive in test output.
            # A non-zero exit means findings or a crash (e.g. panic, OOM).
            LOGGER.warning(f"tls-scanner exited non-zero (exit code {exit_code}); JUnit results:\n{junit}")

        yield ScannerRun(
            exit_code=exit_code,
            logs=logs,
            results=results,
            junit=junit,
        )
