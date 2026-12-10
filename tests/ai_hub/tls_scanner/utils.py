import os
import shlex
from collections.abc import Sequence
from dataclasses import dataclass

import structlog
from kubernetes.client import ApiException
from kubernetes.dynamic import DynamicClient
from pytest_testconfig import config as py_config
from timeout_sampler import TimeoutExpiredError, TimeoutSampler
from websocket import WebSocketConnectionClosedException

from tests.ai_hub.tls_scanner.constants import (
    RESULTS_CSV_FILE_NAME,
    RESULTS_DIR,
    RESULTS_JSON_FILE_NAME,
    RESULTS_JUNIT_FILE_NAME,
    RESULTS_LOG_FILE_NAME,
    RESULTS_OUTPUT_LOG_FILE_NAME,
    RESULTS_SCAN_DONE_FILE,
    RESULTS_SCAN_DONE_FILE_NAME,
    SCANNER_BINARY,
    SCANNER_CONTAINER_NAME,
    SCANNER_DEFAULT_JOBS,
    SCANNER_FATAL_WAITING_REASONS,
    SCANNER_POST_SCAN_KEEPALIVE,
)
from utilities.infra import get_dsci_applications_namespace
from utilities.resources.pod import Pod as ScannerPod

LOGGER = structlog.get_logger(name=__name__)

TLS_SCAN_NAMESPACES_ENV = "TLS_SCAN_NAMESPACES"


@dataclass
class ScannerRun:
    """Result of a single tls-scanner pod run."""

    exit_code: int
    logs: str = ""
    results: str = ""
    junit: str = ""

    def assert_compliant(self) -> None:
        """
        Fail when the scanner exited non-zero.

        A non-zero exit means TLS findings were detected or the scanner
        crashed; the pod logs, results.json and JUnit excerpts (each
        truncated) distinguish the two and point at offending pods/ports.
        """
        assert self.exit_code == 0, (
            f"tls-scanner exited non-zero — TLS/PQC findings or scanner crash (exit code: {self.exit_code}).\n"
            f"Scanner logs tail:\n{self.logs[-5000:]}\n"
            f"Results.json tail:\n{self.results[-5000:]}\n"
            f"JUnit tail:\n{self.junit[-5000:]}"
        )


def _parse_env_namespaces(value: str | None) -> list[str]:
    """
    Parse the TLS_SCAN_NAMESPACES environment variable value.

    Args:
        value: Raw environment variable value or None when unset.

    Returns:
        Stripped, non-empty namespace names. An empty result means the
        variable was unset or had no usable entry.
    """
    if not value:
        return []
    return [namespace.strip() for namespace in value.split(",") if namespace.strip()]


def choose_scan_namespaces(env_namespaces: list[str], derived: list[str]) -> list[str]:
    """
    Decide which namespaces the scanner targets.

    Args:
        env_namespaces: Namespaces parsed from TLS_SCAN_NAMESPACES. Empty
            means the variable was unset or held no usable entry.
        derived: Namespaces derived from the cluster under test.

    Returns:
        The selected namespaces, de-duplicated in first-seen order.
    """
    return list(dict.fromkeys(env_namespaces or derived))


def scan_namespaces(client: DynamicClient) -> list[str]:
    """
    Resolve the namespaces the scanner targets.

    The TLS_SCAN_NAMESPACES environment variable takes precedence; by default
    the AI Hub namespaces (DSCI applications and Model Registry) are derived
    from the cluster under test.

    Args:
        client: DynamicClient for the cluster under test.

    Returns:
        A de-duplicated list of namespace names.
    """
    env_namespaces = _parse_env_namespaces(value=os.getenv(TLS_SCAN_NAMESPACES_ENV))
    if env_namespaces:
        # Skip the cluster derivation entirely: the env override must not
        # depend on DSCI resources being present; it is still de-duplicated.
        return choose_scan_namespaces(env_namespaces=env_namespaces, derived=[])
    return choose_scan_namespaces(
        env_namespaces=[],
        derived=[
            get_dsci_applications_namespace(client=client),
            py_config["model_registry_namespace"],
        ],
    )


def build_scanner_command(
    namespaces: Sequence[str],
    pqc_check: bool = True,
    jobs: int = SCANNER_DEFAULT_JOBS,
    results_dir: str = RESULTS_DIR,
    scanner_binary: str = SCANNER_BINARY,
    post_scan_keepalive: int = SCANNER_POST_SCAN_KEEPALIVE,
) -> tuple[list[str], list[str]]:
    """
    Build the tls-scanner container command and arguments.

    Mirrors the tls-scanner-run step: scan all pods, optionally restricted to
    the given namespaces, with PQC readiness checks and result files written
    under the container results dir. The wrapper preserves the scanner's exit
    code through the tee pipeline (PIPESTATUS), marks completion via a
    scan.done file, and keeps the pod alive after the scan so the results
    files can be read before the pod terminates.

    Args:
        namespaces: Namespaces to scan. Empty sequence scans the whole cluster.
        pqc_check: Enable post-quantum cryptography readiness checks.
        jobs: Number of concurrent scan jobs.
        results_dir: Directory for the scanner result files inside the
            container (injectable so tests can run the wrapper locally).
        scanner_binary: tls-scanner binary path (injectable for testing).
        post_scan_keepalive: Seconds the pod stays alive after the scan for
            artifact collection.

    Returns:
        A tuple of the container command and its arguments.
    """
    scanner_args = ["--all-pods"]

    # An empty namespace filter equals no filter in the scanner; omit it.
    if namespaces:
        # The value lands in a /bin/bash -c script; quote so that a hostile
        # namespace name cannot inject shell commands.
        scanner_args.extend(["--namespace-filter", shlex.quote(",".join(namespaces))])

    if pqc_check:
        scanner_args.append("--pqc-check")

    scanner_args.extend([
        "--json-file",
        shlex.quote(os.path.join(results_dir, RESULTS_JSON_FILE_NAME)),
        "--csv-file",
        shlex.quote(os.path.join(results_dir, RESULTS_CSV_FILE_NAME)),
        "--junit-file",
        shlex.quote(os.path.join(results_dir, RESULTS_JUNIT_FILE_NAME)),
        "--log-file",
        shlex.quote(os.path.join(results_dir, RESULTS_LOG_FILE_NAME)),
    ])

    # Every interpolated path is quoted: injectable test paths may contain
    # spaces, which would otherwise split into separate shell words.
    scanner_invocation = " ".join([shlex.quote(scanner_binary), "-j", str(jobs), *scanner_args])
    script = (
        f"mkdir -p {shlex.quote(results_dir)} && "
        f"{scanner_invocation} 2>&1 | tee {shlex.quote(os.path.join(results_dir, RESULTS_OUTPUT_LOG_FILE_NAME))}; "
        f"code=${{PIPESTATUS[0]}}; "
        f"touch {shlex.quote(os.path.join(results_dir, RESULTS_SCAN_DONE_FILE_NAME))}; "
        f"sleep {post_scan_keepalive}; "
        f"exit ${{code}}"
    )
    return ["/bin/bash", "-c"], [script]


def pod_snapshot(pod: ScannerPod) -> tuple[str, str]:
    """
    Return the pod phase and the scanner container waiting reason.

    Reads the pod status once, so every loop iteration below observes a
    single consistent snapshot (mirroring one API read per poll cycle).
    """
    status = pod.instance.status
    waiting_reason = ""
    for container_status in status.containerStatuses or []:
        if container_status.name == SCANNER_CONTAINER_NAME and container_status.state.waiting:
            waiting_reason = container_status.state.waiting.reason
            break
    return status.phase, waiting_reason


def wait_for_scan_completion(pod: ScannerPod, timeout: tuple[int, int]) -> bool:
    """
    Wait until the scan is finished (scan.done written) or the pod is terminal.

    Args:
        pod: The scanner pod resource.
        timeout: (total seconds, sleep seconds) sampler configuration.

    Returns:
        True when the scan.done marker was seen; False when the pod reached a
        terminal state before the marker (keepalive window expired or crash).

    Raises:
        AssertionError: The pod hit a fatal waiting reason, or stayed
            non-terminal past the timeout.
    """

    def _scan_done(phase: str) -> bool:
        if phase != ScannerPod.Status.RUNNING:
            return False
        try:
            return pod.execute(command=["cat", RESULTS_SCAN_DONE_FILE]).rc == 0
        except ApiException, WebSocketConnectionClosedException:
            # Container create/start transitions and stream disconnects make
            # exec fail transiently; poll again instead of aborting the wait.
            return False

    samples = TimeoutSampler(
        wait_timeout=timeout[0],
        sleep=timeout[1],
        func=lambda: pod_snapshot(pod=pod),
    )
    try:
        for phase, waiting_reason in samples:
            assert waiting_reason not in SCANNER_FATAL_WAITING_REASONS, (
                f"tls-scanner container cannot start (waiting reason: {waiting_reason})"
            )
            if _scan_done(phase=phase):
                return True
            if phase in (ScannerPod.Status.SUCCEEDED, ScannerPod.Status.FAILED):
                return False
    except TimeoutExpiredError:
        pass
    raise AssertionError(f"tls-scanner scan did not finish within {timeout[0]} seconds")


def wait_for_terminal_state(pod: ScannerPod, timeout: tuple[int, int]) -> str:
    """
    Wait until the scanner pod reaches a terminal phase.

    Args:
        pod: The scanner pod resource.
        timeout: (total seconds, sleep seconds) sampler configuration.

    Returns:
        The terminal pod phase (Succeeded or Failed).

    Raises:
        AssertionError: The pod hit a fatal waiting reason, or did not reach
            a terminal state in time.
    """
    samples = TimeoutSampler(
        wait_timeout=timeout[0],
        sleep=timeout[1],
        func=lambda: pod_snapshot(pod=pod),
    )
    try:
        for phase, waiting_reason in samples:
            assert waiting_reason not in SCANNER_FATAL_WAITING_REASONS, (
                f"tls-scanner container cannot start (waiting reason: {waiting_reason})"
            )
            if phase in (ScannerPod.Status.SUCCEEDED, ScannerPod.Status.FAILED):
                return phase
    except TimeoutExpiredError:
        pass
    raise AssertionError(f"tls-scanner pod did not reach a terminal state within {timeout[0]} seconds")


def scanner_exit_code(pod: ScannerPod) -> int:
    """Return the scanner container terminated exit code."""
    for container_status in pod.instance.status.containerStatuses or []:
        if container_status.name == SCANNER_CONTAINER_NAME:
            terminated = container_status.state.terminated
            assert terminated, f"Scanner container {SCANNER_CONTAINER_NAME} has no terminated state in pod {pod.name}"
            return terminated.exitCode
    assert False, f"Scanner container {SCANNER_CONTAINER_NAME} not found in pod {pod.name} statuses"


def pod_results_file(pod: ScannerPod, path: str) -> str:
    """Read a results file from the still-running scanner pod; empty on failure."""
    try:
        result = pod.execute(command=["cat", path])
    except ApiException, WebSocketConnectionClosedException:
        # The keepalive window can expire between reads (or the stream drops
        # without a close frame); the verdict is the exit code, artifacts are
        # diagnostics.
        LOGGER.warning(f"Could not exec into scanner pod to read {path}: pod not running (keepalive expired?)")
        return ""
    if result.rc != 0:
        LOGGER.warning(f"Could not read {path} from scanner pod: {result.stderr}")
        return ""
    return result.stdout
