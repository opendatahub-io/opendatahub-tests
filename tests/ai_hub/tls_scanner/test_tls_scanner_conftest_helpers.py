"""Cluster-free unit tests for the tls-scanner poll/exit-code/exec helpers.

The helpers run on real clusters, but they are exercised here through the
duck-typed FakePod, so these tests need no cluster: beyond running in the
normal marker-selected cluster runs, they can be executed without a cluster
via

    uv run python tests/ai_hub/tls_scanner/run_unit_tests.py

(the repo's session hooks in ``tests/conftest.py`` and
``tests/ai_hub/conftest.py`` connect to the cluster before any test under
``tests/`` runs — a repo-wide property of the conftest hierarchy, so the
runner invokes the test classes directly, expanding parametrize cases and
supplying tmp_path).
"""

from collections import deque
from types import SimpleNamespace

import pytest
from kubernetes.client import ApiException
from pytest_testconfig import config as py_config
from websocket import WebSocketConnectionClosedException

from tests.ai_hub.tls_scanner import utils
from tests.ai_hub.tls_scanner.constants import SCANNER_CONTAINER_NAME, SCANNER_FATAL_WAITING_REASONS

pytestmark = [pytest.mark.tier1, pytest.mark.tls]

PENDING, RUNNING, SUCCEEDED, FAILED = "Pending", "Running", "Succeeded", "Failed"

# Fast sampler configuration; the helpers behave identically with real values.
TEST_TIMEOUT = (2, 0)


def _container_status(name, waiting_reason=None, exit_code=None):
    return SimpleNamespace(
        name=name,
        state=SimpleNamespace(
            waiting=(SimpleNamespace(reason=waiting_reason) if waiting_reason else None),
            terminated=(SimpleNamespace(exitCode=exit_code) if exit_code is not None else None),
        ),
    )


class FakePod:
    """
    Pod-like object covering the ocp_resources surface used by the helpers.

    Each access to ``instance`` consumes one (phase, waiting_reason) snapshot
    and the last snapshot repeats, matching the helpers' contract of exactly
    one status read per poll iteration.
    """

    def __init__(
        self,
        name="tls-scanner",
        states=((RUNNING, None),),
        container_statuses=None,
        execute_rc=0,
        execute_stdout="",
        execute_raises=None,
    ):
        self.name = name
        self._states = deque(iterable=states)
        self._last_state = None
        self._container_statuses = container_statuses
        self._execute_rc = execute_rc
        self._execute_stdout = execute_stdout
        self._execute_raises = execute_raises

    @property
    def instance(self):
        if self._states:
            self._last_state = self._states.popleft()
        phase, waiting_reason = self._last_state
        return SimpleNamespace(
            status=SimpleNamespace(
                phase=phase,
                containerStatuses=(
                    self._container_statuses
                    if self._container_statuses is not None
                    else [_container_status(SCANNER_CONTAINER_NAME, waiting_reason=waiting_reason, exit_code=0)]
                ),
            )
        )

    def execute(self, command):
        if self._execute_raises is not None:
            raise self._execute_raises
        return SimpleNamespace(rc=self._execute_rc, stdout=self._execute_stdout, stderr="")


class FlakyExecPod(FakePod):
    """Pod whose exec raises/returns the queued outcomes in order."""

    def __init__(self, outcomes, **kwargs):
        super().__init__(**kwargs)
        self._outcomes = deque(iterable=outcomes)

    def execute(self, command):
        outcome = self._outcomes.popleft()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class TestWaitForScanCompletion:
    def test_pending_then_running_scan_done_marker_returns_true(self):
        pod = FakePod(states=((PENDING, None), (RUNNING, None)), execute_rc=0)
        assert utils.wait_for_scan_completion(pod=pod, timeout=TEST_TIMEOUT) is True

    def test_terminal_before_done_marker_returns_false(self):
        # exec reports rc != 0 (scan.done not written yet) while Running, then
        # the pod exits before writing it.
        pod = FakePod(states=((RUNNING, None), (SUCCEEDED, None)), execute_rc=1)
        assert utils.wait_for_scan_completion(pod=pod, timeout=TEST_TIMEOUT) is False

    def test_exec_failure_while_container_starts_is_swallowed(self):
        pod = FlakyExecPod(
            outcomes=[ApiException(), SimpleNamespace(rc=0, stdout="", stderr="")],
            states=((RUNNING, None),),
        )
        assert utils.wait_for_scan_completion(pod=pod, timeout=TEST_TIMEOUT) is True

    def test_exec_stream_disconnect_during_polling_is_swallowed(self):
        # A stream that closes without a close frame raises the websocket
        # exception; the poll loop must retry, not abort the wait.
        pod = FlakyExecPod(
            outcomes=[WebSocketConnectionClosedException(), SimpleNamespace(rc=0, stdout="", stderr="")],
            states=((RUNNING, None),),
        )
        assert utils.wait_for_scan_completion(pod=pod, timeout=TEST_TIMEOUT) is True

    def test_timeout_waiting_for_scan_asserts(self):
        pod = FakePod(states=((PENDING, None),), execute_rc=1)
        with pytest.raises(AssertionError, match="did not finish"):
            utils.wait_for_scan_completion(pod=pod, timeout=TEST_TIMEOUT)

    def test_benign_waiting_reason_does_not_fail_scan(self):
        pod = FakePod(
            states=((PENDING, "ContainerCreating"), (RUNNING, None), (RUNNING, None)),
            execute_rc=1,
        )
        # Eventually times out: benign waiting reasons must not raise.
        with pytest.raises(AssertionError, match="did not finish"):
            utils.wait_for_scan_completion(pod=pod, timeout=TEST_TIMEOUT)

    @pytest.mark.parametrize(
        "waiting_reason",
        SCANNER_FATAL_WAITING_REASONS,
        ids=list(SCANNER_FATAL_WAITING_REASONS),
    )
    def test_fatal_waiting_reason_fails_fast(self, waiting_reason: str):
        pod = FakePod(
            states=((PENDING, None), (PENDING, waiting_reason)),
            execute_rc=1,
        )
        with pytest.raises(AssertionError, match=waiting_reason):
            # The fake is duck-typed on purpose: it mimics the ocp_resources
            # surface the helpers read, without a cluster.
            utils.wait_for_scan_completion(pod=pod, timeout=TEST_TIMEOUT)  # type: ignore[arg-type]


class TestWaitForTerminalState:
    def test_returns_terminal_phase(self):
        pod = FakePod(states=((RUNNING, None), (SUCCEEDED, None)))
        assert utils.wait_for_terminal_state(pod=pod, timeout=TEST_TIMEOUT) == SUCCEEDED

    def test_failed_phase_is_terminal(self):
        pod = FakePod(states=((RUNNING, None), (FAILED, None)))
        assert utils.wait_for_terminal_state(pod=pod, timeout=TEST_TIMEOUT) == FAILED

    def test_timeout_asserts(self):
        with pytest.raises(AssertionError, match="terminal state"):
            utils.wait_for_terminal_state(pod=FakePod(states=((RUNNING, None),)), timeout=TEST_TIMEOUT)

    def test_fatal_waiting_reason_fails_fast(self):
        pod = FakePod(states=((RUNNING, None), (RUNNING, "ImagePullBackOff")))
        with pytest.raises(AssertionError, match="ImagePullBackOff"):
            utils.wait_for_terminal_state(pod=pod, timeout=TEST_TIMEOUT)


class TestScannerExitCode:
    def test_returns_scanner_container_exit_code(self):
        statuses = [
            _container_status("other", exit_code=9),
            _container_status(SCANNER_CONTAINER_NAME, exit_code=3),
        ]
        assert utils.scanner_exit_code(pod=FakePod(container_statuses=statuses)) == 3

    def test_missing_terminated_state_asserts(self):
        statuses = [_container_status(SCANNER_CONTAINER_NAME)]
        with pytest.raises(AssertionError, match="terminated state"):
            utils.scanner_exit_code(pod=FakePod(container_statuses=statuses))

    def test_missing_scanner_container_asserts(self):
        with pytest.raises(AssertionError, match="not found"):
            utils.scanner_exit_code(pod=FakePod(container_statuses=[_container_status("other", exit_code=0)]))

    def test_missing_container_statuses_asserts(self):
        with pytest.raises(AssertionError, match="not found"):
            utils.scanner_exit_code(pod=FakePod(container_statuses=[]))


class TestPodResultsFile:
    def test_returns_stdout_on_success(self):
        pod = FakePod(execute_rc=0, execute_stdout='{"hosts": []}')
        assert utils.pod_results_file(pod=pod, path="/results/results.json") == '{"hosts": []}'

    def test_failed_read_returns_empty(self):
        pod = FakePod(execute_rc=1)
        assert utils.pod_results_file(pod=pod, path="/results/missing") == ""

    def test_exec_api_error_returns_empty(self):
        pod = FakePod(execute_raises=ApiException())
        assert utils.pod_results_file(pod=pod, path="/results/results.json") == ""

    def test_exec_stream_disconnect_returns_empty(self):
        pod = FakePod(execute_raises=WebSocketConnectionClosedException())
        assert utils.pod_results_file(pod=pod, path="/results/results.json") == ""


class TestScanNamespacesWiring:
    """The scan namespace resolution through the real code path."""

    def test_env_namespaces_take_precedence(self):
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setenv(name=utils.TLS_SCAN_NAMESPACES_ENV, value="ns-a, ns-b")
            assert utils.scan_namespaces(client=None) == ["ns-a", "ns-b"]

    def test_env_namespaces_are_deduplicated(self):
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setenv(name=utils.TLS_SCAN_NAMESPACES_ENV, value="ns-a, ns-a, ns-b")
            assert utils.scan_namespaces(client=None) == ["ns-a", "ns-b"]

    def test_derived_namespaces_used_when_env_unset(self):
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.delenv(name=utils.TLS_SCAN_NAMESPACES_ENV, raising=False)
            monkeypatch.setattr(
                name="get_dsci_applications_namespace",
                target=utils,
                value=lambda client: "dsci-ns",
            )
            monkeypatch.setitem(dic=py_config, name="model_registry_namespace", value="mr-ns")
            assert utils.scan_namespaces(client=None) == ["dsci-ns", "mr-ns"]

    def test_derived_namespaces_are_deduplicated(self):
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.delenv(name=utils.TLS_SCAN_NAMESPACES_ENV, raising=False)
            monkeypatch.setattr(
                name="get_dsci_applications_namespace",
                target=utils,
                value=lambda client: "same-ns",
            )
            monkeypatch.setitem(dic=py_config, name="model_registry_namespace", value="same-ns")
            assert utils.scan_namespaces(client=None) == ["same-ns"]
