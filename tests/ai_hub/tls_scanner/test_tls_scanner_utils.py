"""Cluster-free unit tests for the tls-scanner bash wrapper and verdict object.

These tests need no cluster: beyond running in the normal marker-selected
cluster runs, they can be executed without a cluster via

    uv run python tests/ai_hub/tls_scanner/run_unit_tests.py

(the repo's session hooks in ``tests/conftest.py`` and
``tests/ai_hub/conftest.py`` connect to the cluster before any test under
``tests/`` runs — a repo-wide property of the conftest hierarchy, so the
runner invokes the test classes directly, expanding parametrize cases and
supplying tmp_path).
"""

import os
import re
import shlex
import stat
import subprocess

import pytest

from tests.ai_hub.tls_scanner import constants
from tests.ai_hub.tls_scanner.constants import (
    SCANNER_BINARY,
    SCANNER_DEFAULT_JOBS,
    SCANNER_NAMESPACE_NAME,
    SCANNER_POD_NAME,
)
from tests.ai_hub.tls_scanner.utils import (
    ScannerRun,
    _parse_env_namespaces,
    build_scanner_command,
    choose_scan_namespaces,
)

pytestmark = [pytest.mark.tier1, pytest.mark.tls]


class TestResultsFilePaths:
    """The full-path constants must match what the bash wrapper writes."""

    @pytest.mark.parametrize(
        "file_constant, name_constant",
        [
            (constants.RESULTS_JSON_FILE, constants.RESULTS_JSON_FILE_NAME),
            (constants.RESULTS_JUNIT_FILE, constants.RESULTS_JUNIT_FILE_NAME),
            (constants.RESULTS_SCAN_DONE_FILE, constants.RESULTS_SCAN_DONE_FILE_NAME),
        ],
        ids=["json", "junit", "scan-done"],
    )
    def test_full_path_constants_match_names(self, file_constant: str, name_constant: str):
        assert file_constant == os.path.join(constants.RESULTS_DIR, name_constant)

    def test_wrapper_writes_to_full_path_constants(self):
        script = _script(build_kwargs={"namespaces": ["ns1"]})
        assert f"--json-file {constants.RESULTS_JSON_FILE}" in script
        assert f"--junit-file {constants.RESULTS_JUNIT_FILE}" in script
        assert f"touch {constants.RESULTS_SCAN_DONE_FILE}" in script


def _script(build_kwargs: dict) -> str:
    (
        _,
        (script,),
    ) = build_scanner_command(**build_kwargs)
    return script


def _write_stub(path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


class TestBuildScannerCommand:
    def test_wrapper_runs_scanner_with_all_pods_and_namespace_filter(self):
        script = _script(build_kwargs={"namespaces": ["ns1", "ns2"]})
        assert f"{SCANNER_BINARY} -j {SCANNER_DEFAULT_JOBS} --all-pods --namespace-filter ns1,ns2" in script

    @pytest.mark.parametrize("pqc_check", [True, False], ids=["pqc-on", "pqc-off"])
    def test_pqc_check_flag(self, pqc_check: bool):
        assert ("--pqc-check" in _script(build_kwargs={"namespaces": ["ns1"], "pqc_check": pqc_check})) is pqc_check

    def test_empty_namespaces_scans_cluster_wide(self):
        script = _script(build_kwargs={"namespaces": []})
        assert "--namespace-filter" not in script
        assert "--all-pods" in script

    def test_non_default_jobs(self):
        assert "-j 8" in _script(build_kwargs={"namespaces": ["ns1"], "jobs": 8})

    def test_namespace_filter_is_shell_quoted(self):
        malicious = "ns1; rm -rf /results"
        script = _script(build_kwargs={"namespaces": [malicious]})
        assert shlex.quote(malicious) in script

    @pytest.mark.parametrize("code", [0, 3], ids=["pass", "findings"])
    def test_wrapper_executes_scanner_and_propagates_exit_code(self, tmp_path, code):
        results_dir = tmp_path / "results"
        stub = tmp_path / "bin" / "tls-scanner"
        _write_stub(path=stub, body=f"#!/bin/bash\necho scanning\nexit {code}\n")
        script = _script(
            build_kwargs={
                "namespaces": ["ns1"],
                "results_dir": str(results_dir),
                "scanner_binary": str(stub),
                "post_scan_keepalive": 0,
            }
        )
        completed = subprocess.run(["/bin/bash", "-c", script], timeout=30, check=False)
        assert completed.returncode == code
        assert (results_dir / "scan.done").exists()
        assert (results_dir / "output.log").read_text() == "scanning\n"

    def test_injected_namespace_reaches_scanner_as_single_argument(self, tmp_path):
        results_dir = tmp_path / "results"
        # Spaced paths: the stub redirect must survive a temporary base that
        # contains spaces.
        args_file = tmp_path / "args file"
        stub = tmp_path / "bin space" / "tls-scanner"
        _write_stub(path=stub, body=f"#!/bin/bash\nprintf '%s\\n' \"$@\" > {shlex.quote(str(args_file))}\nexit 0\n")
        pwn_marker = tmp_path / "pwned"
        malicious = f"ns1; touch {pwn_marker}"
        script = _script(
            build_kwargs={
                "namespaces": [malicious],
                "results_dir": str(results_dir),
                "scanner_binary": str(stub),
                "post_scan_keepalive": 0,
            }
        )
        completed = subprocess.run(["/bin/bash", "-c", script], timeout=30, check=False)
        assert completed.returncode == 0
        assert not pwn_marker.exists()
        assert malicious in args_file.read_text()

    def test_paths_with_spaces_are_shell_quoted(self, tmp_path):
        results_dir = tmp_path / "re sults"
        stub = tmp_path / "bin space" / "tls-scanner"
        _write_stub(path=stub, body="#!/bin/bash\nexit 0\n")
        script = _script(
            build_kwargs={
                "namespaces": ["ns1"],
                "results_dir": str(results_dir),
                "scanner_binary": str(stub),
                "post_scan_keepalive": 0,
            }
        )
        completed = subprocess.run(["/bin/bash", "-c", script], timeout=30, check=False)
        assert completed.returncode == 0
        assert (results_dir / "scan.done").exists()


class TestParseEnvNamespaces:
    def test_comma_separated_namespaces(self):
        assert _parse_env_namespaces("ns1,ns2") == ["ns1", "ns2"]

    def test_whitespace_and_empty_entries_are_dropped(self):
        assert _parse_env_namespaces(" ns1 , , ,ns2 ,, ") == ["ns1", "ns2"]

    def test_unset_or_empty_value_returns_no_namespaces(self):
        assert _parse_env_namespaces(None) == []
        assert _parse_env_namespaces("") == []
        assert _parse_env_namespaces(" , , ") == []


class TestChooseScanNamespaces:
    def test_env_namespaces_take_precedence_over_derived(self):
        assert choose_scan_namespaces(env_namespaces=["a", "b"], derived=["c"]) == ["a", "b"]

    def test_empty_env_falls_back_to_derived(self):
        assert choose_scan_namespaces(env_namespaces=[], derived=["c", "d"]) == ["c", "d"]

    def test_namespaces_are_deduplicated_in_order(self):
        deduped = choose_scan_namespaces(env_namespaces=[], derived=["a", "b", "a", "c", "b"])
        assert deduped == ["a", "b", "c"]


class TestKubernetesResourceNames:
    """The scanner namespace, pod, and binding names must be valid Kubernetes resources."""

    @pytest.mark.parametrize(
        "name",
        [SCANNER_NAMESPACE_NAME, SCANNER_POD_NAME, f"{SCANNER_NAMESPACE_NAME}-{SCANNER_POD_NAME}-cluster-admin"],
        ids=["namespace", "pod", "cluster-role-binding"],
    )
    def test_dns_1123_name(self, name: str):
        assert re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?", name) and len(name) <= 63, (
            f"not a valid DNS-1123 name: {name}"
        )


class TestScannerRunAssertCompliant:
    def test_non_compliant_scan_fails_with_all_artifacts(self):
        junit = "<testsuite><testcase classname='tls' name='target 10.0.0.1:443'><failure/></testcase></testsuite>"
        with pytest.raises(AssertionError) as exc_info:
            ScannerRun(
                exit_code=1,
                logs="stdout line",
                results='{"hosts": [{"findings": "target 10.0.0.1:443 non-compliant"}]}',
                junit=junit,
            ).assert_compliant()
        assert "exit code: 1" in str(exc_info.value)
        assert "stdout line" in str(exc_info.value)
        assert "target 10.0.0.1:443 non-compliant" in str(exc_info.value)
        assert "<testsuite>" in str(exc_info.value)

    def test_long_values_are_truncated_in_failure_message(self):
        with pytest.raises(AssertionError) as exc_info:
            ScannerRun(exit_code=1, logs="x" * 6000, results="y" * 6000, junit="z" * 6000).assert_compliant()
        message = str(exc_info.value)
        assert "x" * 6000 not in message
        assert "y" * 6000 not in message
        assert "z" * 6000 not in message

    def test_compliant_by_default_without_artifacts(self):
        ScannerRun(exit_code=0).assert_compliant()

    def test_empty_artifacts_failure_still_names_exit_code(self):
        with pytest.raises(AssertionError) as exc_info:
            ScannerRun(exit_code=1, logs="", results="").assert_compliant()
        assert "exit code: 1" in str(exc_info.value)
