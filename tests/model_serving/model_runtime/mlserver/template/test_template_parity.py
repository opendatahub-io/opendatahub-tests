"""CSR/template parity validation for MLServer ServingRuntime pairs.

Validates that the CSR variants and OpenShift Template variants of the
MLServer ServingRuntime remain in sync: equal env lists and equal probe
configurations (startup, readiness, liveness — endpoint paths, timings,
and exec commands). A drift between a pair surfaces only at runtime on
one platform, so this test catches it at CI time instead.

Backs RHAI-60150. Follow-up from the PR #1026 review.
"""

from __future__ import annotations

import pytest
import requests
import structlog
import yaml

LOGGER = structlog.get_logger(name=__name__)

ODHMC_RAW_BASE = "https://raw.githubusercontent.com/opendatahub-io/odh-model-controller/incubating/config/runtimes"

TEMPLATE_PAIRS = [
    ("csr-kserve-mlserver.yaml", "mlserver-template.yaml"),
    ("csr-kserve-mlserver-cuda.yaml", "mlserver-cuda-template.yaml"),
]

REQUEST_TIMEOUT = 30


def _fetch_template(filename: str) -> dict:
    """Fetch a ServingRuntime template YAML from the odh-model-controller repo."""
    url = f"{ODHMC_RAW_BASE}/{filename}"
    response = requests.get(url, timeout=REQUEST_TIMEOUT)
    assert response.status_code == 200, f"Failed to fetch {filename}: HTTP {response.status_code}"
    parsed = yaml.safe_load(response.text)
    assert isinstance(parsed, dict), f"{filename} did not parse as a YAML dict"
    return parsed


def _extract_container_spec(template: dict, *, is_openshift_template: bool) -> dict:
    """Extract the kserve-container spec from either template format."""
    if is_openshift_template:
        objects = template.get("objects", [])
        assert objects, "OpenShift Template has no objects"
        spec = objects[0].get("spec", {})
    else:
        spec = template.get("spec", {})
    containers = spec.get("containers", [])
    assert containers, "No containers found in spec"
    for container in containers:
        if container.get("name") == "kserve-container":
            return container
    return containers[0]


def _normalize_env(env_list: list) -> list[tuple[str, str, object]]:
    """Normalize an env var list to sorted (name, value, valueFrom) tuples.

    Keeps valueFrom so different secret/configMap sources are not hidden.
    """
    return sorted((item["name"], str(item.get("value", "")), item.get("valueFrom")) for item in env_list)


def _extract_probe(container: dict, probe_name: str) -> dict:
    """Extract a normalized probe config from a container spec."""
    probe = container.get(probe_name)
    if probe is None:
        return {}
    # Compare the full probe mapping — no whitelist so successThreshold etc. cannot be silently dropped.
    return dict(probe)


@pytest.mark.tier1
@pytest.mark.skip_on_disconnected
class TestTemplateParity:
    """CSR/template parity validation for MLServer ServingRuntime pairs."""

    @pytest.mark.parametrize("csr_file,template_file", TEMPLATE_PAIRS, ids=["mlserver", "mlserver-cuda"])
    def test_env_list_parity(self, csr_file: str, template_file: str) -> None:
        """Given the CSR and template variants, when env lists are compared,
        then they must be identical within each pair."""
        csr_yaml = _fetch_template(filename=csr_file)
        template_yaml = _fetch_template(filename=template_file)
        csr_container = _extract_container_spec(template=csr_yaml, is_openshift_template=False)
        template_container = _extract_container_spec(template=template_yaml, is_openshift_template=True)
        # Assert probes exist in both variants before comparing — missing → {} would otherwise hide a shared deletion.
        assert "env" in csr_container, f"{csr_file} missing env"
        assert "env" in template_container, f"{template_file} missing env"
        csr_env = _normalize_env(env_list=csr_container.get("env", []))
        template_env = _normalize_env(env_list=template_container.get("env", []))
        assert csr_env == template_env, (
            f"Env list mismatch between {csr_file} and {template_file}:\n"
            f"  CSR only: {set(csr_env) - set(template_env)}\n"
            f"  Template only: {set(template_env) - set(csr_env)}"
        )
        LOGGER.info("parity-check.passed", pair=f"{csr_file} \u2194 {template_file}", check="env_list")

    @pytest.mark.parametrize("csr_file,template_file", TEMPLATE_PAIRS, ids=["mlserver", "mlserver-cuda"])
    def test_startup_probe_parity(self, csr_file: str, template_file: str) -> None:
        """Given the CSR and template variants, when startup probes are compared,
        then their configurations must be identical within each pair."""
        csr_yaml = _fetch_template(filename=csr_file)
        template_yaml = _fetch_template(filename=template_file)
        csr_container = _extract_container_spec(template=csr_yaml, is_openshift_template=False)
        template_container = _extract_container_spec(template=template_yaml, is_openshift_template=True)
        assert "startupProbe" in csr_container, f"{csr_file} missing startupProbe"
        assert "startupProbe" in template_container, f"{template_file} missing startupProbe"
        csr_probe = _extract_probe(container=csr_container, probe_name="startupProbe")
        template_probe = _extract_probe(container=template_container, probe_name="startupProbe")
        assert csr_probe == template_probe, (
            f"Startup probe mismatch between {csr_file} and {template_file}:\n"
            f"  CSR: {csr_probe}\n  Template: {template_probe}"
        )
        LOGGER.info("parity-check.passed", pair=f"{csr_file} \u2194 {template_file}", check="startup_probe")

    @pytest.mark.parametrize("csr_file,template_file", TEMPLATE_PAIRS, ids=["mlserver", "mlserver-cuda"])
    def test_readiness_probe_parity(self, csr_file: str, template_file: str) -> None:
        """Given the CSR and template variants, when readiness probes are compared,
        then their configurations must be identical within each pair."""
        csr_yaml = _fetch_template(filename=csr_file)
        template_yaml = _fetch_template(filename=template_file)
        csr_container = _extract_container_spec(template=csr_yaml, is_openshift_template=False)
        template_container = _extract_container_spec(template=template_yaml, is_openshift_template=True)
        assert "readinessProbe" in csr_container, f"{csr_file} missing readinessProbe"
        assert "readinessProbe" in template_container, f"{template_file} missing readinessProbe"
        csr_probe = _extract_probe(container=csr_container, probe_name="readinessProbe")
        template_probe = _extract_probe(container=template_container, probe_name="readinessProbe")
        assert csr_probe == template_probe, (
            f"Readiness probe mismatch between {csr_file} and {template_file}:\n"
            f"  CSR: {csr_probe}\n  Template: {template_probe}"
        )
        LOGGER.info("parity-check.passed", pair=f"{csr_file} \u2194 {template_file}", check="readiness_probe")

    @pytest.mark.parametrize("csr_file,template_file", TEMPLATE_PAIRS, ids=["mlserver", "mlserver-cuda"])
    def test_liveness_probe_parity(self, csr_file: str, template_file: str) -> None:
        """Given the CSR and template variants, when liveness probes are compared,
        then their configurations must be identical within each pair."""
        csr_yaml = _fetch_template(filename=csr_file)
        template_yaml = _fetch_template(filename=template_file)
        csr_container = _extract_container_spec(template=csr_yaml, is_openshift_template=False)
        template_container = _extract_container_spec(template=template_yaml, is_openshift_template=True)
        assert "livenessProbe" in csr_container, f"{csr_file} missing livenessProbe"
        assert "livenessProbe" in template_container, f"{template_file} missing livenessProbe"
        csr_probe = _extract_probe(container=csr_container, probe_name="livenessProbe")
        template_probe = _extract_probe(container=template_container, probe_name="livenessProbe")
        assert csr_probe == template_probe, (
            f"Liveness probe mismatch between {csr_file} and {template_file}:\n"
            f"  CSR: {csr_probe}\n  Template: {template_probe}"
        )
        LOGGER.info("parity-check.passed", pair=f"{csr_file} \u2194 {template_file}", check="liveness_probe")
