"""Cluster-free entry point for the tls_scanner unit tests.

Runs both unit-test modules without a cluster and without the ancestor
pytest session hooks (tests/conftest.py and tests/ai_hub/conftest.py
connect to the cluster before any test under tests/ runs). It discovers
pytest.mark.parametrize cases, supplies tmp_path-like directories, and
invokes each test method directly.

Usage (from the repository root):

    uv run python tests/ai_hub/tls_scanner/run_unit_tests.py

Exits non-zero on any failure and prints a PASS/FAIL line per test.
"""

import inspect
import sys
import tempfile
import traceback
from collections.abc import Callable
from pathlib import Path

# The repo root is not on sys.path when this script is invoked directly.
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

UNIT_TEST_MODULES = (
    "tests.ai_hub.tls_scanner.test_tls_scanner_utils",
    "tests.ai_hub.tls_scanner.test_tls_scanner_conftest_helpers",
)


def _param_cases(fn: Callable) -> list[dict]:
    """Expand pytest.mark.parametrize marks into per-case kwargs."""
    cases: list[dict] = [{}]
    for mark in getattr(fn, "pytestmark", []):
        if mark.name != "parametrize":
            continue
        names = mark.args[0]
        values = mark.args[1]
        if isinstance(names, str):
            names = [name.strip() for name in names.split(",")]
        expanded = []
        for value in values:
            value_items = value if isinstance(value, (list, tuple)) else [value]
            for case in cases:
                expanded.append({**case, **dict(zip(names, value_items, strict=True))})
        cases = expanded
    return cases


def run_module(module_name: str) -> int:
    """Run every test in a module directly; return the number of failures."""
    module = __import__(name=module_name, fromlist=["*"])
    failures = 0
    for cls_name in dir(module):
        cls = getattr(module, cls_name)
        if not (isinstance(cls, type) and cls_name.startswith("Test")):
            continue
        for fn_name in dir(cls):
            fn = getattr(cls, fn_name)
            if not fn_name.startswith("test_"):
                continue
            signature = inspect.signature(obj=fn)
            base_kwargs: dict = {}
            if "tmp_path" in signature.parameters:
                base_kwargs["tmp_path"] = Path(tempfile.mkdtemp())
            for extra in _param_cases(fn=fn):
                try:
                    fn(self=cls(), **base_kwargs, **extra)
                    print(f"PASS {module_name}.{cls_name}::{fn_name} {extra}")
                except Exception:  # noqa: BLE001 - report any failure and continue
                    failures += 1
                    print(f"FAIL {module_name}.{cls_name}::{fn_name} {extra}")
                    traceback.print_exc()
    return failures


def main() -> int:
    # Import order matters: utilities.infra must load before tests.ai_hub
    # modules to break the utilities.general <-> utilities.infra cycle.
    import utilities.infra  # noqa: F401

    total_failures = 0
    for module_name in UNIT_TEST_MODULES:
        module_failures = run_module(module_name=module_name)
        total_failures += module_failures
        print(f"{module_name}: {module_failures} failure(s)")
    return 1 if total_failures else 0


if __name__ == "__main__":
    sys.exit(main())
