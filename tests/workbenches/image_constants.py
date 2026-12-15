"""Workbenches container image constants."""


class WorkbenchesImages:
    # Matches cluster ImageStream jupyter-universal-notebook:3.7
    JUPYTER_UNIVERSAL_CPU: str = (
        "quay.io/rhoai/"
        "odh-workbench-jupyter-universal-cpu-py312-rhel9@sha256:"
        "ce64611e50a030ecaef6557c99bec46db7fe71956bd26e3f770d724fc471b581"  # pragma: allowlist secret
    )
