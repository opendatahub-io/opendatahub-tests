import os


class AiGatewayImages:
    """Container images used by ai_gateway tests."""

    PRAXIS_ROLLOUT: str = os.environ.get("PRAXIS_ROLLOUT_IMAGE", "")

    MIGRATION_UPSTREAM: str = (
        "registry.access.redhat.com/ubi9/python-312"
        "@sha256:5b184c2acfe9e2eb9df1a243da8e4a82fedd96e5e7f6648ec5512656177fa326"  # pragma: allowlist secret
    )

    # v0.9.0 (not v0.8.x) because --mode echo with a non-HuggingFace model id needs no tokenizer render sidecar.
    LLMD_INFERENCE_SIM: str = (
        "ghcr.io/llm-d/llm-d-inference-sim@sha256:be957b008416a645f206532aad408b5ff29dc81c628b8486479e79d0c2b3801b"
    )
