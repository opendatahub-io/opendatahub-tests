"""Constants for LLMD tests."""

import os

from utilities.constants import Labels

# List of accelerators supported by llm-d tests
LLMD_TESTS_SUPPORTED_ACCELERATORS = (Labels.Nvidia.NVIDIA_COM_GPU, Labels.ROCm.ROCM_GPU)

# Accelerators the node scan reports. Spyre is detected here but only used by configs that
# list it explicitly in ``supported_accelerators`` (e.g. GraniteHfSpyreConfig).
LLMD_TESTS_DETECTED_ACCELERATORS = (*LLMD_TESTS_SUPPORTED_ACCELERATORS, Labels.Spyre.SPYRE_COM_GPU)

# DSC status condition that gates LLMD test execution
LLMD_DSC_CONDITION: str = "KserveLLMInferenceServiceDependencies"

# KServe + LLMISVC controller deployments
LLMD_KSERVE_CONTROLLER_DEPLOYMENTS: list[str] = [
    "kserve-controller-manager",
    "odh-model-controller",
    "llmisvc-controller-manager",
]

SOAK_TEST_DURATION: int = int(os.environ.get("SOAK_TEST_DURATION", "10"))

# Longer prompt for Spyre: Granite's tokenizer needs more text to fill full 64-token blocks.
SPYRE_PREFIX_CACHE_PROMPT: str = (
    "Explain in detail the fundamental principles of quantum mechanics including "
    "wave-particle duality, superposition, and quantum entanglement in clear and accessible terms. "
    "Additionally, describe how these microscopic quantum phenomena differ from classical deterministic physics "
    "and why they are essential for understanding the underlying nature of physical reality at atomic scales. "
    "Furthermore, provide concrete scientific examples illustrating how wave functions collapse upon direct "
    "measurement and observation during controlled experimental laboratory tests."
)

# ConnectionsAPI — S3 sub-path for the reused TinyLlama-1.1B model
LLMISVC_S3_CONNECTION_PATH: str = "TinyLlama-1.1B-Chat-v1.0"
