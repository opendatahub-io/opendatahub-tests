"""Prove that installed CPU PyTorch executes through the OpenVINO backend."""

import importlib

import openvino.torch  # ruff: ignore[unused-import]
import torch

if "openvino" not in torch.compiler.list_backends():
    raise AssertionError("openvino backend is not registered in torch.compiler")

# OpenVINO has two transparent fallback paths; turn both into test failures so
# numerical agreement cannot hide a failed OpenVINO conversion or execution.
ov_backend = importlib.import_module(
    name="openvino.frontend.pytorch.torchdynamo.backend",
)
ov_execute = importlib.import_module(
    name="openvino.frontend.pytorch.torchdynamo.execute",
)


def reject_inductor_fallback(*_args, **_kwargs):
    raise AssertionError("OpenVINO backend attempted Torch Inductor fallback")


openvino_calls = 0
original_openvino_call = ov_execute.OpenVINOGraphModule.__call__


def require_openvino_execution(self, *args):
    global openvino_calls
    result = original_openvino_call(self, *args)  # noqa: FCN001
    if self.perm_fallback:
        raise AssertionError("OpenVINO partition fell back to native PyTorch")
    openvino_calls += 1
    return result


ov_backend.compile_fx = reject_inductor_fallback
ov_execute.OpenVINOGraphModule.__call__ = require_openvino_execution


def workload(left, right, bias):
    return torch.relu(input=torch.matmul(input=left, other=right) + bias)


torch.manual_seed(seed=7)
inputs = (
    torch.randn(4, 8, dtype=torch.float32),  # noqa: FCN001
    torch.randn(8, 6, dtype=torch.float32),  # noqa: FCN001
    torch.randn(6, dtype=torch.float32),  # noqa: FCN001
)
expected = workload(*inputs)
compiled = torch.compile(
    model=workload,
    backend="openvino",
    options={"device": "CPU", "config": {"INFERENCE_PRECISION_HINT": "f32"}},
)
actual = compiled(*inputs)
torch.testing.assert_close(actual=actual, expected=expected)

# Exercise the already-compiled graph with different values of the same shape.
second_inputs = tuple(torch.randn_like(input=value) for value in inputs)
torch.testing.assert_close(actual=compiled(*second_inputs), expected=workload(*second_inputs))

if openvino_calls < 2:
    raise AssertionError(f"expected OpenVINO execution on both calls; observed {openvino_calls}")

print(f"PASS torch={torch.__version__} openvino_execution_calls={openvino_calls}")
