"""Inference-only measurements, independent of the selected compaction backend and pruning method."""
from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path
import tempfile
import traceback

import torch

from pruning.compaction import IMPLEMENTATION as COMPACTION_IMPLEMENTATION
from pruning.compaction import compact, inference_copy, model_bytes, storage_bytes, tensor_storage
from pruning.nnprune.canonicalize import canonicalize_model
from pruning.nnprune.canonicalize import IMPLEMENTATION as CANONICALIZATION_IMPLEMENTATION

IMPLEMENTATION = ":".join((CANONICALIZATION_IMPLEMENTATION, COMPACTION_IMPLEMENTATION,
                            hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]))


def logits(output):
    return output.logits if hasattr(output, "logits") else output


def _ancestor(event, names):
    parent = event.cpu_parent
    while parent is not None:
        if parent.name in names:
            return True
        parent = parent.cpu_parent
    return False


def _resident_bytes(model, args, kwargs, device):
    tensors = [*model.parameters(), *model.buffers(), *args, *kwargs.values()]
    if device.type != "cuda":
        return storage_bytes(tensors)
    pointers = set()
    for tensor in tensors:
        if torch.is_tensor(tensor):
            for part in tensor_storage(tensor):
                storage = part.untyped_storage() if hasattr(part, "untyped_storage") else part.storage()
                if part.device == device and storage.data_ptr():
                    pointers.add(storage.data_ptr())
    owned, size = set(), 0
    for segment in torch.cuda.memory_snapshot():
        if segment["device"] != device.index:
            continue
        address = segment["address"]
        for block in segment["blocks"]:
            pointer = block.get("address", address)
            if pointer in pointers and block["state"] == "active_allocated":
                owned.add(pointer)
                size += block["size"]
            address += block["size"]
    if owned != pointers:
        raise RuntimeError("CUDA allocator snapshot cannot attribute all inference tensor storage")
    return size


@torch.no_grad()
def profile(model, args, kwargs, device):
    """Count executed matrix products and peak live PyTorch allocations for one fixed forward workload."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    custom_flops, scopes, hooks = [], [], []

    def enter(module, inputs):
        scope = torch.profiler.record_function("pruning::custom_flops")
        scope.__enter__()
        scopes.append(scope)

    def leave(module, inputs, output):
        custom_flops.append(module.inference_flops(*inputs))
        scopes.pop().__exit__(None, None, None)

    for module in model.modules():
        if hasattr(module, "inference_flops"):
            hooks.extend((module.register_forward_pre_hook(enter), module.register_forward_hook(leave)))
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                    record_shapes=True) as trace:
            counted_output = logits(model(*args, **kwargs))
            del counted_output
    finally:
        for hook in hooks:
            hook.remove()
        while scopes:
            scopes.pop().__exit__(None, None, None)
    flops = sum(custom_flops)
    sdpa = "aten::scaled_dot_product_attention"
    matrix_ops = {"aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm"}
    for event in trace.events():
        if _ancestor(event, {"pruning::custom_flops", sdpa, *matrix_ops}):
            continue
        if event.name == sdpa:
            q, k, v = event.input_shapes[:3]
            flops += 2 * math.prod(q[:-2]) * q[-2] * k[-2] * (q[-1] + v[-1])
        elif event.name in matrix_ops:
            offset = int(event.name in {"aten::addmm", "aten::baddbmm"})
            left, right = event.input_shapes[offset:offset + 2]
            flops += 2 * math.prod(left[:-2]) * left[-2] * left[-1] * right[-1]
    del trace
    size = model_bytes(model)
    live = peak = _resident_bytes(model, args, kwargs, device)
    # Shape recording can retain intermediates; measure memory in a separate forward without it.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as trace:
        output = logits(model(*args, **kwargs))
    with tempfile.TemporaryDirectory(prefix="pruning-profile-", dir="/tmp") as directory:
        path = Path(directory) / "trace.json"
        trace.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
    device_type = 1 if device.type == "cuda" else 0
    memory = [event for event in events if event.get("name") == "[memory]"
              and event["args"]["Device Type"] == device_type
              and (device.type != "cuda" or event["args"]["Device Id"] == (device.index or 0))]
    for event in sorted(memory, key=lambda item: item["ts"]):
        live += event["args"]["Bytes"]
        peak = max(peak, live)
    if not memory:
        raise RuntimeError(f"Profiler did not capture allocation events on {device}")
    return output, {"model_bytes": size, "peak_memory_bytes": peak, "matrix_flops": flops,
                    "memory_basis": "cuda_allocator" if device.type == "cuda" else "cpu_storage",
                    "memory_convention": "model/input footprint plus traced transient PyTorch allocations; excludes pruning state, persistent library caches and external allocators",
                    "flop_convention": "2 per multiply-add; matrix products only; dense-equivalent attention"}


@torch.no_grad()
def measure_model(model, args, kwargs, device, compaction, settings):
    """At a step boundary, canonicalize and compact a copy; preserve the bare model and all pruning state."""
    if not settings.get("enabled", True):
        return {"status": "disabled"}
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    dtype = getattr(torch, settings["dtype"])
    # Sparse reductions reorder sums; accumulated near-zero logits need an absolute tolerance too.
    tolerances = {torch.float64: (1e-7, 1e-9), torch.float32: (1e-4, 1e-4)}.get(dtype, (2e-2, 2e-2))
    rtol = settings.get("rtol") if settings.get("rtol") is not None else tolerances[0]
    atol = settings.get("atol") if settings.get("atol") is not None else tolerances[1]
    result = {"status": "error", "backend": compaction["backend"], "implementation": IMPLEMENTATION,
              "torch_version": torch.__version__, "workload": {
        "device": str(device), "dtype": settings["dtype"], "input_shapes": [list(value.shape) for value in args],
        "use_cache": kwargs.get("use_cache", False), "batch_size": len(args[0])}}
    try:
        args = tuple(value.to(device, copy=True) for value in args)
        kwargs = {key: value.to(device) if torch.is_tensor(value) else value for key, value in kwargs.items()}
        args = tuple(value.to(dtype) if value.is_floating_point() else value for value in args)
        with inference_copy(model, device) as copy:
            try:
                copy.to(device=device, dtype=dtype)
                reference = logits(copy(*args, **kwargs)).detach().cpu()
                copy.cpu()
                if compaction.get("structural", True):
                    canonicalize_model(copy)
                compiled, representation = compact(copy, compaction, device)
                try:
                    compiled.to(device=device)
                    for _ in range(settings.get("warmup", 1)):
                        warm = compiled(*args, **kwargs)
                        del warm
                    output, measurements = profile(compiled, args, kwargs, device)
                    actual = output.detach().cpu()
                    del output
                    error = float((actual - reference).abs().max())
                    verified = torch.allclose(actual, reference, rtol=rtol, atol=atol)
                    result.update({**representation, **measurements, "output_dtype": str(actual.dtype),
                                   "attention_backend": representation.get("attention_backend",
                                       getattr(getattr(copy, "config", None), "_attn_implementation", None)),
                                   "verification": {"passed": verified, "max_absolute_error": error, "rtol": rtol, "atol": atol}})
                    if not verified:
                        raise ValueError(f"Compacted output differs from the pruned model: max absolute error {error:g}")
                    result["status"] = "ok"
                finally:
                    compiled.cpu()
            except (RuntimeError, ValueError, NotImplementedError) as error:
                result.update(status="error", error=str(error))
                # Release failed forward's intermediates before restoring the pruning model to its device.
                traceback.clear_frames(error.__traceback__)
    except (RuntimeError, ValueError, NotImplementedError) as error:
        result.update(status="error", error=str(error))
    return result


def measure_problem(problem, cfg):
    settings = cfg.get("profiling", {"enabled": False})
    if not settings.get("enabled", False):
        return {"status": "disabled"}
    if hasattr(problem, "inference"):
        return problem.inference()
    args, kwargs = problem.inference_inputs(settings.batch_size)
    result = measure_model(problem.model, args, kwargs, problem.device, cfg.compaction, settings)
    if result["status"] == "error":
        print(f"Inference measurement failed: {result['error'].splitlines()[0]}", flush=True)
    return result
