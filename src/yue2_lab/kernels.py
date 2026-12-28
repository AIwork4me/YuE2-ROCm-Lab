"""Hands-on numerics of the INT8 H128 path on real tensors of the local checkpoints.

Everything here reads the shipped INT8 delta and the BF16 base checkpoint and
calls the runtime's own reference functions (``int8_h128._quantize_weight``,
``_quantize_activation_legacy``, ``_quantize_activation``) plus the compiled
HIP kernel (``quantize_act_h128``) so that what the notebook shows is the very
implementation the servers ran — not a re-derivation.

The activation vector is a real embedding row of the base model; it is not a
recorded mid-layer activation, which is stated wherever it is used.
"""

from __future__ import annotations

import math
import sys

from .config import LabConfig


def runtime_module(cfg: LabConfig):
    """Import ``int8_h128`` from the isolated runtime copy (read-only use)."""
    root = str(cfg.sglang_repo / "python")
    if root not in sys.path:
        sys.path.insert(0, root)
    import importlib

    import sglang.srt.models.yue2.int8_h128 as rt  # noqa: E402

    return importlib.reload(rt) if rt.__file__ and not rt.__file__.startswith(root) else rt


def load_real_block(cfg: LabConfig, layer: int = 5, proj: str = "self_attn.q_proj", rows: int = 256) -> dict:
    """One real INT8 linear (first ``rows`` output rows) with its BF16 original."""
    from safetensors import safe_open

    key = f"model.layers.{layer}.{proj}"
    with safe_open(str(cfg.int8_model / "ar_int8.safetensors"), "pt", device="cpu") as f:
        q = f.get_tensor(f"{key}.weight_int8")[:rows].clone()
        s = f.get_tensor(f"{key}.weight_scale")[:rows].clone()
    with safe_open(str(cfg.base_model / "model.safetensors"), "pt", device="cpu") as f:
        w = f.get_tensor(f"{key}.weight")[:rows].clone()
    return {"key": key, "weight_int8": q, "weight_scale": s, "weight_bf16": w, "shape": tuple(q.shape)}


def embedding_row(cfg: LabConfig, token_id: int = 151856) -> object:
    """A real 2048-wide embedding row (bf16) used as a stand-in activation vector."""
    from safetensors import safe_open

    with safe_open(str(cfg.base_model / "model.safetensors"), "pt", device="cpu") as f:
        return f.get_slice("model.embed_tokens.weight")[token_id : token_id + 1].clone()


def hadamard(block: int = 128):
    import torch

    h = torch.ones((1, 1), dtype=torch.float32)
    while h.shape[0] < block:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(block)).to(torch.bfloat16)


def rotate(x, h):
    """Block-diagonal Hadamard rotation, exactly as ``int8_h128._rotate``."""
    hh = h.to(x.dtype)
    return (x.view(x.shape[0], -1, h.shape[0]) @ hh).view(x.shape[0], -1)


def weight_report(cfg: LabConfig, block: dict, rt=None) -> dict:
    """Reproduce the stored INT8 weights from the BF16 original and measure the error."""
    import torch

    rt = rt or runtime_module(cfg)
    h = hadamard().to(torch.float32)
    q, s = rt._quantize_weight(block["weight_bf16"].to(torch.float32), h)
    stored_q, stored_s = block["weight_int8"], block["weight_scale"]
    recon = stored_q.to(torch.float32) * stored_s[:, None]
    orig = block["weight_bf16"].to(torch.float32)
    return {
        "key": block["key"],
        "rows": block["shape"][0],
        "in_features": block["shape"][1],
        "int8_codes_equal_ratio": float((q == stored_q).float().mean()),
        "scale_max_rel_diff": float(((s - stored_s).abs() / stored_s.clamp_min(1e-12)).max()),
        "rel_l2": float((recon - orig).norm() / orig.norm()),
        "max_abs": float((recon - orig).abs().max()),
        "cosine": float(torch.nn.functional.cosine_similarity(recon.flatten(), orig.flatten(), dim=0)),
        "bytes_bf16": block["weight_bf16"].numel() * 2,
        "bytes_int8_plus_scale": stored_q.numel() * 1 + stored_s.numel() * 4,
        "rotation_before_after_rms": (float(orig.pow(2).mean().sqrt()), float(rotate(orig, h).pow(2).mean().sqrt())),
    }


def activation_report(cfg: LabConfig, x_row, rt=None, use_gpu: bool = True) -> dict:
    """Step-by-step reference (legacy and exact) versus the fused kernel on one activation row."""
    import torch

    rt = rt or runtime_module(cfg)
    h = hadamard()
    x = x_row.to(torch.bfloat16).reshape(1, -1).cpu()
    legacy_q, legacy_s = rt._quantize_activation_legacy(x, h)
    rt._DISPATCH_REF = None
    import os

    old = os.environ.get("SGLANG_YUE2_INT8_QUANT_REF")
    os.environ["SGLANG_YUE2_INT8_QUANT_REF"] = "exact"
    try:
        exact_q, exact_s = rt._quantize_activation(x, h)
    finally:
        if old is None:
            os.environ.pop("SGLANG_YUE2_INT8_QUANT_REF", None)
        else:
            os.environ["SGLANG_YUE2_INT8_QUANT_REF"] = old
    out = {
        "blocks": int(x.shape[-1] // 128),
        "codes_legacy_vs_exact_mismatch": float((legacy_q != exact_q).float().mean()),
        "scale_legacy_vs_exact_max_rel": float(((legacy_s - exact_s).abs() / exact_s.abs().clamp_min(1e-12)).max()),
        "zero_codes_legacy": float((legacy_q == 0).float().mean()),
        "saturation_legacy": float((legacy_q.abs() == 127).float().mean()),
    }
    if use_gpu:
        try:
            xg = x.to("cuda")
            mod = rt._module()
            fused_q = torch.empty_like(exact_q, device="cuda")
            fused_s = torch.empty_like(exact_s, device="cuda")
            mod.quantize_act_h128(xg.reshape(1, -1), fused_q, fused_s, rt._H128_COEFF)
            torch.cuda.synchronize()
            fused_q, fused_s = fused_q.cpu(), fused_s.cpu()
            out.update(
                {
                    "codes_fused_vs_legacy_mismatch": float((fused_q != legacy_q).float().mean()),
                    "codes_fused_vs_exact_mismatch": float((fused_q != exact_q).float().mean()),
                    "scale_fused_vs_exact_max_rel": float(
                        ((fused_s - exact_s).abs() / exact_s.abs().clamp_min(1e-12)).max()
                    ),
                    "extension": mod.__name__,
                    "kernel": "quantize_act_h128",
                }
            )
        except Exception as exc:  # no GPU / extension: report, do not fail the notebook
            out["fused_error"] = f"{type(exc).__name__}: {exc}"[:200]
    return out


def edge_cases(cfg: LabConfig, rt=None) -> list[dict]:
    """All-zero, extreme and rounding-boundary inputs through legacy and fused quantisers."""
    import torch

    rt = rt or runtime_module(cfg)
    h = hadamard()
    rows = []
    cases = {
        "zeros": torch.zeros(1, 2048),
        "ones": torch.ones(1, 2048),
        "half_scale": torch.full((1, 2048), 0.5 / 127.0 * 0.5),
        "extreme": torch.full((1, 2048), 300.0),
    }
    for name, x in cases.items():
        x = x.to(torch.bfloat16)
        lq, ls = rt._quantize_activation_legacy(x, h)
        try:
            mod = rt._module()
            fq = torch.empty_like(lq, device="cuda")
            fs = torch.empty_like(ls, device="cuda")
            mod.quantize_act_h128(x.cuda(), fq, fs, rt._H128_COEFF)
            torch.cuda.synchronize()
            rows.append(
                {
                    "case": name,
                    "legacy_nonzero_codes": int((lq != 0).sum()),
                    "fused_nonzero_codes": int((fq.cpu() != 0).sum()),
                    "code_mismatch": float((fq.cpu() != lq).float().mean()),
                    "legacy_scale0": float(ls[0]),
                    "fused_scale0": float(fs.cpu()[0]),
                }
            )
        except Exception as exc:
            rows.append({"case": name, "error": f"{type(exc).__name__}: {exc}"[:120]})
    return rows


def time_activation_quant(cfg: LabConfig, x_row, iters: int = 200, rt=None) -> dict:
    """GPU-event timing and kernel counts of the two quantisers on the same real input."""
    import torch

    rt = rt or runtime_module(cfg)
    h = hadamard().to("cuda")
    x = x_row.to(torch.bfloat16).reshape(1, -1).to("cuda")
    mod = rt._module()

    def legacy():
        return rt._quantize_activation_legacy(x, h)

    def fused():
        q = torch.empty((1, x.shape[-1]), dtype=torch.int8, device="cuda")
        s = torch.empty((x.shape[-1] // 128,), dtype=torch.float32, device="cuda")
        mod.quantize_act_h128(x, q, s, rt._H128_COEFF)
        return q, s

    def measure(fn):
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / iters

    def kernels(fn):
        from torch.profiler import ProfilerActivity, profile

        fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            for _ in range(10):
                fn()
            torch.cuda.synchronize()
        events = [
            e
            for e in prof.key_averages()
            if getattr(e, "device_type", None) is not None and str(e.device_type).endswith("CUDA")
        ]
        return {e.key: e.count // 10 for e in events}

    return {
        "legacy_ms": measure(legacy),
        "fused_ms": measure(fused),
        "iters": iters,
        "legacy_kernels": kernels(legacy),
        "fused_kernels": kernels(fused),
        "note": "microbenchmark on one real row; not an end-to-end speedup",
    }
