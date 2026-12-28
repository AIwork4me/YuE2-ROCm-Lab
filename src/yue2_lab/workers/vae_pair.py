"""Decode one cached latent with the runtime VAE under this process's MIOpen policy.

Used for the "same latent, two decoders" measurement of S3 -> S4: the caller
starts the worker twice — once with ``MIOPEN_FIND_MODE`` unset and the V0 cache
(V0), once with ``MIOPEN_FIND_MODE=FAST`` and the production cache (V1) — and
compares the waveforms numerically. Loading and tiling follow the server stage
exactly (same class, same ``decode_tiled`` call, core 1024 / halo 16, FP32).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

SAMPLE_RATE = 48000


def compare(a_path: str, b_path: str) -> int:
    """Numerics of two FLOAT WAV decodes of the same latent (CPU only)."""
    import json as _json

    import numpy as np
    import soundfile as sf

    a, sr_a = sf.read(a_path, dtype="float64", always_2d=True)
    b, sr_b = sf.read(b_path, dtype="float64", always_2d=True)
    n = min(len(a), len(b))
    if len(a) != len(b) or sr_a != sr_b:
        print(_json.dumps({"error": f"shape/rate differ: {a.shape}@{sr_a} vs {b.shape}@{sr_b}"}))
        return 0
    diff = a - b
    energy = float(np.sum(b * b))
    out = {
        "samples": int(n),
        "sample_rate": int(sr_a),
        "bit_identical_float32": bool(np.array_equal(a.astype(np.float32), b.astype(np.float32))),
        "max_abs_diff": float(np.abs(diff).max()),
        "mean_abs_diff": float(np.abs(diff).mean()),
        "rel_l2": float(np.sqrt(np.sum(diff * diff) / energy)) if energy else None,
        "snr_db": float(10 * np.log10(energy / np.sum(diff * diff))) if np.sum(diff * diff) > 0 and energy else None,
        "rms_b": float(np.sqrt(energy / max(n * b.shape[1], 1))),
    }
    print("COMPARE " + _json.dumps(out))
    print(_json.dumps(out))
    return 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--compare":
        return compare(sys.argv[2], sys.argv[3])
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", required=True, help=".npy of shape [T, 64] float32")
    ap.add_argument("--vae-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--core", type=int, default=1024)
    ap.add_argument("--halo", type=int, default=16)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema": "yue2-lab-vae-pair/1",
        "status": "failed",
        "reason": None,
        "miopen_find_mode": os.environ.get("MIOPEN_FIND_MODE"),
        "miopen_user_db": os.environ.get("MIOPEN_USER_DB_PATH"),
        "miopen_custom": os.environ.get("MIOPEN_CUSTOM_CACHE_DIR"),
        "core": args.core,
        "halo": args.halo,
    }
    try:
        import numpy as np
        import soundfile as sf
        import torch
        from safetensors.torch import load_file
        from sglang.srt.models.yue2.modeling_vae import YuE2VAE, YuE2VAEConfig

        torch.set_float32_matmul_precision("highest")
        arr = np.load(args.latent, allow_pickle=False)
        if arr.ndim != 2 or arr.shape[1] != 64:
            raise ValueError(f"expected latent [T,64], got {arr.shape}")
        receipt["latent_sha256"] = hashlib.sha256(arr.tobytes()).hexdigest()
        receipt["frames"] = int(arr.shape[0])
        t0 = time.perf_counter()
        config = YuE2VAEConfig.from_pretrained(str(args.vae_dir), local_files_only=True)
        vae = YuE2VAE(config)
        vae.load_state_dict(load_file(str(Path(args.vae_dir) / "model.safetensors")), strict=True)
        vae.to(device="cuda", dtype=torch.float32).eval()
        torch.cuda.synchronize()
        receipt["vae_load_s"] = time.perf_counter() - t0
        receipt["release_variant"] = getattr(config, "release_variant", None)
        if receipt["release_variant"] != "legacy":
            raise RuntimeError(f"unexpected VAE release_variant {receipt['release_variant']!r}")
        if not all(p.dtype == torch.float32 for p in vae.parameters()):
            raise RuntimeError("VAE is not FP32")
        latent = torch.from_numpy(np.ascontiguousarray(arr.T, dtype=np.float32)).unsqueeze(0).to("cuda")
        torch.cuda.reset_peak_memory_stats()
        reps = []
        audio = None
        for _ in range(args.reps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.inference_mode():
                audio = vae.decode_tiled(latent, core_frames=args.core, halo_frames=args.halo, output_device="cpu")
            torch.cuda.synchronize()
            reps.append(round(time.perf_counter() - t, 4))
        a = audio.detach().float().cpu()
        if a.ndim == 3:
            a = a[0]
        stereo = a.T.contiguous().numpy()  # [samples, 2]
        receipt["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        receipt["decode_seconds"] = reps
        receipt["first_decode_s"] = reps[0]
        receipt["steady_decode_s"] = (sum(reps[1:]) / len(reps[1:])) if len(reps) > 1 else None
        receipt["audio_s"] = len(stereo) / SAMPLE_RATE
        receipt["finite"] = bool(np.isfinite(stereo).all())
        wav, flac = out / "audio.wav", out / "audio.flac"
        sf.write(str(wav), stereo, SAMPLE_RATE, subtype="FLOAT")
        sf.write(str(flac), np.clip(stereo, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_24")
        pcm, sr = sf.read(str(flac), dtype="int32", always_2d=True)
        receipt["pcm24_sha256"] = hashlib.sha256(pcm.tobytes()).hexdigest()
        receipt["pcm24_sha256_note"] = (
            "sha256 over the int32 PCM24 read-back (24-bit left-aligned), used for bit identity"
        )
        receipt["flac_sha256"] = hashlib.sha256(flac.read_bytes()).hexdigest()
        receipt["max_abs"] = float(np.abs(stereo).max())
        receipt["status"] = "ok"
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2))
        print(
            "VAE_PAIR "
            + json.dumps({k: receipt[k] for k in ("status", "decode_seconds", "audio_s", "miopen_find_mode")})
        )
        return 0
    except Exception as exc:
        import traceback

        receipt["reason"] = f"{type(exc).__name__}: {exc}"[:500]
        receipt["traceback"] = traceback.format_exc()[-2500:]
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())
