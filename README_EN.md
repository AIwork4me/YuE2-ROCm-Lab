# YuE2-ROCm-Lab (English quick entry)

A teaching project that runs the **real** YuE2 model on a single AMD Radeon RX 7900 XTX (24 GB, gfx1100, WSL2 + ROCm 10.1) through five implementations, changing exactly one topic per step, and compares every level on real measurements: request peak memory, per-stage and end-to-end time, song length, RTF, seconds per minute of music, PER / SongBench / MuQ-MuLan / AllMusicCaps, and a private blind dual-player listening page.

| Stage | The only change | Proof required (not just a switch name) |
|---|---|---|
| U | official `YuE2Pipeline` at a pinned upstream commit | evidence block: eager + SDPA on HIP, BF16 model, FP32 decoder |
| S0 | same runtime, BF16, graphs off, VAE policy V0 | zero INT8 modules, zero captures/replays, MIOpen find mode unset |
| S1 | H128 INT8 weights in 165 AR decode linears (delta checkpoint) | `patch_info.source == "delta"`, 165 modules, step-by-step quantiser `legacy`, zero replays |
| S2 | fused HIP activation quantisation kernel B0 | `quant_dispatch.fused == true`, same weights, zero replays |
| S3 | HIP graph capture/replay for AR steps and NAR | AR and NAR replay counters > 0, sampler `deepselect_step_graph` |
| S4 | same VAE weights, MIOpen `FAST` find + warm cache | find mode `FAST`, same `vae_sha256`, same-latent decode comparison |

## Run it

```bash
cp lab.example.toml lab.toml            # paths of this machine; weights are fetched by you under their terms
export PYTHONPATH=$PWD/src
python -m yue2_lab doctor
python -m yue2_lab prepare && python -m yue2_lab lock
python -m yue2_lab plan --preset pilot --suite rx-pilot
python -m yue2_lab run --suite rx-pilot --stages U,S0,S1,S2,S3,S4 --resume
python -m yue2_lab score --suite rx-pilot --resume && python -m yue2_lab compare --suite rx-pilot
python -m yue2_lab plan --preset class --suite rx01
python -m yue2_lab run --suite rx01 --stages U,S0,S1,S2,S3,S4 --resume
python -m yue2_lab score --suite rx01 --resume && python -m yue2_lab compare --suite rx01 && python -m yue2_lab listen --suite rx01
python -m yue2_lab report --suite rx01
python -m pytest -q && python -m yue2_lab export
jupyter lab notebooks
```

Every GPU command takes an exclusive lock, so there is never a second GPU consumer; `--resume` continues a frozen plan without overwriting finished records.

## What is where

- `README.md` — full documentation (Chinese), including the auto-generated home table.
- `runtime_map.md` — model IDs, pinned revisions, entry points, the switch matrix, the evidence that proves each level, and how to disable each optimisation.
- `docs/MEASURED_REPORT.md` — measured tables and charts (numbers only).
- `notebooks/` — 12 progressive notebooks (outputs cleared in the public copy).
- `videos/INDEX.md` — 15-episode short-video index.
- `artifacts.lock`, `requirements.lock` — what to fetch, which bytes were measured.
- `THIRD_PARTY_NOTICES.md` — code (Apache-2.0), weights (CC BY-NC 4.0, not redistributed), evaluator (own terms).
