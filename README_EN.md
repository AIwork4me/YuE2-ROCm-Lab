# YuE2-ROCm-Lab — optimising the real YuE2 step by step on one RX 7900 XTX

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/AIwork4me/YuE2-ROCm-Lab/actions/workflows/ci.yml/badge.svg)](https://github.com/AIwork4me/YuE2-ROCm-Lab/actions/workflows/ci.yml)
[[Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![ROCm 10.1 · gfx1100](https://img.shields.io/badge/ROCm-10.1-ed1c24?logo=amd&logoColor=white)](runtime_map.md)
[![README 中文](https://img.shields.io/badge/README-中文-blue)](README.md) [![README English](https://img.shields.io/badge/README-English-lightgrey)](README_EN.md)

An open-source teaching project that runs the **real** YuE2 song generator on a single AMD Radeon RX 7900 XTX (24 GB, gfx1100, WSL2 + ROCm 10.1) through five implementations, changing exactly one topic per step, and compares every level on real measurements: request peak memory, per-stage and end-to-end time, song length, RTF, seconds per minute of music, PER / SongBench / MuQ-MuLan / AllMusicCaps, and a private blind dual-player listening page.

```
U   official YuE2Pipeline (upstream, pinned commit)
S0  BF16 baseline → S1 H128 INT8 weights in the AR decode → S2 fused HIP activation-quantisation kernel B0
   → S3 HIP Graph replay for the AR steps and the NAR → S4 the same VAE weights with MIOpen's FAST find policy
```

## What proves a level

Not a switch name — three records that must agree: the switches and weight hashes in the server identity, the dispatch / replay counters in the response, and the memory telemetry in the log (see [runtime_map.md](runtime_map.md)).

| Stage | The only change | Proof required (not just a switch name) |
|---|---|---|
| U | official `YuE2Pipeline` at a pinned upstream commit | evidence block: eager + SDPA on HIP, BF16 model, FP32 decoder |
| S0 | same runtime, BF16, graphs off, VAE policy V0 | zero INT8 modules, zero captures/replays, MIOpen find mode unset |
| S1 | H128 INT8 weights in 165 AR decode linears (delta checkpoint) | `patch_info.source == "delta"`, 165 modules, step-by-step quantiser `legacy`, zero replays |
| S2 | fused HIP activation quantisation kernel B0 | `quant_dispatch.fused == true`, same weights, zero replays |
| S3 | HIP graph capture/replay for AR steps and NAR | AR and NAR replay counters > 0, sampler `deepselect_step_graph` |
| S4 | same VAE weights, MIOpen `FAST` find + warm cache | find mode `FAST`, same `vae_sha256`, same-latent decode comparison |

## Measured results

<!-- yue2_lab:home_table_en start -->

Batch `rx01` · 20 verified records / 20 planned · generated 2026-12-29 by `python -m yue2_lab compare --suite rx01` · a dash means not measured yet

| Stage | The only change | Peak GiB ↓ | Wait s ↓ | Song length s | Weighted RTF ↓ | s per minute ↓ | PER % ↓ | SongBench ↑ | Blind listening |
|---|---|---|---|---|---|---|---|---|---|
| S0 BF16 baseline<br>n = 4/4 | BF16 in the same runtime | 21.43 (4) | 127.02 | 114.98 | 1.1047 | 66.3 | 9.262 (4) | 6.635 (4) | not rated yet |
| S1 + H128 INT8<br>n = 4/4 | H128 INT8 weights in the AR decode<br>Δ peak -1.30 GiB, Δ wait -33.2 s (paired 4) | 22.61 (4) | 160.18 | 117.75 | 1.3604 | 81.6 | 8.371 (4) | 6.643 (4) | not rated yet |
| S2 + HIP fusion<br>n = 4/4 | fused HIP activation quantisation<br>Δ peak +0.04 GiB, Δ wait +37.6 s (paired 4) | 22.53 (4) | 122.55 | 114.19 | 1.0732 | 64.4 | 11.78 (4) | 6.625 (4) | not rated yet |
| S3 + HIP Graph<br>n = 4/4 | HIP Graph replay<br>Δ peak -0.25 GiB, Δ wait +24.9 s (paired 4) | 22.81 (4) | 97.68 | 113.69 | 0.8592 | 51.5 | 11.85 (4) | 6.525 (4) | not rated yet |
| S4 + VAE policy<br>n = 4/4 | same VAE weights, FAST find policy<br>Δ peak +0.01 GiB, Δ wait +15.9 s (paired 4) | 22.84 (4) | 81.76 | 113.69 | 0.7192 | 43.2 | 11.85 (4) | 6.526 (4) | not rated yet |

Parentheses hold the number of valid measurements/scores. The raw ledger stays outside the repository in `runs/rx01/results.jsonl` (private; fields and rules in `runtime_map.md`).

<!-- yue2_lab:home_table_en end -->

Dashes mean "not measured"; parentheses hold the number of valid measurements and pairs; **rows that got slower, bigger or worse are kept**. The full tables — absolute values, four paired steps, the common subset, quality coverage, the failure list and the three acceptance layers — are in [docs/MEASURED_REPORT.md](docs/MEASURED_REPORT.md) (Chinese, numbers only).

| Steady-state wall time (lower is better) | Request peak memory (lower is better) |
|---|---|
| ![steady-state wall time](docs/charts/wall_s.png) | ![peak memory](docs/charts/peak_gib.png) |

**Three things the charts show** (batch `rx01`, 4 requests):

1. **Step-by-step INT8 is not free**: S1 waits ~33 s longer per song than S0 and needs 1.3 GiB more; only the fused kernel (S2) brings INT8 back to (slightly below) the BF16 time.
2. **Graph replay and the VAE policy are what saves time**: S2 → S3 −24.9 s per song, S3 → S4 another −15.9 s; S0 → S4 is 1.55× faster with RTF down from 1.10 to 0.72 (below real time). S4 also cuts the *first request of a process* from ~292 s to ~76 s.
3. **No step saves memory**: the lowest peak is the BF16 baseline; the INT8 levels are 1.1–1.5 GiB higher. At 4096 tokens the S3/S4 peak reaches 23.19 GiB, 0.77 GiB below the card's limit.

## What every level compares

| # | Quantity | Definition |
|---|---|---|
| 1 | Memory | `torch.cuda.max_memory_reserved` inside the generation worker (reset at request start); whole-card dedicated peak (Windows performance counters, 500 ms sampling); allocated / reserved per phase (load, first request, steady) |
| 2 | Time | seconds per stage (ABC, semantic, NAR, VAE); client `wall_s` from submit to the complete WAV; the *first request of a process* and the *steady* request (same output shape as the previous request — graph capture changes the song length of the first request, so graph stages need two warm-ups) |
| 3 | Song length, RTF | `audio_s = frames / sample rate`; single-song RTF = wait ÷ length; weighted RTF = Σwait ÷ Σlength; seconds per minute = 60 × weighted RTF |
| 4 | Quality | frozen WildSongBench evaluator; PER = best of four ASR passes (official protocol); each metric keeps its own unit — no weighted "audio quality score" |
| 5 | Blind listening | private local page: same request and seed, versions hidden in random order, full track and aligned segments; rate first, reveal afterwards; "not rated" is reported as such |

## The 12 notebooks

Every notebook follows the same arc: pick up the previous result → predict → read the key source → change one parameter → measure → check the output → write down the decision. They reuse the existing measurements by default (`REMEASURE = False`), run standalone after a kernel restart, and show "pending" plus the command to run when there is no data yet.

| notebook | content |
|---|---|
| `00_model_and_machine` | prompt, score, AR, NAR, VAE; probe the card and the real model components |
| `01_original_bf16` | run the official pipeline U, hear your first song; verify the actual dtype |
| `02_profile_baseline` | establish S0 and align the two baselines; implicit graphs and "a label is not evidence" |
| `03_int8_h128` | 128-channel blocks of a real layer: rotation, rounding, quantisation error; load the delta, measure S1 |
| `04_hip_fusion` | step-by-step vs fused B0: kernel count, event time, edge cases; measure S2 |
| `05_fixed_work` | equal-work replay: fewer steps or faster steps; first divergence |
| `06_hip_graph` | measure S3: first request, steady state, replay counts, memory pool; break-even estimate |
| `07_vae_decode` | same-latent V0 / V1 comparison, then the full S4 |
| `08_quality_review` | per-level scores and blind listening; paired differences of the four metrics |
| `09_stage_comparison` | plug in the companion `YuE2_Stage_Comparison.ipynb`; three tables and charts |
| `10_choose_a_version` | memory cap, PER change, amortisation → the configuration that satisfies all |
| `11_retest_and_report` | hold-out request; a one-page report; reproduction commands; the failure list |

## Layout

```
src/yue2_lab/     analysis half (standard library only): stages (switch matrix) plan ledger compare report export
                  run half: runner (one isolated process per level) gpu (whole-card sampling) doctor prepare lockfile
                  scoring: score + eval_bridge (runs inside the evaluator's own interpreter)
                  teaching: kernels (INT8 numerics on real tensors) notebook_support make_notebooks
notebooks/        12 progressive notebooks (outputs cleared; generated with deterministic cell ids)
configs/          the companion analysis notebook YuE2_Stage_Comparison.ipynb (embedded in notebook 09)
scripts/          sglang_entry.py (runtime entry point), run_all.sh (one-shot run)
tests/            pytest: matrix isolation, verifier, ledger, planner, export scan (runs on CPU)
docs/             MEASURED_REPORT.md (numbers) and charts/
videos/INDEX.md   shooting outline for 15 short episodes (videos not published yet)
.github/          CI (ruff + pytest), issue / PR templates, Dependabot
lab.example.toml  copy to lab.toml and fill in the paths of your machine (lab.toml is never committed)
artifacts.lock    model ids, pinned revisions, byte counts, SHA-256 (no weights)
runtime_map.md    entry points, switches, evidence, fetch-and-verify commands
CHANGELOG.md      releases and changes
```

## Run it

```bash
git clone https://github.com/AIwork4me/YuE2-ROCm-Lab && cd YuE2-ROCm-Lab
cp lab.example.toml lab.toml            # paths of this machine; weights are fetched by you under their terms
export PYTHONPATH=$PWD/src              # or: pip install -e .

python -m yue2_lab doctor
python -m yue2_lab prepare && python -m yue2_lab lock

# pilot: one real request through U + S0..S4 (kept apart from the class means)
python -m yue2_lab plan --preset pilot --suite rx-pilot
python -m yue2_lab run --suite rx-pilot --stages U,S0,S1,S2,S3,S4 --resume
python -m yue2_lab score --suite rx-pilot --resume && python -m yue2_lab compare --suite rx-pilot
python -m yue2_lab vae-pair --suite rx-pilot --job S3-c-3f9a-s7900241-r0     # same latent, V0 vs V1

# class batch: 2 requests × 2 seeds × 5 levels = 20 steady records + U; then the hold-out
python -m yue2_lab plan --preset class --suite rx01
python -m yue2_lab run --suite rx01 --stages U,S0,S1,S2,S3,S4 --resume
python -m yue2_lab score --suite rx01 --resume && python -m yue2_lab compare --suite rx01 && python -m yue2_lab listen --suite rx01
python -m yue2_lab plan --preset holdout --suite rx-holdout
python -m yue2_lab run --suite rx-holdout --resume && python -m yue2_lab score --suite rx-holdout --resume
python -m yue2_lab compare --suite rx-holdout

python -m yue2_lab report --suite rx01
python -m yue2_lab test-notebooks --suite rx01 --reuse
python -m pytest -q && python -m yue2_lab export
jupyter lab notebooks
```

Analysis half only (no GPU needed): `pip install -e ".[dev]" && python -m pytest -q` — the ledger, matrix, planner, table and export-scan tests all run on a CPU.

Every GPU command takes an exclusive lock, so there is never a second GPU consumer; `--resume` continues a frozen plan without overwriting finished records. `bash scripts/run_all.sh rx01` runs the whole chain.

## Ledger and arithmetic

Each run keeps, outside the repository, `plan.json` (frozen and hashed), `manifest.json`, `receipts/`, `results.jsonl` (the steady records of one batch), `u_results.jsonl` (official U), `probes.jsonl` (cold start, amortisation, ablations), `attempts.jsonl` (every attempt, failures included), the quality tables and the listening index. Row fields of `results.jsonl`:

`suite, source="live", stage, case_id, seed, repeat, status, verified, truncated, wall_s, audio_s, peak_gib, per_pct, songbench, muq_mulan, allmusiccaps`, plus `runtime_id, base_revision, memory_method, timing_scope, eval_protocol`, constant over the ok rows of a file.

Paired differences take the intersection on `(case_id, seed, repeat)`: old time ÷ new time, weighted RTF ratio, mean seconds and GiB saved per run, and each quality metric with its own pair count; PER is reported in percentage points (new − old). No common samples, no difference; speed-ups over different ranges are never multiplied; small samples get no population confidence interval.

## Limits of these conclusions

- **One machine, one card**: RX 7900 XTX 24 GB, WSL2, ROCm 10.1, PyTorch 2.14 (ROCm build). Other cards, drivers or ROCm versions give other numbers; the method and the pinned revisions are in the repository.
- **Small sample**: the class batch is 2 requests × 2 seeds. The PER change from 9.3 % to 11.8 % is a signal that needs more samples and blind listening, not a statistical result; SongBench / MuQ-MuLan / AllMusicCaps are essentially flat.
- **Blind listening is not done**: the dual-player page and the export flow exist, but nobody has rated yet; the report says "not rated".
- **Memory numbers** are the reserved-memory high-water mark of the generation process (it keeps cache blocks from the warm-ups); the whole-card peak is listed separately.
- **Known failure**: S2g (step-by-step INT8 + graphs) hung the GPU at NAR velocity-graph capture on this host twice out of two; the hold-out request hits the 4096-token cap in every level and is reported as equal-work timing.
- **No weights**: the model weights are CC BY-NC 4.0 and are downloaded by you under their terms; lyrics, audio, latents and private receipts never leave the machine.

## Contributing, conduct, security

- [CONTRIBUTING.md](CONTRIBUTING.md) — development setup, the change rules (one topic per step, verifier before conclusions, keep failures), the notebook pipeline and the PR checklist.
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) — Contributor Covenant 2.1.
- [SECURITY.md](SECURITY.md) — how to report a vulnerability privately.
- [CHANGELOG.md](CHANGELOG.md) — releases and changes.

## Cite

See [CITATION.cff](CITATION.cff) (*Cite this repository* on GitHub exports BibTeX / APA).

## License

- **Code**: MIT ([LICENSE](LICENSE)).
- **Model weights** (YuE2-3B, the INT8 delta, the VAE): CC BY-NC 4.0, not redistributed; downloading means you accept their terms.
- **Evaluator**: WildSongBench and its models keep their own terms.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
