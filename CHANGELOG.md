# Changelog

All notable changes to YuE2-ROCm-Lab are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-29

First public release. 一个公开版本；中文说明见 `README.md`。

### Added

- Five-level ladder on one Radeon RX 7900 XTX (gfx1100, WSL2, ROCm 10.1): `U` (official
  `YuE2Pipeline` at a pinned commit) and `S0` BF16 → `S1` H128 INT8 → `S2` fused HIP
  activation quantisation → `S3` HIP Graph replay → `S4` VAE with MIOpen `FAST` find.
- Runner that starts one isolated server process per record, warms up until the output
  shape is stable, measures, and verifies every level from three agreeing sources of
  evidence (server identity, response counters, memory telemetry).
- Ledger (`results.jsonl`, `u_results.jsonl`, `probes.jsonl`, `attempts.jsonl`) with a
  frozen, hashed plan, provenance and weight-identity constancy checks, paired
  differences on the common subset, and failures kept verbatim.
- Quality bridge to a frozen WildSongBench evaluator (PER, SongBench, MuQ-MuLan,
  AllMusicCaps); private blind dual-player listening page with exportable ratings.
- Same-latent VAE decode comparison (V0 default find vs V1 `FAST`), cold and warm.
- 12 progressive notebooks generated from one source with deterministic cell ids,
  executed from clean kernels by `yue2_lab test-notebooks`.
- Measured report generator (`docs/MEASURED_REPORT.md`, charts, README home tables in
  Chinese and English), whitelist ZIP export with a privacy scan, `doctor`, `lock`,
  `prepare`, `runtime_map.md`, `artifacts.lock`, `requirements.lock`.
- Test-suite (CPU only), `ruff` lint + format configuration, CI workflow, issue and
  pull-request templates, contributing guide, code of conduct, security policy.
- Measured class batch `rx01` (2 requests × 2 seeds × 5 levels + U, all verified and
  scored), a hold-out request, the S3a ablation, and a stale-replay check (A → B → A).

### Measured highlights (batch `rx01`, n = 4, steady state)

- Wait per song 127.0 s → 81.8 s (1.55×), weighted RTF 1.10 → 0.72, first request of a
  process 292 s → 76 s.
- No level saves memory: peak 21.4 GiB (S0) → 22.8 GiB (S4) of a 24 GB card.
- PER 9.26 % → 11.85 % with SongBench / MuQ-MuLan / AllMusicCaps essentially flat —
  a signal that needs more samples and blind listening, not a verdict.

### Known issues

- S2g (step-by-step INT8 + graphs) hangs the GPU engine during NAR velocity-graph
  capture on the reference host (2 of 2 attempts, LiveKernelEvent 141).
- The hold-out request reaches the 4096-token cap in every level; S3/S4 peak at
  23.19 GiB there.
- Blind listening has not been rated by anyone yet; the report says "not rated".

[0.1.0]: https://github.com/AIwork4me/YuE2-ROCm-Lab/releases/tag/v0.1.0
