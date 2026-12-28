# Security Policy　安全策略

## Supported versions　支持的版本

| Version / 分支 | Supported |
|---|---|
| `main` | ✅ |
| latest release tag (currently `v0.1.0`) | ✅ |
| older tags | ❌ |

## Reporting a vulnerability　如何报告

**Please do not open a public issue for security problems.**

Use GitHub's private vulnerability reporting: **Security → Report a vulnerability** on
<https://github.com/AIwork4me/YuE2-ROCm-Lab/security/advisories/new>. You will get an
acknowledgement within a few days and a fix or an explanation in a release or on `main`.

中文：请不要用公开 issue 报告安全问题。请使用仓库 **Security → Report a vulnerability**
的私密通道；我们会在几天内确认，并通过新版本或 `main` 分支修复。

## What counts　什么算安全问题

- Anything in this repository that could leak private material the lab handles by design:
  lyrics, request texts, generated audio, model weights, tokens, or local paths.
- Path handling in `yue2_lab prepare` / `export` / `listening` that writes outside the
  configured private directory.
- Dependency confusion or pinned-revision mismatches in `artifacts.lock` / `requirements.lock`.

Out of scope: the model weights themselves, the upstream YuE2 pipeline, SGLang and the
evaluator bundle — report those to their own projects. Note that the lab runs a local
generation server bound to `127.0.0.1` only; exposing it to a network is not supported.

## Scope of the code　代码的范围

This repository contains orchestration, measurement and teaching code only. It ships no
weights, no audio and no third-party source code (see `THIRD_PARTY_NOTICES.md`).
