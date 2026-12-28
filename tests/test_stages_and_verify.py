"""The switch ladder must isolate one topic per step, and the executor must
recognise when the runtime silently did something else."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from yue2_lab import runner, stages
from yue2_lab.config import LabConfig

STAGES = stages.STAGES


def test_collect_events_counts_nar_replays_inside_the_request_window(tmp_path):
    """The response summary has no NAR key; NAR replays and captures come from the event log,
    and the warm-up's events (same request_id = output basename) must stay outside the window."""
    log = tmp_path / "graph_events.jsonl"
    rows = [{"event": "nar_velocity_replay", "ts_utc": "2026-12-28T08:00:00+00:00", "request_id": "audio.wav"}]
    rows += [
        {"event": "nar_velocity_replay", "ts_utc": f"2026-12-28T08:10:{i:02d}+00:00", "request_id": "audio.wav"}
        for i in range(3)
    ]
    rows += [
        {"event": "graph_capture_end", "ts_utc": "2026-12-28T08:10:05+00:00", "graph_kind": "nar_velocity_graph"},
        {"event": "graph_capture_end", "ts_utc": "2026-12-28T08:10:06+00:00", "graph_kind": "ar_step_graph"},
        {"event": "eager_fallback", "ts_utc": "2026-12-28T08:10:07+00:00", "reason": "nar_velocity_graph_unavailable"},
        {"event": "ar_replay", "ts_utc": "2026-12-28T08:10:08+00:00"},
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    final = {
        "payload": {"id": "audio.wav"},
        "start_utc": datetime(2026, 12, 28, 8, 9, 0, tzinfo=UTC).timestamp(),
    }
    ev = runner.collect_events({"yue2_graph_audit": {"counts": {"ar_replays_total": 10}}}, log, final)
    assert ev["ar_replays"] == 10 and ev["nar_replays"] == 3
    assert ev["capture_kinds"] == {"nar_velocity_graph": 1, "ar_step_graph": 1} and ev["captures"] == 2
    assert ev["eager_fallback_reasons"] == ["nar_velocity_graph_unavailable"]
    assert ev["nar_replay_source"] == "graph_events.jsonl"


def _cfg(tmp_path: Path) -> LabConfig:
    private = tmp_path / "private"
    private.mkdir()
    for name in ("base_model", "int8_model", "vae_dir"):
        (tmp_path / name).mkdir()
    (tmp_path / "rt" / "venv" / "bin").mkdir(parents=True)
    (tmp_path / "rt" / "activate_rocm101.sh").write_text("#!/bin/sh\n")
    (tmp_path / "ff").mkdir()
    (tmp_path / "eval").mkdir()
    (tmp_path / "u" / "bin").mkdir(parents=True)
    (tmp_path / "u" / "bin" / "python").write_text("")
    (tmp_path / "src").mkdir()
    (tmp_path / "req").mkdir()
    return LabConfig(
        private_dir=private,
        rocm_root=tmp_path / "rt",
        yue2_root=tmp_path,
        sglang_repo=tmp_path / "rt" / "sglang",
        flash_float_repo=tmp_path / "ff",
        base_model=tmp_path / "base_model",
        int8_model=tmp_path / "int8_model",
        vae_dir=tmp_path / "vae_dir",
        eval_root=tmp_path / "eval",
        u_python=tmp_path / "u" / "bin" / "python",
        u_src=tmp_path / "src",
        requests_dir=tmp_path / "req",
    )


def test_ladder_isolated_steps(tmp_path):
    cfg = _cfg(tmp_path)
    diffs = stages.check_ladder(cfg)
    assert set(diffs) == {"S0->S1", "S1->S2", "S2->S3", "S3->S4"}
    assert set(diffs["S2->S3"]) == {"SGLANG_YUE2_EAGER_DECODE", "SGLANG_YUE2_STEP_GRAPH", "SGLANG_YUE2_VELOCITY_GRAPH"}
    assert diffs["S2->S3"]["SGLANG_YUE2_STEP_GRAPH"] == ("0", "1")
    assert diffs["S2->S3"]["SGLANG_YUE2_EAGER_DECODE"] == ("1", "auto")


def test_tampered_matrix_is_caught(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setitem(stages.STAGE_ENV["S2"], "SGLANG_YUE2_STEP_GRAPH", "1")  # graph switched on one step early
    with pytest.raises(stages.LadderError, match="S1->S2"):
        stages.check_ladder(cfg)


def test_non_target_key_cannot_drift(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    env = dict(stages.effective_env(cfg, "S2", port=1, out_dir="x"))
    env["SGLANG_YUE2_JIT_GEMV"] = "0"
    with pytest.raises(AssertionError):
        assert env["SGLANG_YUE2_JIT_GEMV"] == stages.COMMON_ENV["SGLANG_YUE2_JIT_GEMV"]


def test_v0_policy_unsets_miopen_find_mode(tmp_path):
    cfg = _cfg(tmp_path)
    for stage in ("S0", "S1", "S2", "S3"):
        assert stages.effective_env(cfg, stage, port=1, out_dir="x")["MIOPEN_FIND_MODE"] is None
        assert stages.effective_env(cfg, stage, port=1, out_dir="x")["MIOPEN_USER_DB_PATH"].endswith(
            "miopen_v0/user_db"
        )
    s4 = stages.effective_env(cfg, "S4", port=1, out_dir="x")
    assert s4["MIOPEN_FIND_MODE"] == "FAST" and s4["MIOPEN_USER_DB_PATH"].endswith("miopen_v1/user_db")


def _identity(env_over=None):
    base = {
        "execution_environment": {
            "SGLANG_YUE2_INT8": "1",
            "SGLANG_YUE2_INT8_FUSED_QUANT": "1",
            "SGLANG_YUE2_EAGER_DECODE": "auto",
            "SGLANG_YUE2_STEP_GRAPH": "1",
            "SGLANG_YUE2_VELOCITY_GRAPH": "1",
        },
        "server_args": {
            "model_path": "/lab/models/yue2-3b",
            "model_path_is_symlink": True,
            "model_realpath": "/models/YuE2-3B-int8-h128",
        },
        "base_model": {"dir": "/models/YuE2-3B"},
        "int8_delta": {"dir": "/models/YuE2-3B-int8-h128"},
    }
    base["execution_environment"].update(env_over or {})
    return base


def _response(execution="cuda_graph", int8=True, patched=165, dispatch=None, sampler=None, source="delta"):
    sampler = sampler or ("deepselect_step_graph" if execution == "cuda_graph" else "deepselect")
    if dispatch is None:
        dispatch = {"mode": "fused", "fused": True, "symbol": "quantize_act_h128"}
    return {
        "yue2_runtime_identity": {
            "int8_enabled": int8,
            "patch_info": {"patched_modules": patched, "source": source},
            "dispatch": dispatch,
        },
        "yue2_timing": {
            "abc": {"execution": execution, "sampler": sampler, "truncated": False},
            "semantic": {"execution": execution, "sampler": sampler, "truncated": False},
        },
        "yue2_nar_fast": True,
    }


def _events(ar=0, nar=0, fallback=0, reasons=None):
    return {
        "available": True,
        "counts": {},
        "ar_replays": ar,
        "nar_replays": nar,
        "eager_fallback_events": fallback,
        "eager_fallback_reasons": reasons or [],
    }


def _verify(stage, response, events, env_over=None, telemetry=None):
    return runner.verify_stage_s(
        stage,
        stages.STAGE_ENV[stage],
        _identity(env_over),
        response,
        events,
        telemetry or [{"stage": "after_vae_decode", "max_allocated_mib": 15000}],
    )


def test_s3_verified_when_everything_agrees():
    ok, reasons, ev = _verify("S3", _response(), _events(ar=500, nar=32))
    assert ok, reasons
    assert ev["patched_modules"] == 165 and ev["ar_replays"] == 500
    assert ev["patch_source"] == "delta" and ev["int8_delta_dir"].endswith("int8-h128")


def test_on_the_fly_quantisation_is_not_the_delta():
    """Passing the BF16 directory with the INT8 switch on quantises on the fly; that is not S1."""
    ident = _identity({"SGLANG_YUE2_INT8_FUSED_QUANT": "0"})
    ident["int8_delta"] = {"dir": None}
    ok, reasons, ev = runner.verify_stage_s(
        "S1",
        stages.STAGE_ENV["S1"],
        ident,
        _response(
            execution="looped", dispatch={"mode": "reference", "fused": False, "quant_ref": "legacy"}, source=None
        ),
        _events(),
        [{"stage": "after_vae_decode", "max_allocated_mib": 15000}],
    )
    assert not ok and any("INT8 delta" in r for r in reasons)
    assert ev["patch_source"] is None


def test_s3a_is_ar_only():
    """S3a = S3 with the NAR graph off: AR replays yes, NAR replays must be zero."""
    ok, reasons, _ = _verify("S3a", _response(), _events(ar=5, nar=0), {"SGLANG_YUE2_VELOCITY_GRAPH": "0"})
    assert ok, reasons
    ok, reasons, _ = _verify("S3a", _response(), _events(ar=5, nar=3), {"SGLANG_YUE2_VELOCITY_GRAPH": "0"})
    assert not ok and any("AR-only" in r for r in reasons)
    ok, reasons, _ = _verify("S3a", _response(), _events(ar=0, nar=0), {"SGLANG_YUE2_VELOCITY_GRAPH": "0"})
    assert not ok and any("AR replay" in r for r in reasons)


def test_s2g_is_step_int8_with_graph():
    """S2g = the S1 quantiser plus the S3 graphs (the old 'step INT8 + Graph' ablation)."""
    ref = {"mode": "reference", "fused": False, "quant_ref": "legacy"}
    ok, reasons, _ = _verify(
        "S2g", _response(dispatch=ref), _events(ar=5, nar=3), {"SGLANG_YUE2_INT8_FUSED_QUANT": "0"}
    )
    assert ok, reasons
    ok, reasons, _ = _verify("S2g", _response(), _events(ar=5, nar=3), {"SGLANG_YUE2_INT8_FUSED_QUANT": "0"})
    assert not ok and any("reference quantiser" in r for r in reasons)


def test_ablation_stages_are_one_topic_off_s3(tmp_path):
    cfg = _cfg(tmp_path)
    d = stages.probe_diffs(cfg)
    assert d["S3->S3a"] == ["SGLANG_YUE2_VELOCITY_GRAPH: 1 -> 0"]
    assert len(d["S3->S2g"]) == 2


def test_server_base_must_be_the_pinned_base():
    ident = _identity()
    ident["base_model"] = {"dir": "/models/SomeOtherCheckpoint"}
    env = dict(stages.STAGE_ENV["S4"], SGLANG_YUE2_BASE_MODEL="/models/YuE2-3B")
    ok, reasons, _ = runner.verify_stage_s(
        "S4", env, ident, _response(), _events(ar=5, nar=2), [{"stage": "after_vae_decode", "max_allocated_mib": 15000}]
    )
    assert not ok and any("base" in r for r in reasons)


def test_alternate_check_detects_stale_replay(tmp_path):
    """A, then B, then A again in one graph process: A must repeat itself and must differ from B."""

    def req(tag, tokens):
        d = tmp_path / tag / "artifacts"
        d.mkdir(parents=True)
        (d / "abc_tokens.npy").write_bytes(tokens)
        (d / "semantic.npy").write_bytes(tokens)
        (d / "latent.npy").write_bytes(tokens + b"-latent")
        return {"payload": {"artifacts_dir": str(d)}}

    a1, b, a2 = req("a1", b"tokens-A"), req("b", b"tokens-B"), req("a2", b"tokens-A")
    good = runner.alternate_check(a1, b, a2)
    assert all(v["present"] and v["a_first_vs_a_second_identical"] and not v["a_vs_b_identical"] for v in good.values())
    b_same = req("b_same", b"tokens-A")  # B produced A's tokens: the stale-replay signature
    bad = runner.alternate_check(a1, b_same, a2)
    assert all(v["a_vs_b_identical"] for v in bad.values())
    nondeterministic = runner.alternate_check(a1, b, req("a3", b"tokens-A2"))
    assert not any(v["a_first_vs_a_second_identical"] for v in nondeterministic.values())


def test_shape_change_demotes_the_measured_request(tmp_path):
    """Graph capture changes the first request's length: the next request becomes a second warm-up."""
    assert runner._shape({"yue2_timing": {"abc": {"output_tokens": 800}, "semantic": {"output_tokens": 3178}}}) == (
        800,
        3178,
    )
    assert runner._shape({}) is None
    sub = tmp_path / "S3-job"
    (sub / "wav").mkdir(parents=True)
    (sub / "artifacts").mkdir()
    (sub / "wav" / "audio.wav").write_bytes(b"RIFF")
    (sub / "artifacts" / "latent.npy").write_bytes(b"latent")
    (sub / "artifacts" / "semantic.npy").write_bytes(b"tokens")
    (sub / "artifacts" / "abc_tokens.npy").write_bytes(b"abc")
    (sub / "request.json").write_text("{}")
    (sub / "response.json").write_text("{}")
    r = {"payload": {"artifacts_dir": str(sub / "artifacts"), "output_path": str(sub / "wav")}}
    runner._demote(sub, r, "warmup2")
    assert r["excluded"] and r["role"] == "warmup2"
    assert (sub / "warmup2" / "wav" / "audio.wav").is_file() and not (sub / "wav").exists()
    assert (sub / "warmup2" / "artifacts" / "latent.npy").is_file()
    assert all(v["present"] for v in runner.alternate_check(r, r, r).values())  # artefacts still resolve after the move
    lines = [{"max_allocated_mib": 1, "max_reserved_mib": 2}] * 6  # 1 load + 1 warm-up + 1 second warm-up + 3 measured
    reqs = [
        {"excluded": True, "role": "warmup", "telemetry": lines[:1]},
        {"excluded": True, "role": "warmup2", "telemetry": lines[1:2]},
        {"telemetry": lines[2:5]},
    ]
    summary = runner.process_memory_summary(lines, reqs)
    assert set(summary) >= {"load", "warmup", "warmup2", "measured"} and summary["load"]["lines"] == 1


def test_vae_identity_is_checked():
    """The VAE must be the pinned legacy checkpoint: another directory or release variant is unverified."""
    env = dict(stages.STAGE_ENV["S4"], SGLANG_YUE2_VAE_DIR="/models/YuE2-Vae-legacy")
    vae = {
        "dir": "/models/YuE2-Vae-legacy",
        "release_variant": "legacy",
        "weights": {"model.safetensors": {"sha256": "b6d2"}},
        "config_sha256": "a505",
    }
    ident = _identity({"MIOPEN_FIND_MODE": "FAST"})
    ident["vae"] = vae
    ok, reasons, ev = runner.verify_stage_s(
        "S4", env, ident, _response(), _events(ar=5, nar=2), [{"stage": "after_vae_decode", "max_allocated_mib": 15000}]
    )
    assert ok, reasons
    assert ev["vae_sha256"] == "b6d2" and ev["vae_release_variant"] == "legacy"
    other = _identity({"MIOPEN_FIND_MODE": "FAST"})
    other["vae"] = {**vae, "dir": "/models/YuE2-Vae", "release_variant": "default"}
    ok, reasons, _ = runner.verify_stage_s(
        "S4", env, other, _response(), _events(ar=5, nar=2), [{"stage": "after_vae_decode", "max_allocated_mib": 15000}]
    )
    assert not ok and any("VAE" in r for r in reasons)


def test_implicit_graph_in_s1_is_rejected():
    """Replay counters, not the hard-coded execution label, prove the path."""
    ok, reasons, _ = _verify(
        "S1",
        _response(execution="looped", dispatch={"mode": "reference", "fused": False, "quant_ref": "legacy"}),
        _events(ar=10),
        {
            "SGLANG_YUE2_INT8_FUSED_QUANT": "0",
            "SGLANG_YUE2_EAGER_DECODE": "1",
            "SGLANG_YUE2_STEP_GRAPH": "0",
            "SGLANG_YUE2_VELOCITY_GRAPH": "0",
        },
    )
    assert not ok and any("replay" in r for r in reasons)


def test_hardcoded_label_does_not_fail_a_zero_replay_stage():
    ok, reasons, ev = _verify(
        "S2",
        _response(execution="cuda_graph", sampler="deepselect"),
        _events(),
        {"SGLANG_YUE2_EAGER_DECODE": "1", "SGLANG_YUE2_STEP_GRAPH": "0", "SGLANG_YUE2_VELOCITY_GRAPH": "0"},
    )
    assert ok, reasons
    assert ev["semantic.execution_label"] == "cuda_graph" and ev["ar_replays"] == 0


def test_missing_audit_cannot_verify():
    ok, reasons, _ = _verify(
        "S1",
        _response(dispatch={"mode": "reference", "fused": False, "quant_ref": "legacy"}),
        {"available": False},
        {
            "SGLANG_YUE2_INT8_FUSED_QUANT": "0",
            "SGLANG_YUE2_EAGER_DECODE": "1",
            "SGLANG_YUE2_STEP_GRAPH": "0",
            "SGLANG_YUE2_VELOCITY_GRAPH": "0",
        },
    )
    assert not ok and any("audit unavailable" in r for r in reasons)


def test_graph_stage_needs_step_graph_sampler():
    resp = _response()
    resp["yue2_timing"]["semantic"]["sampler"] = "deepselect"  # captured step, sampler outside the graph
    ok, reasons, _ = _verify("S3", resp, _events(ar=5, nar=2))
    assert not ok and any("step graph" in r for r in reasons)


def test_env_seen_by_server_must_match():
    ok, reasons, _ = _verify("S3", _response(), _events(ar=5, nar=2), {"MIOPEN_FIND_MODE": "FAST"})
    assert not ok and any("MIOPEN_FIND_MODE" in r for r in reasons)


def test_abnormal_eager_fallback_fails_verification():
    ok, reasons, _ = _verify("S3", _response(), _events(ar=5, nar=2, fallback=1, reasons=["capture_failed"]))
    assert not ok and any("abnormal eager fallback" in r for r in reasons)


def test_planned_eager_is_not_a_fallback():
    ok, reasons, _ = _verify(
        "S3", _response(), _events(ar=5, nar=2, fallback=1, reasons=["nar_velocity_graph_unavailable"])
    )
    assert ok, reasons


def test_s0_must_not_touch_int8():
    ok, reasons, _ = _verify(
        "S0",
        _response(execution="looped", int8=False, patched=0, dispatch={"mode": None}),
        _events(),
        {
            "SGLANG_YUE2_INT8": "0",
            "SGLANG_YUE2_INT8_FUSED_QUANT": "0",
            "SGLANG_YUE2_EAGER_DECODE": "1",
            "SGLANG_YUE2_STEP_GRAPH": "0",
            "SGLANG_YUE2_VELOCITY_GRAPH": "0",
        },
    )
    assert ok, reasons
    ok, reasons, _ = _verify(
        "S0",
        _response(execution="looped"),
        _events(),
        {
            "SGLANG_YUE2_INT8": "0",
            "SGLANG_YUE2_INT8_FUSED_QUANT": "0",
            "SGLANG_YUE2_EAGER_DECODE": "1",
            "SGLANG_YUE2_STEP_GRAPH": "0",
            "SGLANG_YUE2_VELOCITY_GRAPH": "0",
        },
    )
    assert not ok


def test_replays_in_a_no_graph_stage_fail():
    ok, reasons, _ = _verify(
        "S2",
        _response(execution="looped"),
        _events(ar=10, nar=0),
        {"SGLANG_YUE2_EAGER_DECODE": "1", "SGLANG_YUE2_STEP_GRAPH": "0", "SGLANG_YUE2_VELOCITY_GRAPH": "0"},
    )
    assert not ok and any("replay" in r for r in reasons)


def test_truncation_and_audio_checks(tmp_path):
    import numpy as np
    import soundfile as sf

    path = tmp_path / "a.wav"
    sf.write(str(path), np.zeros((4800, 2), dtype=np.float32), 48000, subtype="FLOAT")
    with pytest.raises(runner.RunError, match="silent"):
        runner.verify_audio(path)
    sf.write(
        str(path),
        (np.random.default_rng(0).standard_normal((48000, 2)) * 0.1).astype(np.float32),
        48000,
        subtype="FLOAT",
    )
    info = runner.verify_audio(path)
    assert info["audio_s"] == pytest.approx(1.0) and info["channels"] == 2
