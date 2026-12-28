"""Ledger contract: the same rules the companion analysis notebook enforces."""

import math

import pytest

from yue2_lab import ledger

STAGES = {"S0", "S1", "S2", "S3", "S4"}


def row(stage="S0", case="c-1", seed=1, repeat=0, **over):
    base = {
        "suite": "t",
        "source": "live",
        "stage": stage,
        "case_id": case,
        "seed": seed,
        "repeat": repeat,
        "status": "ok",
        "verified": True,
        "truncated": False,
        "wall_s": 100.0,
        "audio_s": 80.0,
        "peak_gib": 17.0,
        "per_pct": None,
        "songbench": None,
        "muq_mulan": None,
        "allmusiccaps": None,
    }
    base.update(over)
    return base


def test_ok_rows_validate():
    rows = [row(s) for s in sorted(STAGES)]
    assert ledger.validate_rows(rows, STAGES) is rows


def test_duplicate_pair_key_rejected():
    rows = [row(), row()]
    with pytest.raises(ledger.LedgerError, match="duplicate"):
        ledger.validate_rows(rows, STAGES)


def test_suites_cannot_mix():
    rows = [row(), row("S1", suite="other")]
    with pytest.raises(ledger.LedgerError, match="suites"):
        ledger.validate_rows(rows, STAGES)


def test_historical_rows_rejected():
    with pytest.raises(ledger.LedgerError, match="live"):
        ledger.validate_rows([row(source="historical")], STAGES)


def test_truncated_or_unverified_cannot_be_ok():
    with pytest.raises(ledger.LedgerError, match="truncated or unverified"):
        ledger.validate_rows([row(truncated=True)], STAGES)
    with pytest.raises(ledger.LedgerError, match="truncated or unverified"):
        ledger.validate_rows([row(verified=False)], STAGES)


def test_zero_duration_and_nan_rejected():
    with pytest.raises(ledger.LedgerError, match="positive"):
        ledger.validate_rows([row(audio_s=0)], STAGES)
    with pytest.raises(ledger.LedgerError, match="finite"):
        ledger.validate_rows([row(wall_s=math.nan)], STAGES)


def test_negative_per_rejected():
    with pytest.raises(ledger.LedgerError, match="PER"):
        ledger.validate_rows([row(per_pct=-0.1)], STAGES)


def test_non_ok_rows_need_reason():
    with pytest.raises(ledger.LedgerError, match="reason"):
        ledger.validate_rows([row(status="oom", verified=False, truncated=None, reason=None)], STAGES)
    assert ledger.validate_rows([row(status="oom", verified=False, truncated=None, reason="HIP OOM")], STAGES)


def test_provenance_must_be_constant():
    rows = [row(runtime_id="a"), row("S1", runtime_id="b")]
    with pytest.raises(ledger.LedgerError, match="runtime_id"):
        ledger.validate_rows(rows, STAGES)
    rows = [row(runtime_id="a"), row("S1")]
    with pytest.raises(ledger.LedgerError, match="runtime_id"):
        ledger.validate_rows(rows, STAGES)


def test_memory_tool_mixing_rejected():
    rows = [row(memory_method="torch reserved"), row("S1", memory_method="windows counter")]
    with pytest.raises(ledger.LedgerError, match="memory_method"):
        ledger.validate_rows(rows, STAGES)


def test_vae_identity_mixing_rejected():
    """S4 changes the decode policy only: a different VAE checkpoint in one row invalidates the file."""
    rows = [row(vae_sha256="vae-A"), row("S4", vae_sha256="vae-B")]
    with pytest.raises(ledger.LedgerError, match="vae_sha256"):
        ledger.validate_rows(rows, STAGES)
    with pytest.raises(ledger.LedgerError, match="base_model_sha256"):
        ledger.validate_rows([row(base_model_sha256="base-A"), row("S1", base_model_sha256="base-B")], STAGES)
    ledger.validate_rows([row(vae_sha256="vae-A"), row("S4", vae_sha256="vae-A")], STAGES)


def test_null_identity_rejected_but_absent_is_tolerated():
    """A null identity (old U rows) is a gap; the U worker reports no identity, so its rows carry no key at all."""
    with pytest.raises(ledger.LedgerError, match="vae_sha256"):
        ledger.validate_rows([row(vae_sha256="vae-A"), row("S4", vae_sha256=None)], STAGES)
    u = row("S4")  # stand-in for a U row: no identity keys
    for k in ledger.IDENTITY:
        u.pop(k, None)
    u["stage"] = "U"
    ledger.validate_rows([row(vae_sha256="vae-A"), u], STAGES | {"U"})
    with pytest.raises(ledger.LedgerError, match="vae_sha256"):  # an S row may not omit it
        ledger.validate_rows([row(vae_sha256="vae-A"), row("S1")], STAGES)


def test_repeat_counts_from_zero():
    with pytest.raises(ledger.LedgerError, match="zero"):
        ledger.validate_rows([row(repeat=1, case="x"), row(repeat=-1)], STAGES)


def test_upsert_replaces_and_sorts(tmp_path):
    path = tmp_path / "results.jsonl"
    ledger.upsert(path, row("S1", wall_s=50.0))
    ledger.upsert(path, row("S0", wall_s=60.0))
    ledger.upsert(path, row("S1", wall_s=55.0))
    rows = ledger.read_jsonl(path)
    assert [r["stage"] for r in rows] == ["S0", "S1"]
    assert rows[1]["wall_s"] == 55.0


def test_upsert_keeps_scores_of_a_rerecorded_row(tmp_path):
    """`run --resume` re-records finished jobs from their receipts; the scores attached by `score` must survive."""
    path = tmp_path / "results.jsonl"
    ledger.upsert(path, row("S1", wall_s=50.0))
    stored = ledger.read_jsonl(path)[0]
    stored.update(per_pct=7.5, songbench=6.4)
    ledger.upsert(path, stored)
    ledger.upsert(path, row("S1", wall_s=50.0))  # fresh row from the receipt: no scores yet
    again = ledger.read_jsonl(path)[0]
    assert again["per_pct"] == 7.5 and again["songbench"] == 6.4


def test_paired_uses_intersection_only():
    rows = [
        row("S0", case="a", wall_s=100, audio_s=100, peak_gib=18),
        row("S1", case="a", wall_s=80, audio_s=100, peak_gib=16),
        row("S0", case="b", wall_s=100, audio_s=100, peak_gib=18),
    ]
    p = ledger.paired(rows, "S0", "S1")
    assert p["n"] == 1 and p["missing_trial"] == 1
    assert p["speedup"] == pytest.approx(1.25)
    assert p["mem_saved_gib"] == pytest.approx(2.0)


def test_missing_scores_do_not_count_as_pairs():
    rows = [row("S0", per_pct=10.0, songbench=6.0), row("S1", per_pct=None, songbench=6.5)]
    p = ledger.paired(rows, "S0", "S1")
    assert p["per_delta_pp_n"] == 0 and p["per_delta_pp"] is None
    assert p["songbench_delta_n"] == 1 and p["songbench_delta"] == pytest.approx(0.5)


def test_weighted_rtf_definition():
    rows = [row("S0", case="a", wall_s=100, audio_s=100), row("S0", case="b", wall_s=300, audio_s=100)]
    s = ledger.summarize(rows, "S0")
    assert s["rtf"] == pytest.approx(2.0)  # (100+300) / (100+100), not the mean of 1.0 and 3.0
    assert s["sec_per_min"] == pytest.approx(120.0)
    assert s["peak_gib"] == 17.0  # max, not mean


def test_common_keys():
    rows = [row("S0", case="a"), row("S1", case="a"), row("S0", case="b")]
    assert ledger.common_keys(rows, ["S0", "S1"]) == {("a", 1, 0)}
