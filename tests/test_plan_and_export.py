"""Plan freezing, order balancing and the public-package scanner."""
import json
from pathlib import Path

import pytest

from yue2_lab import export, plan as plan_mod
from yue2_lab.config import LabConfig


def _cfg(tmp_path: Path) -> LabConfig:
    from test_stages_and_verify import _cfg as base
    return base(tmp_path)


def test_class_plan_has_twenty_steady_jobs(tmp_path):
    cfg = _cfg(tmp_path)
    p = plan_mod.build_plan(cfg, "rx01", "class")
    s_jobs = [j for j in p["jobs"] if j["stage"] != "U"]
    u_jobs = [j for j in p["jobs"] if j["stage"] == "U"]
    assert len(s_jobs) == 2 * 2 * 5 == 20
    assert len(u_jobs) == 2 and all(j["seed"] == 7900241 for j in u_jobs)   # official pipeline once per request
    assert len({j["job_id"] for j in p["jobs"]}) == 22
    assert all(j["mode"] == "steady" and j["warmup"] for j in s_jobs)
    assert all(j["repeat"] == 0 for j in s_jobs)
    assert p["warmup"] == {"mode": "same"}


def test_probe_presets_warm_up_too(tmp_path):
    """A -> B -> A needs A twice before B (first request, shape-stable repeat); ablation stages use the steady policy."""
    cfg = _cfg(tmp_path)
    stale = plan_mod.build_plan(cfg, "rx-stale", "stalecheck")
    assert [j["mode"] for j in stale["jobs"]] == ["alternate"] and stale["jobs"][0]["warmup"]
    assert stale["alternate"] == {"request": "warmup", "seed": 999001}
    abl = plan_mod.build_plan(cfg, "rx-abl", "ablation")
    assert {j["stage"] for j in abl["jobs"]} == {"S3a", "S2g"} and all(j["warmup"] for j in abl["jobs"])


def test_second_block_reverses_the_first(tmp_path):
    cfg = _cfg(tmp_path)
    p = plan_mod.build_plan(cfg, "rx01", "class", order_seed=7)
    blocks = {}
    for j in p["jobs"]:
        blocks.setdefault(j["block"], []).append(j["stage"])
    first = blocks[1][:5]
    second = blocks[2][:5]
    assert second == list(reversed(first))
    assert sorted(first) == ["S0", "S1", "S2", "S3", "S4"]


def test_plan_is_frozen_by_hash(tmp_path):
    cfg = _cfg(tmp_path)
    plan_mod.build_plan(cfg, "rx01", "pilot")
    path = cfg.run_dir("rx01") / "plan.json"
    data = json.loads(path.read_text())
    data["jobs"][0]["seed"] = 99
    path.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="modified"):
        plan_mod.load_plan(cfg, "rx01")


def test_resume_never_overwrites_finished_records(tmp_path):
    """A finished receipt short-circuits the job before anything touches the GPU."""
    cfg = _cfg(tmp_path)
    p = plan_mod.build_plan(cfg, "rx01", "pilot")
    job = plan_mod.job_from_dict(p["jobs"][1])
    receipt_dir = cfg.run_dir("rx01") / "receipts" / job.job_id
    receipt_dir.mkdir(parents=True)
    (receipt_dir / "receipt.json").write_text(json.dumps({"status": "ok", "wall_s": 1.0}))
    from yue2_lab import runner
    out = runner.run_s_job(cfg, job, p, idle_threshold_gib=None)
    assert out["wall_s"] == 1.0 and out["status"] == "ok"


def test_request_defaults_identical_for_u_and_s():
    d = plan_mod.build_plan.__globals__["REQUEST_DEFAULTS"]
    assert d["semantic_max_tokens"] == d["abc_max_tokens"] == 4096 and d["ode_steps"] == 32


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_export_whitelist_and_scan(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    _write(repo, "README.md", "# lab\nno private data here\n")
    _write(repo, "src/yue2_lab/x.py", "VALUE = 1\n")
    import nbformat
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell("print(1)", execution_count=3,
                                          outputs=[nbformat.v4.new_output("stream", text="secret output")])]
    _write(repo, "notebooks/00_model_and_machine.ipynb", nbformat.writes(nb))
    _write(repo, "runs/latest/results.jsonl", "{}")
    _write(repo, "lyrics.txt", "should not be exported")
    _write(repo, "audio.wav", "x")
    monkeypatch.setattr(export, "REPO_ROOT", repo)
    report = export.export(cfg=None, out_dir=tmp_path / "dist")
    names = set(report["files"])
    assert "README.md" in names and "src/yue2_lab/x.py" in names and "notebooks/00_model_and_machine.ipynb" in names
    assert not any(n.startswith(("runs", "lyrics", "audio")) for n in names)
    assert report["passed"], report["hits"]
    import zipfile
    with zipfile.ZipFile(report["zip"]) as zf:
        nb = json.loads(zf.read("YuE2-ROCm-Lab/notebooks/00_model_and_machine.ipynb"))
        assert nb["cells"][0]["outputs"] == [] and nb["cells"][0]["execution_count"] is None


def test_scan_catches_private_material(tmp_path):
    # fabricated lines for the test only (never reuse a real request line here: the export
    # scan would then rightly flag this file)
    lyric_a, lyric_b = "Kettles whistling up the stairs", "Yellow umbrellas everywhere"
    cfg = tmp_path / "req"
    cfg.mkdir()
    (cfg / "case.json").write_text(json.dumps({"lyrics": "[Verse]\n" + lyric_a + "\n" + lyric_b}))
    from yue2_lab.config import LabConfig as C
    class Fake:
        requests_dir = cfg
    lines = export.private_lines(Fake())
    assert lyric_a in lines and "[Verse]" not in lines
    assert "private lyric/style line" in export.scan_text("a.md", "song: " + lyric_a, lines)
    home = "/ho" + "me/somebody/x"                      # assembled so this file itself stays clean
    win = "C:" + "\\Users\\Somebody\\x"
    assert "private absolute path" in export.scan_text("a.py", "open('" + home + "')", [])
    assert "private absolute path" in export.scan_text("a.py", win, [])
    assert "private absolute path" not in export.scan_text("a.py", "C:" + "\\Users\\Public\\yue2_lab", [])
    fake_token = "hf_" + "Abcdefghijklmnopqrstuvwxyz1234"
    assert "secret-like token" in export.scan_text("a.md", fake_token, [])
    assert "long integer run (token ids?)" in export.scan_text("a.json", "[" + ",".join(str(151000 + i) for i in range(40)) + "]", [])
    assert export.scan_text("a.md", "clean text", lines) == []
