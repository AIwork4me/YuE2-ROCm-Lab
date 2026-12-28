"""Blind dual-player pages for the private listening test.

For every neighbouring pair (S0/S1, S1/S2, S2/S3, S3/S4 and S0/S4) and every
request/seed of a suite, the page shows two players labelled A and B. The
assignment is shuffled with a recorded seed, the version is revealed only
after the listener has rated the pair, and the same relative segments can be
played on both sides. Audio files are copied unchanged (no gain, no trimming);
the originals stay in the receipts. Ratings are kept in the browser until the
listener exports them as JSON; ``collect`` then summarises them. Without an
export the listening column stays "待试听".
"""

from __future__ import annotations

import hashlib
import html
import json
import random
import shutil
from pathlib import Path

from . import ledger
from .config import LabConfig
from .runner import sha256_file
from .stages import ADJACENT_PAIRS

PAIRS = (*ADJACENT_PAIRS, ("S0", "S4"))
QUESTIONS = [("lyrics", "歌词清楚度"), ("melody", "旋律连贯"), ("timbre", "音色"), ("backing", "伴奏与杂音")]
CHOICES = [("left", "左更好"), ("right", "右更好"), ("same", "相近"), ("unsure", "无法分辨")]


def build(cfg: LabConfig, suite: str) -> dict:
    rows = ledger.read_jsonl(cfg.run_dir(suite) / "results.jsonl")
    ok = [r for r in rows if r["status"] == "ok"]
    groups = sorted({ledger.key(r) for r in ok})
    out = cfg.listening_dir / suite
    audio = out / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    cards, mapping = [], {}
    for case_id, seed, repeat in groups:
        by_stage = {r["stage"]: r for r in ok if ledger.key(r) == (case_id, seed, repeat)}
        for a, b in PAIRS:
            if a not in by_stage or b not in by_stage:
                continue
            pair_id = f"{case_id}-s{seed}-{a}-{b}"
            order = [a, b]
            random.Random(int(hashlib.sha256(pair_id.encode()).hexdigest()[:8], 16)).shuffle(order)
            files = {}
            for label, stage in zip("AB", order):
                src = cfg.run_dir(suite) / "receipts" / by_stage[stage]["job_id"] / "audio.flac"
                if not src.is_file():
                    files = None
                    break
                # opaque file name: the URL must not reveal which stages are being compared
                dst = audio / (hashlib.sha256(pair_id.encode()).hexdigest()[:12] + f"-{label}.flac")
                if not dst.exists() or sha256_file(dst) != sha256_file(src):
                    shutil.copy2(src, dst)
                files[label] = {"file": f"audio/{dst.name}", "seconds": by_stage[stage]["audio_s"]}
            if not files:
                continue
            mapping[pair_id] = {
                "A": order[0],
                "B": order[1],
                "case_id": case_id,
                "seed": seed,
                "repeat": repeat,
                "jobs": {s: by_stage[s]["job_id"] for s in (a, b)},
            }
            cards.append({"id": pair_id, "case": case_id, "seed": seed, "files": files})
    (out / "mapping.private.json").write_text(json.dumps(mapping, indent=2))
    (out / "index.html").write_text(_page(suite, cards), encoding="utf-8")
    return {"pairs": len(cards), "page": str(out / "index.html")}


def collect(cfg: LabConfig, suite: str, ratings_path: Path | None = None) -> dict:
    """Summarise an exported ratings file: wins per step, or 'pending' without one."""
    path = ratings_path or cfg.listening_dir / suite / "listening_results.json"
    mapping = (
        json.loads((cfg.listening_dir / suite / "mapping.private.json").read_text())
        if (cfg.listening_dir / suite / "mapping.private.json").exists()
        else {}
    )
    if not path or not Path(path).is_file():
        return {"status": "待试听", "rated": 0, "pairs": len(mapping)}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for pair_id, rating in data.items():
        m = mapping.get(pair_id)
        if not m or not rating.get("answers"):
            continue
        step = "+".join(
            sorted(m.values() if False else [m["A"], m["B"]], key=lambda s: ("S0", "S1", "S2", "S3", "S4").index(s))
        )
        block = out.setdefault(step, {"pairs": 0, "new_better": 0, "old_better": 0, "same": 0, "unsure": 0})
        block["pairs"] += 1
        newer = (
            "S4"
            if "S4" in (m["A"], m["B"]) and step == "S0+S4"
            else max((m["A"], m["B"]), key=lambda s: ("S0", "S1", "S2", "S3", "S4").index(s))
        )
        older = min((m["A"], m["B"]), key=lambda s: ("S0", "S1", "S2", "S3", "S4").index(s))
        side = rating["answers"].get("overall")
        chosen = m.get(side.upper()) if side in ("left", "right") else None
        if chosen == newer:
            block["new_better"] += 1
        elif chosen == older:
            block["old_better"] += 1
        elif side == "same":
            block["same"] += 1
        else:
            block["unsure"] += 1
    return {
        "status": "已听评" if out else "待试听",
        "rated": sum(b["pairs"] for b in out.values()),
        "pairs": len(mapping),
        "by_step": out,
    }


def _side(label: str, f: dict) -> str:
    """One player column: the whole track plus jump buttons for the aligned segments."""
    file_arg = html.escape(json.dumps(f["file"]))
    buttons = "".join(
        f'<button data-start="{s}" data-end="{e}" onclick="seg(this,{s},{e},{file_arg})">{name}</button>'
        for name, s, e in _segments(f["seconds"])
    )
    return (
        f'<div class="side"><b>{label}</b><audio controls preload="metadata" src="{html.escape(f["file"])}"></audio>'
        f'<div class="segs">{buttons}</div></div>'
    )


def _page(suite: str, cards: list[dict]) -> str:
    questions = "".join(
        f'<label>{html.escape(q)}<select data-q="{qid}"><option value="">—</option>'
        + "".join(f'<option value="{v}">{html.escape(t)}</option>' for v, t in CHOICES)
        + "</select></label>"
        for qid, q in [*QUESTIONS, ("overall", "整体更喜欢")]
    )
    card_html = ""
    for c in cards:
        players = "".join(_side(label, f) for label, f in c["files"].items())
        card_html += (
            f'<section class="card" data-pair="{html.escape(c["id"])}"><h3>{html.escape(c["case"])} · seed {c["seed"]}</h3>'
            f'<div class="players">{players}</div><div class="form">{questions}'
            '<button onclick="reveal(this)">揭示版本</button><span class="verdict"></span></div></section>'
        )
    return f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>YuE2-ROCm-Lab 盲听 · {html.escape(suite)}</title>
<style>body{{font:15px system-ui;color:#173a48;background:#fcfbf6;margin:24px}}h1{{font-size:20px}}
.card{{border:1px solid #cdd9d8;border-radius:9px;padding:14px 16px;margin:14px 0}}.players{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}
.side audio{{width:100%}}.segs button,.form button{{margin:4px 4px 4px 0}}.form label{{display:inline-block;margin-right:14px}}
.verdict{{margin-left:12px;color:#a24826;font-weight:600}}.note{{color:#4b5f66}}#export{{position:fixed;right:24px;top:24px;padding:8px 12px}}</style></head>
<body><h1>YuE2-ROCm-Lab 盲听对照 · {html.escape(suite)}</h1>
<p class="note">每一组是同一请求、同一 seed 的两个版本，左右随机分配。先听整段或同一相对片段，记录判断，再点“揭示版本”。音量未做任何处理，原文件未改动。评分只保存在本浏览器，点右上角导出后交回。</p>
<button id="export" onclick="exportRatings()">导出听评 JSON</button>{card_html}
<script>
const KEY="yue2-lab-listening-{html.escape(suite)}";
function seg(btn,start,end,src){{const a=btn.parentElement.parentElement.querySelector("audio");a.src=src+"#t="+start;a.currentTime=start;a.play();a.ontimeupdate=()=>{{if(a.currentTime>=end)a.pause();}};}}
document.querySelectorAll("select[data-q]").forEach(s=>s.onchange=()=>save());
function answers(card){{const o={{}};card.querySelectorAll("select[data-q]").forEach(s=>{{if(s.value)o[s.dataset.q]=s.value}});return o;}}
function save(){{const all={{}};document.querySelectorAll(".card").forEach(c=>{{const a=answers(c);if(Object.keys(a).length)all[c.dataset.pair]=a}});localStorage.setItem(KEY,JSON.stringify(all));}}
function reveal(btn){{const card=btn.closest(".card");fetch("mapping.private.json").then(r=>r.json()).then(m=>{{const v=m[card.dataset.pair];btn.nextElementSibling.textContent="A = "+v.A+"（"+v.jobs[v.A]+"）  B = "+v.B+"（"+v.jobs[v.B]+"）";}});}}
function exportRatings(){{const data=localStorage.getItem(KEY)||"{{}}";const blob=new Blob([data],{{type:"application/json"}});const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="listening_results.json";a.click();}}
window.onload=()=>{{try{{const saved=JSON.parse(localStorage.getItem(KEY)||"{{}}");for(const[id,ans]of Object.entries(saved)){{const card=document.querySelector(`[data-pair="${{id}}"]`);if(card)for(const[q,v]of Object.entries(ans)){{const s=card.querySelector(`select[data-q="${{q}}"]`);if(s)s.value=v;}}}}}}catch(e){{}}}};
</script></body></html>"""


def _segments(seconds: float) -> list[tuple[str, int, int]]:
    seconds = float(seconds or 0)
    if seconds <= 0:
        return [("整段", 0, 0)]
    span = min(20.0, seconds)
    out = [("整段", 0, int(seconds))]
    for name, frac in (("开头", 0.0), ("中段", 0.5), ("后段", 0.8)):
        start = int(max(0.0, min(seconds - span, frac * seconds - span / 2)))
        out.append((name, start, int(min(seconds, start + span))))
    return out
