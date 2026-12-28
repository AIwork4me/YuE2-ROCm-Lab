<!-- Thank you. Keep this short; the checklist is what maintainers read first. 谢谢；保持简短，维护者先看检查单。 -->

## What this changes　改了什么

<!-- One topic per pull request. Which stage / probe / notebook / tool does it touch? -->

## The evidence　证据

<!-- A new or moved switch: `stages.STAGE_ENV` + `EXPECTED_ADJACENT_DIFF` updated and `check_ladder` passes.
     A new measurement or record: which test covers it?
     A docs-only change: say so. -->

- [ ] `ruff check src tests scripts && ruff format --check src tests scripts` pass
- [ ] `python -m pytest -q` passes (CPU is enough)
- [ ] Notebook content changed? I edited `src/yue2_lab/make_notebooks.py`, ran
      `python -c "from yue2_lab import make_notebooks as m; m.build_all()"`, and the
      regenerated notebooks carry no outputs.
- [ ] No private material: no absolute paths of my machine, lyrics, tokens, audio, receipts
      or weights in the diff (`python -m yue2_lab export` passes its scan).
- [ ] Failures, regressions and `unverified` records are kept and explained, not deleted.

## Checklist for measured claims　涉及实测结论时

<!-- Delete this section for docs-only changes. -->

- [ ] Numbers come from a run of this repository (`source="live"`), with the suite and job ids named.
- [ ] The verifier accepts the records (`python -m yue2_lab reverify --suite <suite>`).
- [ ] The sample size is stated next to every difference; no confidence claim on small samples.
