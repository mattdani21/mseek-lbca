# State

## Current state

Frozen published artefact of the LBCA dissertation research: a single clean commit (`485992d` "publish clean LBCA research artefact", 26 July 2026) containing the research code (`lbca/`), acceptance tests (`tests/`, 13 files), run scripts (`scripts/`), architecture spec (`architecture.md`), and study guides (`docs/`). The README reports the full four-arm frontier (dense / LBCA / SWA zero-shot / SWA trained) across 4K–64K with a separate 128K NIAH extension, including the honest negative findings: LBCA is 2.0–2.4× slower than dense attention and underperforms a trained equal-memory sliding-window baseline on multi-hop retrieval. No open issues.

## Broken / incomplete

- Nothing is broken or incomplete by design — the repo is deliberately frozen. The scientific record is closed; only documentation/preservation hygiene changes are acceptable.
- No CI workflow is present; `pytest` with the `real_model`/`gpu` markers deselected by default is the integrity check.
- No DOI/citation file yet (see GOAL.md M2).

## Blockers

- None — the freeze is intentional. Real-model tests additionally need CUDA + Hugging Face Hub access, which is not part of the default environment.

## Test command

```bash
python3 -m pytest
```

`pytest.ini` defaults to `-m "not real_model"`; GPU-gated suites (`-m real_model`, `-m gpu`) are not runnable in the default environment.

## Run command

n/a — frozen artefact; no experiments or runs are performed on this repo.
