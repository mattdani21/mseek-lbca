# Goal

Stand frozen as the immutable published artefact of the LBCA dissertation research

## Roadmap

### M1 — Archive integrity

- [ ] Verify the repo tree matches the dissertation Appendix A repository map and reproduction instructions (`thesis/dissertation.md`)
- [ ] Record content checksums (e.g. `sha256sum`) for the artefact files and the published result figures in a manifest
- [ ] Confirm `.gitignore` and the commit history keep the artefact clean and reproducible (single published commit, no checkpoints or run outputs committed)
- [ ] Confirm the frozen status: no further experiments, model runs, or code changes are accepted into this repo
- *Definition of done:* the artefact can be verified byte-for-byte against a documented manifest, and the freeze is explicit in the repo docs.

### M2 — DOI and citation

- [ ] Register a DOI for the artefact (e.g. via Zenodo) linked to this repository
- [ ] Add `CITATION.cff` naming the artefact, the dissertation (Matthew Hendricks, MSc Big Data Technologies, University of East London), and the DOI
- [ ] Reference the DOI from `README.md` and from the dissertation's appendix
- *Definition of done:* the artefact is citable by DOI and the citation file is present at the repo root.

### M3 — Artifact links and README polish

- [ ] Link the parent research repo (mSeek) and the dissertation record from `README.md`
- [ ] Ensure the results figures in `docs/assets/` are referenced and render in the README (frontier, NIAH heatmap)
- [ ] State the headline result and its bounds in one place, including the honest negative findings (multi-hop vs trained SWA, 2.0–2.4× decode slowdown) exactly as the README already reports them
- *Definition of done:* a reader can reach the dissertation, the DOI, the parent repo, and all result assets from this repo's README.

### M4 — Freeze governance

- [ ] Add an explicit frozen-status note (e.g. a short `CONTRIBUTING.md` or README banner) stating that this repo accepts documentation/hygiene changes only — no code, training, or experiment changes
- [ ] Keep the test suite green as the integrity check for any documentation change (`python3 -m pytest`)
- *Definition of done:* the freeze is documented and enforceable, and any future change is provably docs-only.

## Out of scope

Any further experiments, training runs, model changes, or result updates — the scientific record is closed by design (single commit `485992d`, published 26 July 2026).
