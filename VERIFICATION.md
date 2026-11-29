# Numerical archive verification — November 28, 2026

The v27 numerical archive retains the original source code and numerical data byte-for-byte. `README.original.md` preserves the historical run notes.

Checks in a separate temporary directory:

- Loaded all four stored velocity fields: shape `(3, 132, 82, 19)`, steps=3000, dt=0.005625 s, all mean values finite.
- Executed `from run import solve; solve('open_twist',60)` on the original code and dependencies. Finished with finite mean field. This is a smoke test only, not a full reproduction or validation.
- Recomputed `evaluate.py` from the four archived fields: maximum absolute difference in numeric metrics from archived `metrics.json` was exactly 0.
- Executed `python trace_case.py open_twist`: all 287 saved trajectories matched the archived arrays exactly.
- Did not rerun the full 3,000-step cases or re-render all figures during this recovery; historical `rerun.log` records the original two complete selected-case simulations. This is software/data provenance verification, not a physical validation study.

See `requirements-verified.txt` for the current environment. The original simulation environment was not recorded in the archive.
