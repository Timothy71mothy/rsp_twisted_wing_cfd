# Passive Twisted-Wing Wind Deflector — 3D CFD

An exploratory computational study of a passive twisted-wing wind deflector in a landscaped outdoor domain. The elevated configuration (`open_twist`) is compared with a shade-only baseline (`shaded_baseline`), an earlier twisted-wing geometry (`twist`), and a reverse-swept variant (`reverse_twist`). The v27 archive includes parametric geometry, numerical fields, source code, visualization scripts and run logs. The site reference is Robert Street Park, Toronto; its photograph is used to approximate the computational geometry rather than as a surveyed model. See [original numerical run notes](README.original.md).

![Archived wide airflow render](03_3d_open_twist_wide.png)

## Quick start

Run from the repository root. A Python virtual environment is recommended. Linux/Ubuntu is the easiest environment for the original CAD renderer (it uses DejaVu fonts and VTK offscreen rendering); other platforms may require font-path changes. On headless Linux, VTK may require EGL or an X server (for example `xvfb-run -a`).

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The archive includes all four saved 3,000-step mean fields and both selected geometry meshes. To reproduce post-processing **without rerunning the CFD**:

```sh
python evaluate.py
python plots.py
python trace_case.py open_twist
python render.py open_twist
python solidworks_views.py
```

To independently rerun both selected variants, replacing their stored `.npz` files:

```sh
python -c "from run import solve; solve('open_twist',3000); solve('reverse_twist',3000)"
```

To rerun all four cases instead of using archived reference fields:

```sh
python -c "from run import solve; [solve(k,3000) for k in ['shaded_baseline','twist','open_twist','reverse_twist']]"
python evaluate.py
python plots.py
python trace_case.py open_twist
python render.py open_twist
python trace_case.py reverse_twist
python render.py reverse_twist
```

`python design.py` regenerates the parametric GLB meshes, including screening variants; this overwrites existing same-named meshes. The archived GLBs were preserved from v26. Use the archived mesh for exact historical rendering. `vanes.glb` is an inherited import dependency of `shade_geometry.py`, not a feature in the selected design. Keep it present. Do not invoke `python run.py open_twist` for a matched 3,000-step comparison: its original CLI defaults to 2,400 steps. `lbm_core.py` also contains older demonstration cases; the v27 entry point is `run.solve`.

## Numerical model

- D3Q19 BGK lattice Boltzmann, 132 × 82 × 19 cells (205,656), spacing 0.60 m; relaxation time 0.61 in lattice units.
- Photo coordinates: x points inward/north, y eastward along Sussex, z upward. Assumed photo scale 0.0524 m/pixel.
- Prescribed nominal flow transitions from 8 m/s along Sussex to 1.5 m/s sheltered, with 0.14 power-law vertical shear relative to 5 m. Sinusoidal gust ±13%, period 3 s. This is an assumed scenario, not measured site meteorology.
- Lattice reference speed 0.075 for 8 m/s; timestep 0.005625 s. Each archived 3,000-step case represents 16.875 s of model time, with 36 samples in the final 1,080 steps (every 30 steps).
- Collision relaxes distributions toward equilibrium; streaming transfers populations between neighboring cells; solid links bounce back. `run.bc` resets boundary distributions using a prescribed inlet/side flow and approximate outlet/top treatment. Trees and fabric use assumed damping, not resolved porous microstructure.
- The CAD blade is a thickened parametric Bézier-derived surface. Grid masks approximate the skin using a distance threshold of 0.58 grid cells; the narrow physical supports are likewise represented at grid scale. No bolt-scale geometry is resolved.
- `evaluate.py` computes signed x-directed flux through finite vertical planes, using common fluid cells across cases. The local plane is nearest x=16.6 m, y=14–29 m, z=0.6–3.0 m. Occupied region speed is the norm of the time-mean velocity, averaged within 2.2 m-radius cylinders at z=0.6–1.8 m. `trace_case.py` integrates steady streamlines in the archived time-mean field, not instantaneous particle trajectories.

## Archived comparison (3,000 steps each)

| Metric | Shade-only baseline | Elevated twisted wing | Reverse-swept twisted wing |
|---|---:|---:|---:|
| Local signed inward flux (m³/s) | 18.068 | 23.748 | 22.619 |
| Sussex bench speed (m/s) | 0.291 | 0.316 | 0.370 |
| Lower bench speed (m/s) | 0.159 | 0.178 | 0.178 |
| Existing shaded seating speed (m/s) | 0.096 | 0.104 | 0.102 |
| Playground speed (m/s) | 0.216 | 0.225 | 0.223 |
| Four-target mean speed (m/s) | 0.190 | 0.206 | 0.219 |

Elevated wing: +31.43% local signed inward flux relative to shade-only baseline, but only +0.0151 m/s mean occupied speed. The reverse-swept variant yields higher mean occupied speed and Sussex bench speed. The elevated wing is not superior for every metric. These are modeled values, not observed site outcomes.

## Visualization outputs

| Output | Generator |
|---|---|
| `03_3d_open_twist_wide.png` | `python render.py open_twist` |
| `open_twist_iso.png` | `python solidworks_views.py` |
| `open_twist_reverse.png` | `python solidworks_views.py` |
| `02_open_twist_diagnostics.png` | `python plots.py` |
| `03_3d_open_twist_detail.png` | `python render.py open_twist` |
| `01_comparison.png` | `python plots.py` |

The airflow figures are visualizations of archived numerical fields. The geometry figures are shaded mesh renders. Both retain the original modeling assumptions and limitations.

## Files

- `design.py`, `old_design.py`, `shade_geometry.py`: geometry and mask generation.
- `lbm_core.py`, `run.py`: numerical solver and case runner.
- `evaluate.py`, `metrics.csv`, `metrics.json`, `geometry_checks.json`: post-processing and outputs.
- `trace_case.py`, `tracks_*.npz`: streamline integration and trajectories in the mean field.
- `plots.py`, `render.py`, `render_cad.py`, `solidworks_views.py`: figure generators.
- `*.glb`: triangulated geometry in metres (not native SolidWorks or manufacturing CAD).
- `*.npz`: archived vector fields and numerical data; `rerun.log`: original two selected-case run log.
- `park.jpg`: original site-image reference; source/redistribution rights must be verified before making the repository public.
- `VERIFICATION.md`: checks carried out on the recovered archive.

## Limitations and responsible use

Coarse, high-effective-viscosity, unvalidated CFD; surrounding buildings are not explicitly resolved. No mesh/time-step independence, field measurement validation, thermal/UTCI calculation, tracer/air-age analysis or structural safety assessment. Signed plane flux is not whole-park ventilation or street-origin-only air. RMS includes the imposed gust and transient changes; it is not measured atmospheric turbulence. The geometry uses a photo-derived site and approximate foliage; it cannot establish tree/root, underground utility, accessibility, playground clearance, foundations or regulatory compliance. No construction or cooling-performance guarantee follows from this analysis.