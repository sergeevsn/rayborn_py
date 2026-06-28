# BornRWI MVP

Ray-based Born toolkit with three modes:

- `model` - Born forward modelling
- `migrate` - Born adjoint migration
- `rwi` - iterative Born RWI loop

## Structure

- `core/` - computational kernel (`forward`, `adjoint`, `rwi`, optimizer, misfit)
- `seismic_io/` - array and SEG-Y I/O
- `cli.py` - command-line entrypoint
- `configs/` - example configs

## Install

```bash
pip install numpy scipy pyyaml
pip install segyio  # for SEG-Y input/output
pip install -e .
```

## Run

```bash
python cli.py model --config configs/example_model.yaml
python cli.py migrate --config configs/example_migrate.yaml
python cli.py rwi --config configs/example_rwi.yaml
```

### Realistic benchmark

```bash
python scripts/realistic_benchmark.py --preset quick --output-dir benchmarks/out/realistic_quick
python scripts/realistic_benchmark.py --preset full --output-dir benchmarks/out/realistic_full
```

Outputs:
- `report.json` with metrics (misfit drop, velocity RMSE, arrival-time RMSE)
- `history.json` with RWI iteration history
- `*.npy` arrays for true/init/final models and seismic cubes

### Visual-first workflow (forward -> migration)

```bash
python scripts/visual_checks.py --stage forward --out-dir benchmarks/out/visual_checks
python scripts/visual_checks.py --stage migration --out-dir benchmarks/out/visual_checks
```

The folder will contain PNG checks:
- `velocity_init_vs_migration_smooth.png`
- `forward_seismogram_3shots.png`
- `migration_model_vs_image.png`

## Aperture controls

Both forward and adjoint operators support two aperture constraints from config:

```yaml
aperture:
  x_aperture_m: 250.0
  angle_max_deg: 55.0
```

- `x_aperture_m` limits image points by horizontal distance to source-receiver midpoint.
- `angle_max_deg` limits source and receiver takeoff angles from vertical.

## Input formats

- `.npy`, `.npz` are supported for internal arrays.
- `.sgy`/`.segy` is supported when `segyio` is installed.

`model` writes both:
- flattened traces `(nsrc * nrec, nt)` for SEG-Y compatibility
- full cube `(nsrc, nrec, nt)` for internal workflows

## SEG-Y geometry parsing

SEG-Y files are always opened with `ignore_geometry=True`.
If needed, you can still parse `sx/sy/gx/gy` trace headers and derive source/receiver sets:

```yaml
io:
  geometry_from_segy_headers: true
  geometry_segy_path: path/to/input.sgy
```

When enabled, geometry from SEG-Y headers overrides `geometry.sources_xz` and `geometry.receivers_xz` from config.
Trace-to-cube mapping is done through factual `source_bin`/`receiver_bin` indices inferred from per-trace `(sx, sy)` and `(gx, gy)` pairs, not by naive reshaping.

