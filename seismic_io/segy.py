from __future__ import annotations

from pathlib import Path

import numpy as np


def load_array(path: str | Path, key: str | None = None) -> np.ndarray:
    in_path = Path(path)
    ext = in_path.suffix.lower()
    if ext == ".npy":
        return np.load(in_path)
    if ext == ".npz":
        npz = np.load(in_path)
        if key is None:
            if len(npz.files) != 1:
                raise ValueError(f"NPZ has multiple keys {npz.files}; provide a key")
            key = npz.files[0]
        if key not in npz.files:
            raise KeyError(f"Key '{key}' not found in NPZ. Available: {npz.files}")
        return npz[key]
    if ext in {".sgy", ".segy"}:
        data, _ = read_segy(in_path)
        return data
    raise ValueError(f"Unsupported input extension: {ext}")


def save_array(path: str | Path, array: np.ndarray, key: str = "data") -> None:
    out_path = Path(path)
    ext = out_path.suffix.lower()
    if ext == ".npy":
        np.save(out_path, array)
        return
    if ext == ".npz":
        np.savez(out_path, **{key: array})
        return
    if ext in {".sgy", ".segy"}:
        write_segy(out_path, array)
        return
    raise ValueError(f"Unsupported output extension: {ext}")


def read_segy(path: str | Path) -> tuple[np.ndarray, dict[str, object]]:
    try:
        import segyio  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "segyio is required for SEG-Y I/O. Install: pip install segyio"
        ) from exc

    with segyio.open(str(path), mode="r", ignore_geometry=True) as f:
        f.mmap()
        traces = segyio.tools.collect(f.trace[:]).astype(np.float64)
        dt_us = segyio.tools.dt(f)
        header = _read_source_receiver_headers(f)
        meta = {
            "dt_seconds": float(dt_us) * 1e-6,
            "n_traces": int(traces.shape[0]),
            "n_samples": int(traces.shape[1]),
            "source_count": int(np.asarray(header["sources_xy"]).shape[0]),
            "receiver_count": int(np.asarray(header["receivers_xy"]).shape[0]),
        }
        meta.update(header)
        return traces, meta


def write_segy(path: str | Path, traces: np.ndarray, dt_seconds: float = 0.004) -> None:
    try:
        import segyio  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "segyio is required for SEG-Y I/O. Install: pip install segyio"
        ) from exc

    traces = np.asarray(traces, dtype=np.float32)
    if traces.ndim != 2:
        raise ValueError("SEG-Y writer expects 2D array of shape (n_traces, n_samples)")

    n_traces, n_samples = traces.shape
    spec = segyio.spec()
    spec.format = 5
    spec.sorting = 1
    spec.samples = list(range(n_samples))
    spec.ilines = [1]
    spec.xlines = list(range(1, n_traces + 1))

    with segyio.create(str(path), spec) as f:
        for itr in range(n_traces):
            f.trace[itr] = traces[itr]
        f.bin[segyio.BinField.Interval] = int(dt_seconds * 1e6)
        f.flush()


def _apply_scalco(values: np.ndarray, scalco: np.ndarray) -> np.ndarray:
    values_f = values.astype(np.float64, copy=False)
    scalco_i = scalco.astype(np.int64, copy=False)
    factors = np.ones(values_f.shape[0], dtype=np.float64)
    pos = scalco_i > 0
    neg = scalco_i < 0
    factors[pos] = scalco_i[pos].astype(np.float64)
    factors[neg] = 1.0 / np.abs(scalco_i[neg].astype(np.float64))
    return values_f * factors


def _build_point_bins(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = np.column_stack([x, y]).astype(np.float64, copy=False)
    unique_points, inverse = np.unique(points, axis=0, return_inverse=True)
    return unique_points, inverse.astype(np.int64)


def _read_source_receiver_headers(segy_file: "segyio.SegyFile") -> dict[str, np.ndarray]:
    import segyio  # type: ignore

    sx = np.asarray(segy_file.attributes(segyio.TraceField.SourceX)[:], dtype=np.int64)
    sy = np.asarray(segy_file.attributes(segyio.TraceField.SourceY)[:], dtype=np.int64)
    gx = np.asarray(segy_file.attributes(segyio.TraceField.GroupX)[:], dtype=np.int64)
    gy = np.asarray(segy_file.attributes(segyio.TraceField.GroupY)[:], dtype=np.int64)
    scalco = np.asarray(segy_file.attributes(segyio.TraceField.SourceGroupScalar)[:], dtype=np.int64)

    sx_f = _apply_scalco(sx, scalco)
    sy_f = _apply_scalco(sy, scalco)
    gx_f = _apply_scalco(gx, scalco)
    gy_f = _apply_scalco(gy, scalco)

    sources_xy, source_bin = _build_point_bins(sx_f, sy_f)
    receivers_xy, receiver_bin = _build_point_bins(gx_f, gy_f)
    pair_bin = source_bin * receivers_xy.shape[0] + receiver_bin

    sources_x = sources_xy[:, 0]
    receivers_x = receivers_xy[:, 0]
    sources_xz = np.column_stack([sources_x, np.zeros_like(sources_x, dtype=np.float64)])
    receivers_xz = np.column_stack([receivers_x, np.zeros_like(receivers_x, dtype=np.float64)])

    return {
        "sx": sx_f,
        "sy": sy_f,
        "gx": gx_f,
        "gy": gy_f,
        "source_bin": source_bin,
        "receiver_bin": receiver_bin,
        "pair_bin": pair_bin,
        "sources_xy": sources_xy,
        "receivers_xy": receivers_xy,
        "sources_x": sources_x,
        "receivers_x": receivers_x,
        "sources_xz": sources_xz,
        "receivers_xz": receivers_xz,
    }


def traces_to_cube_by_bins(
    traces: np.ndarray,
    meta: dict[str, object],
    nsrc: int,
    nrec: int,
    nt: int,
) -> tuple[np.ndarray, np.ndarray]:
    traces2d = np.asarray(traces, dtype=np.float64)
    if traces2d.ndim != 2:
        raise ValueError("traces must be 2D with shape (n_traces, n_samples)")
    if traces2d.shape[1] != nt:
        raise ValueError(f"Expected nt={nt}, got {traces2d.shape[1]}")

    source_bin = np.asarray(meta.get("source_bin"), dtype=np.int64)
    receiver_bin = np.asarray(meta.get("receiver_bin"), dtype=np.int64)
    if source_bin.shape[0] != traces2d.shape[0] or receiver_bin.shape[0] != traces2d.shape[0]:
        raise ValueError("source_bin/receiver_bin length must match number of traces")

    if np.any(source_bin < 0) or np.any(source_bin >= nsrc):
        raise ValueError("source_bin contains indices outside configured source range")
    if np.any(receiver_bin < 0) or np.any(receiver_bin >= nrec):
        raise ValueError("receiver_bin contains indices outside configured receiver range")

    cube = np.zeros((nsrc, nrec, nt), dtype=np.float64)
    fold = np.zeros((nsrc, nrec), dtype=np.int64)

    for itr in range(traces2d.shape[0]):
        isrc = int(source_bin[itr])
        irec = int(receiver_bin[itr])
        cube[isrc, irec] += traces2d[itr]
        fold[isrc, irec] += 1

    mask = fold > 0
    cube[mask] /= fold[mask][:, None]
    return cube, fold

