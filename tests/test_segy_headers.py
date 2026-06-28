from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from seismic_io.segy import read_segy, traces_to_cube_by_bins


def _create_test_segy(path: Path) -> None:
    segyio = pytest.importorskip("segyio")

    n_traces = 4
    n_samples = 16
    traces = np.arange(n_traces * n_samples, dtype=np.float32).reshape(n_traces, n_samples)

    spec = segyio.spec()
    spec.format = 5
    spec.sorting = 1
    spec.samples = list(range(n_samples))
    spec.ilines = [1]
    spec.xlines = list(range(1, n_traces + 1))

    with segyio.create(str(path), spec) as f:
        f.bin[segyio.BinField.Interval] = 4000  # 4 ms
        sx = [1000, 1000, 2000, 2000]
        sy = [0, 0, 0, 0]
        gx = [100, 200, 100, 200]
        gy = [0, 0, 0, 0]
        scalco = [-10, -10, -10, -10]

        for i in range(n_traces):
            f.trace[i] = traces[i]
            f.header[i] = {
                segyio.TraceField.SourceX: sx[i],
                segyio.TraceField.SourceY: sy[i],
                segyio.TraceField.GroupX: gx[i],
                segyio.TraceField.GroupY: gy[i],
                segyio.TraceField.SourceGroupScalar: scalco[i],
            }
        f.flush()


def test_read_segy_parses_sx_sy_gx_gy_with_scalco(tmp_path: Path) -> None:
    segy_path = tmp_path / "headers_test.sgy"
    _create_test_segy(segy_path)

    traces, meta = read_segy(segy_path)
    assert traces.shape == (4, 16)
    assert meta["dt_seconds"] == pytest.approx(0.004)

    sx = meta["sx"]
    gx = meta["gx"]
    sources_x = meta["sources_x"]
    receivers_x = meta["receivers_x"]
    sources_xz = meta["sources_xz"]
    receivers_xz = meta["receivers_xz"]
    source_bin = meta["source_bin"]
    receiver_bin = meta["receiver_bin"]
    pair_bin = meta["pair_bin"]

    np.testing.assert_allclose(sx, np.array([100.0, 100.0, 200.0, 200.0]))
    np.testing.assert_allclose(gx, np.array([10.0, 20.0, 10.0, 20.0]))
    np.testing.assert_allclose(sources_x, np.array([100.0, 200.0]))
    np.testing.assert_allclose(receivers_x, np.array([10.0, 20.0]))
    np.testing.assert_array_equal(source_bin, np.array([0, 0, 1, 1], dtype=np.int64))
    np.testing.assert_array_equal(receiver_bin, np.array([0, 1, 0, 1], dtype=np.int64))
    np.testing.assert_array_equal(pair_bin, np.array([0, 1, 2, 3], dtype=np.int64))
    assert sources_xz.shape == (2, 2)
    assert receivers_xz.shape == (2, 2)
    np.testing.assert_allclose(sources_xz[:, 1], 0.0)
    np.testing.assert_allclose(receivers_xz[:, 1], 0.0)

    cube, fold = traces_to_cube_by_bins(
        traces=traces,
        meta=meta,
        nsrc=2,
        nrec=2,
        nt=16,
    )
    assert cube.shape == (2, 2, 16)
    np.testing.assert_array_equal(fold, np.ones((2, 2), dtype=np.int64))
    np.testing.assert_allclose(cube[0, 0], traces[0])
    np.testing.assert_allclose(cube[0, 1], traces[1])
    np.testing.assert_allclose(cube[1, 0], traces[2])
    np.testing.assert_allclose(cube[1, 1], traces[3])

