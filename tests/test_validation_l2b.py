"""Validation of the L2B products: extraction at a station, quality, long table, statistics (synthetic data)."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from grstbx import validation_l2b as v2b


def l2b_box(size=7):
    """L2B-like dataset: Chl-a 2 and turbidity 5 on water, one cloudy pixel, OWT class 4 (best of 3)."""
    shape = (size, size)
    mask = np.zeros(shape, np.uint8)
    mask[0, 0] = 1
    flags_l2b = np.zeros(shape, np.uint32)
    flags_l2b[size // 2, size // 2 + 1] = 1 << 6               # negative Rrs high
    owt = np.stack([np.full(shape, 4.0), np.full(shape, 5.0), np.full(shape, 6.0)])
    return xr.Dataset({'Chla_OC2nasa': (('y', 'x'), np.full(shape, 2.0)),
                       'TURB_dogliotti': (('y', 'x'), np.full(shape, 5.0)),
                       'mask': (('y', 'x'), mask), 'flags_l2b': (('y', 'x'), flags_l2b),
                       'owt_index_Ta2025': (('Nclasses', 'y', 'x'), owt),
                       'owt_dist_Ta2025': (('Nclasses', 'y', 'x'), 0.1 * owt)},
                      coords={'x': np.arange(size), 'y': np.arange(size)})


def test_extract_l2b():
    out = v2b.extract_l2b(l2b_box(), 3, 3, size=3)
    assert out['n_window'] == 9 and out['n_valid'] == 9
    assert out['Chla_OC2nasa'] == 2 and out['TURB_dogliotti'] == 5
    assert out['TURB_dogliotti_cv'] == 0
    assert out['frac_suspect'] == pytest.approx(1 / 9)
    assert out['owt_Ta2025'] == 4 and out['owt_dist_Ta2025'] == pytest.approx(0.4)
    assert np.isnan(out['SPM_nechad'])                          # absent from the product
    corner = v2b.extract_l2b(l2b_box(), 0, 0, size=3)           # box cut by the edge, cloudy pixel
    assert corner['n_window'] == 4 and corner['n_valid'] == 3


def table():
    return pd.DataFrame({
        'dataset': ['rephy', 'rephy', 'molit', 'rephy'], 'station': ['A', 'B', 'MOLIT', 'A'],
        'lag_h': [1.0, -2.0, 0.5, 10.0], 'frac_valid': [1.0, 1.0, 1.0, 1.0], 'n_valid': [9, 9, 9, 9],
        'frac_suspect': [0.0, 0.0, 0.0, 0.0], 'cv560': [0.05, 0.05, 0.05, 0.05],
        'time_precision': ['minute'] * 4,
        'chla': [1.0, 2.0, np.nan, 4.0], 'qc_chla': [1, 2, -1, 1],
        'turbidity': [1.0, 2.0, 3.0, 4.0], 'qc_turbidity': [1, 1, 4, 1],
        'Chla_OC2nasa': [2.0, 4.0, 1.0, 8.0], 'TURB_dogliotti': [2.0, 4.0, 6.0, 8.0]})


def test_quality_and_long_table():
    t = table()
    ok = v2b.quality(t)
    assert ok.tolist() == [True, True, True, False]               # lag 10 h > 3 h
    long = v2b.long_table(t[ok])
    chla = long[long.variable == 'chla']
    assert chla.station.tolist() == ['A']                          # REPHY doubtful (2) and missing left out
    turb = long[long.variable == 'turbidity']
    assert turb.station.tolist() == ['A', 'B']                     # MOLIT flag 4 (bad) left out
    assert len(v2b.long_table(t[ok], insitu_qc=None).query("variable == 'turbidity'")) == 3


def test_metrics_table():
    long = v2b.long_table(table(), insitu_qc=None)
    m = v2b.metrics_table(long)
    assert m.loc[('turbidity', 'TURB_dogliotti'), 'N'] == 4
    assert m.loc[('turbidity', 'TURB_dogliotti'), 'eps'] == pytest.approx(100)   # L2B = 2 x in situ
    assert v2b.metrics_table(long.iloc[:0]).empty


def test_read_insitu_local_time(tmp_path):
    t = pd.to_datetime(['2022-07-01T12:00', '2022-01-10T00:00'])
    ds = xr.Dataset({'obs_id': ('obs', ['rephy:1', 'rephy:2']), 'time': ('obs', t),
                     'lat': ('obs', [47.0, 47.0]), 'lon': ('obs', [-2.0, -2.0]),
                     'site_name': ('obs', ['A', 'A']), 'chla': ('obs', [1.0, 2.0]),
                     'src_sampling_level': ('obs', ['Surface (0-1m)', 'Surface (0-1m)'])})
    ds.to_netcdf(tmp_path / 'rephy.nc')
    out = v2b.read_insitu(['rephy'], db=tmp_path, start=None)
    assert out.time_insitu.tolist() == [pd.Timestamp('2022-01-10T11:00'),            # no hour: noon, UTC+1
                                        pd.Timestamp('2022-07-01T10:00')]             # summer time, UTC+2
    assert out.time_precision.tolist() == ['day', 'minute']
