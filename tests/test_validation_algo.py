"""Validation of the GRSl2bgen algorithms on in situ Rrs: sun position, band raster, quality (synthetic data)."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from grstbx import validation_algo as va


def test_sun_zenith():
    # equinox, solar noon at Greenwich on the equator: sun at the zenith (within the equation of time, ~7 min)
    assert va.sun_zenith(['2023-03-20T12:07'], [0.0], [0.0])[0] == pytest.approx(0, abs=1.0)
    # summer solstice, solar noon at 45 N: 45 - 23.44 degrees
    assert va.sun_zenith(['2023-06-21T12:02'], [45.0], [0.0])[0] == pytest.approx(21.6, abs=0.5)
    # night: below the horizon; 15 degrees of longitude = 1 h
    assert va.sun_zenith(['2023-06-21T00:00'], [45.0], [0.0])[0] > 90
    noon_west = va.sun_zenith(['2023-06-21T15:02'], [45.0], [-45.0])[0]
    assert noon_west == pytest.approx(21.6, abs=0.5)


def test_raster():
    bands = xr.DataArray(np.arange(6.).reshape(3, 2), dims=('obs', 'wl'), coords={'wl': [443, 490]})
    r = va._raster(bands, sza=[10, 20, 30])
    assert r.Rrs.dims == ('wl', 'y', 'x') and r.Rrs.shape == (2, 1, 3)
    assert r.Rrs.sel(wl=490).values[0].tolist() == [1, 3, 5]
    assert r.sza.values[0].tolist() == [10, 20, 30]


def test_quality():
    t = pd.DataFrame({'qc_rrs': [0, 1, 0, 0], 'n_negative': [0, 0, 1, 0], 'n_bands': [9, 9, 9, 7]})
    assert va.quality(t).tolist() == [True, False, False, False]
    assert va.quality(t, qc_rrs=None, max_negative=None, min_bands=7).all()
    # no Rrs flag (other datasets): the overall flag of the source stands for it
    t = pd.DataFrame({'qc_rrs': [0, np.nan, np.nan, np.nan], 'qc_flag': [1, 0, 1, np.nan], 'n_negative': 0, 'n_bands': 9})
    assert va.quality(t).tolist() == [True, True, False, False]


def test_read_insitu_time_of_radiometry(tmp_path):
    # obs 0: date only; obs 1: minute; obs 2: date only but radiometer time given by the source; obs 3: no Rrs
    (tmp_path / 'harmonised').mkdir()
    rrs = np.full((4, 2), 0.01)
    rrs[3] = np.nan
    ds = xr.Dataset({'Rrs': (('obs', 'wl'), rrs),
                     'time': ('obs', pd.to_datetime(['2020-06-01T00:00', '2020-06-01T10:30', '2020-06-02T00:00', '2020-06-03T00:00'])),
                     'time_precision': ('obs', ['day', 'minute', 'day', 'minute']),
                     'rrs_method': ('obs', ['above_water'] * 4),
                     'src_time_rrs_awr': ('obs', pd.to_datetime([None, None, '2020-06-02T11:00', None])),
                     'lat': ('obs', [45.] * 4), 'lon': ('obs', [0.] * 4)},
                    coords={'wl': [443, 490]})
    ds.to_netcdf(tmp_path / 'harmonised' / 'test.nc')
    table, rrs = va.read_insitu('test', db=tmp_path)
    assert len(table) == 3 and rrs.sizes['obs'] == 3
    assert table.time_rrs_known.tolist() == [False, True, True]
    assert table.time_rrs[2] == pd.Timestamp('2020-06-02T11:00')


def _spectra(n=12, seed=0):
    # positive band Rrs of lake-like shapes (green peak, red-edge rise), 443-865 nm
    wl = [443, 490, 560, 665, 705, 740, 783, 842, 865]
    rng = np.random.default_rng(seed)
    base = np.array([3, 5, 10, 6, 7, 3, 2.5, 2, 1.8]) * 1e-3
    r = base * rng.uniform(0.3, 3, (n, 1)) * rng.uniform(0.7, 1.4, (n, len(wl)))
    return xr.DataArray(r, dims=('obs', 'wl'), coords={'wl': wl})


def test_owt_distance_errors():
    with pytest.raises(ValueError, match='owt_distance'):
        va.matchup_table(['telquel'], owt_distance='other')
    with pytest.raises(SystemExit):
        va.main(['--owt_distance', 'other', '-o', 'x.csv'])


@pytest.mark.parametrize('distance', ['angle_magnitude', 'mahalanobis'])
def test_l2b_from_rrs_owt_distance(distance):
    owt = pytest.importorskip('GRSl2bgen.owt')
    if distance.upper() not in vars(owt):
        pytest.skip(f'GRSl2bgen without owt_distance={distance!r}')
    bands = _spectra()
    default = va.l2b_from_rrs(bands)
    other = va.l2b_from_rrs(bands, owt_distance=distance)
    assert set(default.columns) <= set(other.columns)
    # same classes as GRSl2bgen with the option
    p = owt.OWT_process(va._raster(bands), owt_distance=distance, chunk=None)
    p.execute()
    first = p.output.owt_index_Spyrakos2018.isel(Nclasses=0).values[0]
    np.testing.assert_array_equal(other.owt_Spyrakos2018.values, first)
    assert not np.allclose(other.owt_dist_Spyrakos2018, default.owt_dist_Spyrakos2018)
