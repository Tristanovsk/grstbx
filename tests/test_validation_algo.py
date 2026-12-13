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
