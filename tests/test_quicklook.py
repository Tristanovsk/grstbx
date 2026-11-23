import numpy as np
import pytest
import xarray as xr

from grstbx import quicklook as ql

rasterio = pytest.importorskip('rasterio')
from rasterio.transform import from_origin  # noqa: E402

NAME = 'S2B_MSIL1C_20210822T103629_N0500_R008_T31TFJ_20230612T094502.SAFE'
X0, Y1 = 600000., 4810020.          # upper left corner of the synthetic tile (UTM 31N)


def _write(path, data, res):
    with rasterio.open(path, 'w', driver='GTiff', width=data.shape[1], height=data.shape[0], count=1,
                       dtype='uint16', crs='EPSG:32631', transform=from_origin(X0, Y1, res, res)) as dst:
        dst.write(data, 1)


@pytest.fixture
def safe(tmp_path):
    """Level-1C product with water (west half) and land (east half), bands of 10 m and B05 at 20 m."""
    img = tmp_path / NAME / 'GRANULE' / 'L1C_T31TFJ_A000000_20210822T103629' / 'IMG_DATA'
    img.mkdir(parents=True)
    n = 200                         # 2 km at 10 m
    water = np.zeros((n, n), bool)
    water[:, :n // 2] = True
    toa = {'B02': (0.08, 0.10), 'B03': (0.06, 0.12), 'B04': (0.03, 0.15), 'B08': (0.01, 0.30),
           'B05': (0.04, 0.20)}
    rng = np.random.default_rng(0)
    for band, (w, land) in toa.items():
        rho = np.where(water, w, land) * (1 + 0.01 * rng.standard_normal((n, n)))
        dn = np.round(rho * 1e4 + 1000).astype('uint16')        # baseline 05.00: offset of 1000
        if band == 'B05':
            dn = dn[::2, ::2]
            _write(img / f'T31TFJ_20210822T103629_{band}.jp2', dn, 20.)
        else:
            _write(img / f'T31TFJ_20210822T103629_{band}.jp2', dn, 10.)
    return tmp_path / NAME


def _lonlat(x, y):
    import pyproj
    return pyproj.Transformer.from_crs(32631, 4326, always_xy=True).transform(x, y)


def test_reflectance_offset():
    assert ql.reflectance_offset(NAME) == -1000.
    assert ql.reflectance_offset(NAME.replace('N0500', 'N0301')) == 0.


def test_read_l1c_window_rgb_and_regb(safe):
    lon, lat = _lonlat(X0 + 1000, Y1 - 1000)                  # centre of the synthetic tile
    rgb = ql.read_l1c_window(safe, lon, lat, size=1000, composite='rgb')
    assert rgb.sizes == {'band': 4, 'y': 100, 'x': 100}
    assert list(rgb.band.values) == ['B04', 'B03', 'B02', 'B08']
    assert rgb.attrs['date'] == '2021-08-22' and rgb.attrs['platform'] == 'S2B'
    # offset of the baseline removed: water (west) and land (east) reflectances
    assert float(rgb.sel(band='B04').isel(x=10).mean()) == pytest.approx(0.03, rel=0.02)
    assert float(rgb.sel(band='B04').isel(x=90).mean()) == pytest.approx(0.15, rel=0.02)
    regb = ql.read_l1c_window(safe, lon, lat, size=1000, composite='regb')
    assert list(regb.band.values)[:3] == ['B05', 'B03', 'B02']
    # B05 (20 m) resampled to the 10 m grid
    assert regb.sizes['x'] == 100
    assert float(regb.sel(band='B05').isel(x=10).mean()) == pytest.approx(0.04, rel=0.03)


def test_read_l1c_window_outside(safe):
    lon, lat = _lonlat(X0 - 50000, Y1 + 50000)
    with pytest.raises(IOError):
        ql.read_l1c_window(safe, lon, lat, size=500)


def test_read_l1c_windows_keeps_order_and_errors(safe):
    inside = _lonlat(X0 + 1000, Y1 - 1000)
    outside = _lonlat(X0 - 50000, Y1 + 50000)
    out = ql.read_l1c_windows([(safe, *inside), (safe, *outside)], workers=2, size=500)
    assert isinstance(out[0], xr.DataArray) and isinstance(out[1], Exception)


def test_stretch_toa_water_and_land(safe):
    lon, lat = _lonlat(X0 + 1000, Y1 - 1000)
    img = ql.stretch_toa(ql.read_l1c_window(safe, lon, lat, size=1000))
    assert img.shape == (100, 100, 3) and img.min() >= 0 and img.max() <= 1
    # water and land stretched separately: both halves use the dynamic range
    assert img[:, :50].mean() > 0.05 and img[:, 50:].mean() > 0.3


def test_stretch_toa_floor_keeps_clear_water_dark():
    rng = np.random.default_rng(1)
    rgb = np.stack([0.01 + 0.0005 * rng.standard_normal((50, 50)) for _ in range(3)], -1)
    green, nir = rgb[..., 1], np.full((50, 50), 0.001)
    noisy = ql.stretch_toa(rgb, green, nir, min_range=0.)
    floored = ql.stretch_toa(rgb, green, nir, min_range=0.03)
    assert floored.mean() < noisy.mean()


def test_stretch_rrs_masks_non_water():
    rrs = np.full((20, 20, 3), 0.004)
    water = np.ones((20, 20), bool)
    water[:5] = False
    img = ql.stretch_rrs(rrs, water, masked=0.85)
    assert np.allclose(img[:5], 0.85) and img[5:].max() < 0.85


def test_catalogue(tmp_path, safe):
    lon, lat = _lonlat(X0 + 1000, Y1 - 1000)
    win = ql.read_l1c_window(safe, lon, lat, size=1000)
    regb = ql.read_l1c_window(safe, lon, lat, size=1000, composite='regb')
    rrs = xr.DataArray(np.full((3, 30, 30), 0.004), dims=('wl', 'y', 'x'),
                       coords={'wl': [665, 560, 490], 'y': win.y.values[:30], 'x': win.x.values[:30],
                               'water': (('y', 'x'), np.ones((30, 30), bool))},
                       attrs={'crs': win.attrs['crs'], 'lon': lon, 'lat': lat, 'composite': 'rrs',
                              'platform': 'S2B', 'date': '2021-08-22'})
    out = tmp_path / 'catalogue.jpg'
    fig = ql.catalogue([ql.QuickLook('site_a', win), ('site b', regb), ('site c', rrs)], out, ncol=2, dpi=50)
    assert out.exists() and len(fig.axes) == 4
