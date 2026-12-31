import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

from grstbx import area, web
from grstbx.app import product_info

NAMES = ['nodata'] + ['None'] * 10 + ['OCM_Thick_Cloud', 'OCM_Thin_Cloud', 'OCM_Cloud_Shadow']
X0, Y0, SIZE = 700000., 4900000., 20          # 20 x 20 pixels of 20 m, UTM 31N


def l2b(path, time, cloud_rows=0, plants=0.25):
    """L2B product: water on rows 10-19 (200 pixels), Chl-a = 10 except on the vegetation-like pixels (type 8,
    Chl-a = 100: the first ``plants`` share of the water columns); clouds on the first ``cloud_rows`` rows of
    the water."""
    flags = np.zeros((SIZE, SIZE), np.uint32)
    flags[10:10 + cloud_rows, :] |= 1 << 11
    mask = np.ones((SIZE, SIZE), np.uint8)
    mask[10 + cloud_rows:, :] = 0
    owt = np.full((SIZE, SIZE), 3., 'float32')
    owt[:, :int(plants * SIZE)] = 8.
    chla = np.where(owt == 8, 100., 10.).astype('float32')
    chla[mask != 0] = np.nan
    ds = xr.Dataset({'Chla_OWTblend_Ta2025': (('y', 'x'), chla, {'units': 'mg m-3', 'long_name': 'Chl-a'}),
                     'Zsd_Lee15': (('y', 'x'), np.where(mask == 0, 1.5, np.nan).astype('float32'), {'units': 'm'}),
                     'owt_index_Ta2025': (('y', 'x'), owt),
                     'flags': (('y', 'x'), flags, {'flag_names': NAMES}),
                     'mask': (('y', 'x'), mask)},
                    coords={'x': X0 + 10 + 20 * np.arange(SIZE), 'y': Y0 - 10 - 20 * np.arange(SIZE),
                            'time': pd.Timestamp(time)})
    ds.rio.write_crs('EPSG:32631').to_netcdf(path)
    return str(path)


@pytest.fixture
def products(tmp_path):
    paths = [l2b(tmp_path / 'S2A_MSIL2B_20250103T103339_N0511_R108_T31TGJ_20250103T150000_V3.1.0.nc',
                 '2025-01-03T10:33:39'),
             l2b(tmp_path / 'S2A_MSIL2B_20250108T103421_N0511_R108_T31TGJ_20250108T150000_V3.1.0.nc',
                 '2025-01-08T10:34:21', cloud_rows=2, plants=0.5)]
    return pd.DataFrame([product_info(p) for p in paths])


@pytest.fixture
def sites():
    return gpd.GeoDataFrame({'name': ['Lac Test', 'Far away']},
                            geometry=[box(X0, Y0 - 400, X0 + 400, Y0 - 200),
                                      box(X0 + 1e4, Y0 - 1e4, X0 + 2e4, Y0 - 9e3)], crs='EPSG:32631')


def test_vegetation_share_and_exclusion(products, sites):
    classes = {'vegetation_like': area.VEGETATION_LIKE}
    stats = area.area_statistics(products, sites, params=['Chla_OWTblend_Ta2025'], statistics=['median'],
                                 workers=1, classes=classes).set_index('time')
    assert list(stats['vegetation_like_share'].round(3)) == [0.25, 0.5]
    assert list(stats['Chla_OWTblend_Ta2025_median']) == [10., 55.]
    without = area.area_statistics(products, sites, params=['Chla_OWTblend_Ta2025'], statistics=['median', 'count'],
                                   workers=1, classes=classes, exclude_classes=['vegetation_like'])
    assert list(without['Chla_OWTblend_Ta2025_median']) == [10., 10.]
    assert list(without['Chla_OWTblend_Ta2025_count']) == [150, 80]          # 200 x 0.75, 160 x 0.5
    assert list(without['vegetation_like_share'].round(3)) == [0.25, 0.5]     # share of all the valid water


def test_class_layer_missing_and_unknown_exclusion(products, sites):
    stats = area.area_statistics(products, sites, params=[], workers=1, classes={'x': ('no_such_layer', (1,))})
    assert stats['x_share'].isna().all()
    with pytest.raises(ValueError, match='exclude_classes'):
        area.product_area_statistics(products.path[0], area.read_areas(sites), classes={}, exclude_classes=['x'])


def test_export_web(products, sites, tmp_path):
    out = tmp_path / 'portal'
    manifest = web.export_web(products, sites, str(out), params=['Chla_OWTblend_Ta2025', 'Zsd_Lee15'],
                              maps='Chla_OWTblend_Ta2025', workers=1)
    assert manifest['format_version'] == web.FORMAT_VERSION and manifest['products'] == 2
    assert manifest['params']['Chla_OWTblend_Ta2025'] == {'units': 'mg m-3', 'long_name': 'Chl-a', 'log': True}
    assert manifest['params']['Zsd_Lee15']['log'] is False
    assert [s['id'] for s in manifest['sites']] == ['lac-test', 'far-away']
    lake = manifest['sites'][0]
    assert lake['dates'] == 2 and lake['full_view_dates'] == 1 and lake['first'] == '2025-01-03T10:33:39Z'
    assert manifest['sites'][1]['dates'] == 0

    series = json.loads((out / 'sites' / 'lac-test' / 'series.json').read_text())
    assert series['time'] == ['2025-01-03T10:33:39Z', '2025-01-08T10:34:21Z']
    assert series['full_view'] == [True, False]                     # clouds on the second date
    assert series['plants'] == [False, True]                        # 50 % of vegetation-like water > 30 %
    assert series['cloud'] == [0., 0.2] and series['water_km2'] == [0.08, 0.064]
    assert series['params']['Chla_OWTblend_Ta2025']['median'] == [10., 55.]
    assert series['params']['Zsd_Lee15']['count'] == [200, 160]
    maps = series['maps']
    assert maps['param'] == 'Chla_OWTblend_Ta2025' and maps['files'] == ['maps/20250103T103339.png', None]
    west, south, east, north = maps['bounds'][0]
    assert west < east and south < north and 5 < west < 6 and 44 < south < 45       # lon/lat of UTM 31N
    assert (out / 'sites' / 'lac-test' / 'maps' / '20250103T103339.png').exists()
    assert pd.read_csv(out / 'sites' / 'lac-test' / 'statistics.csv').shape[0] == 2
    assert json.loads((out / 'sites' / 'far-away' / 'series.json').read_text())['time'] == []

    geo = json.loads((out / 'sites.geojson').read_text())
    assert [f['properties']['id'] for f in geo['features']] == ['lac-test', 'far-away']
    assert geo['features'][0]['geometry']['type'] == 'Polygon'


def test_export_web_command(products, sites, tmp_path):
    sites.to_file(tmp_path / 'sites.geojson')
    web.main([str(tmp_path / '*.nc'), '--sites', str(tmp_path / 'sites.geojson'), '--params', 'Zsd_Lee15',
              '--max-cloud', '0.25', '--workers', '1', '-o', str(tmp_path / 'out')])
    series = json.loads((tmp_path / 'out' / 'sites' / 'lac-test' / 'series.json').read_text())
    assert series['full_view'] == [True, True] and 'maps' not in series


def test_ids_are_unique():
    assert web._ids(['Lac Waïma', 'lac waima', 'Lac/Waima']) == ['lac-wa-ma', 'lac-waima', 'lac-waima-2']


def test_to_lonlat_matches_rasterio():
    # the pyproj nearest-neighbour reprojection of the maps agrees with rioxarray's (GDAL) one
    import rioxarray  # noqa: F401
    import xarray as xr

    x = 700000. + 20. * np.arange(120)
    y = 4900000. - 20. * np.arange(90)
    data = np.add.outer(np.arange(90.), np.arange(120.))
    data[30:50, 40:70] = np.nan
    out, bounds = web._to_lonlat(data, x, y, 'EPSG:32631')
    ref = xr.DataArray(data, coords={'y': y, 'x': x}, dims=('y', 'x')).rio.write_crs('EPSG:32631').rio.reproject(
        'EPSG:4326', nodata=np.nan)
    assert np.allclose(bounds, ref.rio.bounds(), atol=1e-4)
    # same values at the same lon/lat, but for pixels on the edges of the NaN hole and of the image
    (ny, nx), (west, south, east, north) = out.shape, bounds
    lon = west + (np.arange(nx) + 0.5) * (east - west) / nx
    lat = north - (np.arange(ny) + 0.5) * (north - south) / ny
    lon, lat = np.meshgrid(lon, lat)
    sampled = ref.sel(x=xr.DataArray(lon.ravel()), y=xr.DataArray(lat.ravel()), method='nearest').values.reshape(out.shape)
    both = np.isfinite(out) & np.isfinite(sampled)
    assert (np.isfinite(out) == np.isfinite(sampled)).mean() > 0.97
    assert np.abs(out[both] - sampled[both]).max() <= 2
