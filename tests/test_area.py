import os
import urllib.error

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

from grstbx import area, download
from grstbx.app import product_info, select_products
from grstbx.datalake import SelectFiles

# bits of the GRS flags (grs.mask): nodata 0, OmniCloudMask 11-13
NAMES = ['nodata'] + ['None'] * 10 + ['OCM_Thick_Cloud', 'OCM_Thin_Cloud', 'OCM_Cloud_Shadow']
X0, Y0, SIZE = 700000., 4900000., 20          # 20 x 20 pixels of 20 m, UTM 31N


def grid():
    return {'x': X0 + 10 + 20 * np.arange(SIZE), 'y': Y0 - 10 - 20 * np.arange(SIZE)}


def l2b(path, time):
    """L2B product: columns 0-3 without data, rows 0-4 (with data) cloudy, rows 5-9 land, rows 10-19
    water with Chl-a = column number."""
    flags = np.zeros((SIZE, SIZE), np.uint32)
    flags[:, :4] |= 1
    flags[:5, 4:] |= 1 << 11
    flags[:5, 10:] |= 1 << 13                  # cloud and its shadow: one cloudy pixel
    mask = np.ones((SIZE, SIZE), np.uint8)
    mask[10:, 4:] = 0
    chla = np.where(mask == 0, np.arange(SIZE, dtype='float32')[None, :], np.nan).astype('float32')
    ds = xr.Dataset({'Chla_OC2nasa': (('y', 'x'), chla),
                     'flags': (('y', 'x'), flags, {'flag_names': NAMES}),
                     'mask': (('y', 'x'), mask)},
                    coords={**grid(), 'time': pd.Timestamp(time)})
    ds.rio.write_crs('EPSG:32631').to_netcdf(path)
    return str(path)


def l2a(path, time):
    """L2A product of a partial copy: no viewing angle on columns 0-9 and no nodata flag (GRS before the fix),
    valid water on rows 10-19."""
    raa = np.full((SIZE, SIZE), 100., 'float32')
    raa[:, :10] = np.nan
    mask = np.ones((SIZE, SIZE), np.uint8)
    mask[10:, :] = 0
    rrs = np.full((2, SIZE, SIZE), 0.01, 'float32')
    ds = xr.Dataset({'Rrs': (('wl', 'y', 'x'), rrs), 'raa': (('y', 'x'), raa),
                     'flags': (('y', 'x'), np.zeros((SIZE, SIZE), np.uint32), {'flag_names': NAMES}),
                     'mask': (('y', 'x'), mask)},
                    coords={**grid(), 'wl': [560, 865], 'time': pd.Timestamp(time)})
    ds.rio.write_crs('EPSG:32631').to_netcdf(path)
    return str(path)


@pytest.fixture
def areas():
    whole = box(X0, Y0 - 20 * SIZE, X0 + 20 * SIZE, Y0)
    return gpd.GeoDataFrame({'name': ['tile', 'water', 'outside']},
                            geometry=[whole, box(X0 + 80, Y0 - 400, X0 + 400, Y0 - 200),
                                      box(X0 + 1e4, Y0 - 1e4, X0 + 2e4, Y0 - 9e3)], crs='EPSG:32631')


def test_area_statistics_l2b(tmp_path, areas):
    name = 'S2A_MSIL2B_20250103T103339_N0511_R108_T31TGJ_20250103T150000_V3.1.0'
    l2b(tmp_path / f'{name}.nc', '2025-01-03T10:33:39')
    stats = area.area_statistics([str(tmp_path)], areas, workers=1)
    assert list(stats['area']) == ['tile', 'water']          # the area outside the product has no row
    tile = stats.set_index('area').loc['tile']
    n = SIZE * SIZE
    assert tile.pixels == n and tile.area_km2 == pytest.approx(n * 400 / 1e6)
    assert tile.nodata == pytest.approx(4 * SIZE / n)
    assert tile.cloud == pytest.approx(5 * 16 / n)
    assert tile.clear == pytest.approx(1 - tile.nodata - tile.cloud)
    assert tile.water == pytest.approx(10 * 16 / n) and tile.water_km2 == pytest.approx(160 * 400 / 1e6)
    assert tile.Chla_OC2nasa_count == 160 and tile.Chla_OC2nasa_median == pytest.approx(11.5)
    assert tile.time == pd.Timestamp('2025-01-03T10:33:39') and tile.level == 'L2B'
    water = stats.set_index('area').loc['water']
    assert water.nodata == 0 and water.cloud == 0 and water.water == 1


def test_area_statistics_l2a_nodata_from_the_angles(tmp_path, areas):
    name = 'S2A_MSIL2AGRS_20261124T112411_N0513_R037_T31TGJ_20261124T130643_V3.1.1'
    path = l2a(tmp_path / f'{name}.nc', '2026-11-24T11:24:11')
    stats = area.area_statistics(pd.DataFrame([product_info(path)]), areas, params=['Rrs_865'],
                                 statistics=['median', 'count'], workers=1)
    tile = stats.set_index('area').loc['tile']
    assert tile.nodata == pytest.approx(0.5)                 # no viewing angle on half of the tile
    assert tile.cloud == 0 and tile.clear == pytest.approx(0.5)
    assert tile.water == pytest.approx(0.25)                 # the water without data is not counted
    assert tile.Rrs_865_count == 100 and tile.Rrs_865_median == pytest.approx(0.01)
    assert 'Rrs_560_median' not in stats


def test_read_areas_lonlat_and_names():
    gdf = area.read_areas(box(-14.2, 12.9, -14.05, 13.06))
    assert gdf.crs.to_epsg() == 4326 and list(gdf['area']) == ['0']
    gdf = area.read_areas(gpd.GeoDataFrame({'lake': ['Waima']}, geometry=[box(0, 0, 1, 1)]), name='lake')
    assert list(gdf['area']) == ['Waima']
    gdf = area.read_areas(gpd.GeoDataFrame({'area': ['open lake']}, geometry=[box(0, 0, 1, 1)]))
    assert list(gdf['area']) == ['open lake']                # a table of read_areas keeps its names


def test_area_statistics_command(tmp_path, areas):
    name = 'S2A_MSIL2B_20250103T103339_N0511_R108_T31TGJ_20250103T150000_V3.1.0'
    l2b(tmp_path / f'{name}.nc', '2025-01-03T10:33:39')
    areas.to_file(tmp_path / 'areas.geojson')
    out = tmp_path / 'stats.csv'
    area.main([str(tmp_path / '*.nc'), '--areas', str(tmp_path / 'areas.geojson'), '--statistics', 'median',
               '--workers', '1', '-o', str(out)])
    table = pd.read_csv(out)
    assert list(table['area']) == ['tile', 'water'] and 'Chla_OC2nasa_median' in table


def test_area_statistics_skips_an_unreadable_product(tmp_path, areas):
    broken = tmp_path / 'S2A_MSIL2B_20250108T103421_N0511_R108_T31TGJ_20250108T150000_V3.1.0.nc'
    broken.write_text('not a netcdf file')
    with pytest.warns(UserWarning, match=os.path.basename(broken)):
        assert area.area_statistics(pd.DataFrame([product_info(str(broken))]), areas, workers=1).empty


# -- bugs ---------------------------------------------------------------------------------------------

def test_select_products_without_version():
    names = ['S2A_MSIL2B_20250103T103339_N0511_R108_T31TGJ_20250103T150000_V3.1.0',
             'S2A_MSIL2B_20250103T103339_N0511_R108_T31TGJ_20250103T160000_V3.1.0']
    products = pd.DataFrame([product_info(n + '.nc') for n in names])
    products['version'] = None                               # e.g. a table built from another source
    assert list(select_products(products).name) == [names[1]]


def test_list_file_path_cloud_filter():
    sf = SelectFiles.__new__(SelectFiles)
    times = pd.to_datetime(['2022-01-01', '2022-01-02', '2022-01-03', '2022-01-04'])
    sf.file_list = pd.DataFrame({'abspath': ['a', 'b', 'c', 'd'], 'cloud_coverage': [0., 30., np.nan, 50.]},
                                index=times)
    full = sf.file_list.copy()
    assert list(sf.list_file_path(('2022-01-01', '2022-01-31'), cc_max=30)) == ['a', 'b', 'c']  # inclusive, NaN kept
    sf.file_list = full.copy()
    assert list(sf.list_file_path(('2022-01-01', '2022-01-31'), cc_max=0)) == ['a', 'c']        # 0 is a limit
    sf.file_list = full.copy()
    assert list(sf.list_file_path(('2022-01-01', '2022-01-31'))) == ['a', 'b', 'c', 'd']


class _Response:
    def __init__(self, text):
        self.text = text

    def __enter__(self):
        import io
        return io.StringIO(self.text)

    def __exit__(self, *args):
        return False


def test_catalogue_requests_are_retried(monkeypatch):
    calls, waits = [], []

    def urlopen(url, timeout=None):
        calls.append(url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(url, 429, 'Too Many Requests', {'Retry-After': '3'}, None)
        if len(calls) == 2:
            raise urllib.error.URLError('timed out')
        return _Response('{"value": []}')

    monkeypatch.setattr(download.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr('time.sleep', waits.append)
    assert download._read_json('https://catalogue') == {'value': []}
    assert len(calls) == 3 and waits == [3.0, 4.0]           # Retry-After, then the doubled backoff


def test_catalogue_bad_request_is_not_retried(monkeypatch):
    calls = []

    def urlopen(url, timeout=None):
        calls.append(url)
        raise urllib.error.HTTPError(url, 400, 'Bad Request', {}, None)

    monkeypatch.setattr(download.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr('time.sleep', lambda s: None)
    with pytest.raises(urllib.error.HTTPError):
        download._read_json('https://catalogue')
    assert len(calls) == 1


def test_area_pixels_as_geometry_mask(tmp_path):
    # the pixels of an area are those whose centre is inside it or on its edge (here 7 centres on the long
    # edge), as rasterio.features.geometry_mask
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin
    from shapely.geometry import Polygon

    name = 'S2A_MSIL2B_20250103T103339_N0511_R108_T31TGJ_20250103T150000_V3.1.0'
    path = l2b(tmp_path / f'{name}.nc', '2025-01-03T10:33:39')
    triangle = Polygon([(X0 + 15, Y0 - 5), (X0 + 390, Y0 - 130), (X0 + 60, Y0 - 395)])
    expected = geometry_mask([triangle], out_shape=(SIZE, SIZE), transform=from_origin(X0, Y0, 20, 20),
                             invert=True).sum()
    rows = area.product_area_statistics(path, area.read_areas(gpd.GeoSeries([triangle], crs='EPSG:32631')))
    assert 0 < rows[0]['pixels'] == expected
