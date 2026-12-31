"""
Statistics of the GRS L2A / L2B products within areas (lakes, bays, stations...), date by date: how much of
the area is seen (no data, clouds), how much of it is valid water, and the water-quality parameters of that
water.

The tile cloud cover (``eo:cloud_cover``) says little about a small lake: a lake can be clear in a cloudy
tile, or hidden under the few clouds of a clear one, and the share of valid pixels in a polygon mixes the
clouds, the land and the pixels outside the swath. :func:`area_statistics` separates them, from the ``flags``
and ``mask`` of the products:

* ``nodata``: share of the area without data (``nodata`` flag, or no viewing angle in an L2A product: outside
  the swath, e.g. a partial copy of an acquisition);
* ``cloud``: share of the area under clouds or cloud shadows (OmniCloudMask flags of GRS, ``CLOUD_FLAGS``);
* ``clear``: share of the area seen, without data gap or cloud (``1 - nodata - cloud``);
* ``water``: share of the area that is valid water (``mask == 0``), and ``water_km2`` its area;
* for each parameter (L2B) or Rrs band (L2A): the statistics of its valid water pixels;
* optionally (``classes``), the share of the valid water in classes of a class layer, such as the
  vegetation-like optical water types (``VEGETATION_LIKE``), and the statistics of the parameters without
  those pixels (``exclude_classes``).

.. code-block:: python

    from grstbx import app, area

    products = app.select_products(app.find_products('/data/satellite/Sentinel-2/L2B_zarr/28PEV'))
    stats = area.area_statistics(products, 'waima.geojson', params=['Chla_OWTblend_Ta2025', 'SPM_obs2co'])
    full_view = stats[(stats.nodata == 0) & (stats.cloud == 0)]      # dates that see the whole lake

Command line: ``grstbx-area-statistics`` (see :func:`main`).
"""

import argparse
import logging
import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

#: flags of clouds and cloud shadows (names of the ``flag_names`` attribute of ``flags``, GRS >= 3.1)
CLOUD_FLAGS = ('OCM_Thick_Cloud', 'OCM_Thin_Cloud', 'OCM_Cloud_Shadow')
#: flags of the pixels without data
NODATA_FLAGS = ('nodata',)
#: layers defined wherever the L1C image has data (viewing angles of the GRS L2A products)
ANGLE_LAYERS = ('raa', 'vza')
#: statistics of the parameters over the valid water of an area
STATISTICS = ('median', 'q25', 'q75', 'mean', 'count')
#: optical water types of the L2B products that look like vegetation (floating plants, mixed pixels), as
#: (class layer, class numbers): 5b (8) and 11 of ``owt_index_Ta2025`` ('Cyanobacteria' in the class table of
#: GRSl2bgen, OBT5 in the Lake Waima notebooks); at Lake Waima, mostly floating vegetation and mixed pixels
VEGETATION_LIKE = ('owt_index_Ta2025', (8, 11))


def read_areas(areas, name=None):
    """
    Areas as a GeoDataFrame with a column ``area`` (their names).

    :param areas: vector file (GeoJSON, GeoPackage, shapefile...), GeoDataFrame, GeoSeries, shapely geometry
                  or list of geometries; geometries without CRS are in lon/lat (EPSG:4326)
    :param name: column of the names of the areas (default: ``name``, else ``area`` if there is one, else the
                 row number)
    :return: geopandas.GeoDataFrame (columns ``area`` and ``geometry``)
    """
    import geopandas as gpd

    if isinstance(areas, (str, os.PathLike)):
        gdf = gpd.read_file(areas)
    elif isinstance(areas, gpd.GeoDataFrame):
        gdf = areas.copy()
    elif isinstance(areas, gpd.GeoSeries):
        gdf = gpd.GeoDataFrame(geometry=areas)
    else:
        geometries = list(areas) if isinstance(areas, (list, tuple)) else [areas]
        gdf = gpd.GeoDataFrame(geometry=geometries, crs='EPSG:4326')
    if gdf.crs is None:
        gdf = gdf.set_crs('EPSG:4326')
    column = name or next((c for c in ('name', 'area') if c in gdf), None)
    names = gdf[column].astype(str).values if column else [str(i) for i in range(len(gdf))]
    return gpd.GeoDataFrame({'area': names}, geometry=gdf.geometry.values, crs=gdf.crs)


def _bits(flags, names):
    """Integer with the bits of the flags ``names`` (from the ``flag_names`` attribute of ``flags``), and the
    names found."""
    known = list(flags.attrs.get('flag_names', []))
    if isinstance(known, str):
        known = known.split()
    found = [n for n in names if n in known]
    return sum(1 << known.index(n) for n in found), found


def _layers(ds, params):
    """Parameter layers (name -> 2-D DataArray) of a product: the L2B parameters, or the Rrs bands of an
    L2A product (``Rrs_<wl>``)."""
    from .app import _is_l2a, _parameters

    if _is_l2a(ds):
        layers = {f'Rrs_{int(round(float(wl)))}': ds['Rrs'].sel(wl=wl) for wl in ds['Rrs'].wl.values}
    else:
        layers = {name: ds[name] for name in _parameters(ds)}
    if params is not None:
        layers = {name: layers[name] for name in params if name in layers}
    return {name: da.squeeze(drop=True) for name, da in layers.items()}


def _crs(ds, row):
    """CRS of a product: its ``spatial_ref`` (rioxarray), else that of its table row (STAC, tile)."""
    from types import SimpleNamespace

    from .app import _crs_of

    try:
        crs = ds.rio.crs
    except Exception:  # noqa: BLE001 (no rioxarray grid mapping)
        crs = None
    if crs is None and row:
        crs = _crs_of(SimpleNamespace(crs=row.get('crs'), tile=row.get('tile')))
    return crs


def _statistics(values, statistics):
    """Statistics of a 1-D array of the finite values of a parameter."""
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for stat in statistics:
            if stat == 'count':
                out[stat] = int(values.size)
            elif values.size == 0:
                out[stat] = np.nan
            elif stat == 'median':
                out[stat] = float(np.median(values))
            elif stat == 'mean':
                out[stat] = float(np.mean(values))
            elif stat == 'std':
                out[stat] = float(np.std(values))
            elif stat.startswith('q'):
                out[stat] = float(np.quantile(values, int(stat[1:]) / 100))
            else:
                raise ValueError(f'unknown statistic {stat}')
    return out


def _class_layer(ds, name):
    """2-D class layer (the best class along an extra dimension such as ``Nclasses``), or None."""
    if name not in ds:
        return None
    da = ds[name]
    return da.isel({d: 0 for d in da.dims if d not in ('x', 'y')}).squeeze(drop=True)


def product_area_statistics(path, areas, params=None, statistics=STATISTICS, cloud_flags=CLOUD_FLAGS,
                            nodata_flags=NODATA_FLAGS, row=None, classes=None, exclude_classes=()):
    """
    Statistics of one product within each area (see :func:`area_statistics`).

    :param path: product (Zarr store, NetCDF file or product folder, see :func:`grstbx.app.product_info`)
    :param areas: GeoDataFrame of :func:`read_areas`
    :param row: row of the product table (CRS, time, name...), optional
    :param classes: see :func:`area_statistics`
    :param exclude_classes: see :func:`area_statistics`
    :return: list of dicts, one per area that intersects the product
    """
    import shapely

    from .app import _image_time, _open_level

    ds = _open_level(str(path))
    crs = _crs(ds, None if row is None else dict(row))
    if crs is None:
        raise ValueError(f'no CRS for {path}')
    if 'mask' not in ds:
        raise ValueError(f'{path} has no valid-water mask (variable mask)')
    row = {} if row is None else dict(row)
    time = pd.Timestamp(row['time']) if pd.notna(row.get('time')) else pd.Timestamp(_image_time(ds, str(path)))
    name = row.get('name') or os.path.basename(str(path).rstrip('/'))
    ys, xs = ds.y.values, ds.x.values
    dx, dy = abs(float(xs[1] - xs[0])), abs(float(ys[1] - ys[0]))
    local = areas.to_crs(crs)
    cloud_bits, cloud_found = _bits(ds['flags'], cloud_flags) if 'flags' in ds else (0, [])
    nodata_bits, _ = _bits(ds['flags'], nodata_flags) if 'flags' in ds else (0, [])
    angle = next((a for a in ANGLE_LAYERS if a in ds), None)
    layers = _layers(ds, params)
    classes = dict(classes or {})
    unknown = set(exclude_classes) - set(classes)
    if unknown:
        raise ValueError(f'exclude_classes not in classes: {sorted(unknown)}')
    class_layers = {c: _class_layer(ds, layer) for c, (layer, _) in classes.items()}

    rows = []
    for area_name, geometry in zip(local['area'], local.geometry):
        xmin, ymin, xmax, ymax = geometry.bounds
        window = dict(x=slice(xmin, xmax), y=slice(ymax, ymin) if ys[0] > ys[-1] else slice(ymin, ymax))
        sub = ds[['mask']].sel(**window)
        if sub.sizes['x'] == 0 or sub.sizes['y'] == 0:     # area outside the product
            continue
        # pixels whose centre is inside the area or on its edge, as rasterio.features.geometry_mask (which prints a
        # NotGeoreferencedWarning in threads with rasterio 1.3, and whose silencing would not be thread-safe)
        shapely.prepare(geometry)
        inside = shapely.intersects_xy(geometry, *np.meshgrid(sub.x.values, sub.y.values))
        n = int(inside.sum())
        if n == 0:
            continue
        mask = ds['mask'].squeeze(drop=True).sel(**window).values
        flags = ds['flags'].squeeze(drop=True).sel(**window).values.astype('uint32') if 'flags' in ds else None
        nodata = np.zeros(inside.shape, bool)
        if flags is not None and nodata_bits:
            nodata |= (flags & np.uint32(nodata_bits)) != 0
        if angle is not None:
            values = ds[angle]
            values = values.isel({d: 0 for d in values.dims if d not in ('x', 'y')}).sel(**window).values
            nodata |= ~np.isfinite(values)
        cloud = ((flags & np.uint32(cloud_bits)) != 0) & ~nodata if flags is not None and cloud_bits else None
        water = (mask == 0) & ~nodata
        rec = {'area': area_name, 'time': time, 'name': name, 'path': str(path),
               'level': row.get('level'),
               'pixels': n, 'area_km2': n * dx * dy / 1e6,
               'nodata': float((nodata & inside).sum() / n),
               'cloud': float((cloud & inside).sum() / n) if cloud is not None else np.nan,
               'water': float((water & inside).sum() / n),
               'water_km2': float((water & inside).sum() * dx * dy / 1e6)}
        rec['clear'] = 1. - rec['nodata'] - (rec['cloud'] if np.isfinite(rec['cloud']) else 0.) \
            if cloud is not None else np.nan
        valid = water & inside
        in_class = {}
        for c, (layer, values) in classes.items():
            if class_layers[c] is None:            # class layer missing in the product
                rec[f'{c}_share'] = np.nan
                continue
            in_class[c] = np.isin(class_layers[c].sel(**window).values, list(values)) & valid
            rec[f'{c}_share'] = float(in_class[c].sum() / valid.sum()) if valid.any() else np.nan
        for c in exclude_classes:
            if c in in_class:
                valid = valid & ~in_class[c]
        for param, da in layers.items():
            values = da.sel(**window).values[valid]
            values = values[np.isfinite(values)]
            for stat, value in _statistics(values, statistics).items():
                rec[f'{param}_{stat}'] = value
        if cloud is None:
            logging.info('%s: no cloud flag among %s', name, list(cloud_flags))
        rows.append(rec)
    return rows


def area_statistics(products, areas, params=None, statistics=STATISTICS, name=None, cloud_flags=CLOUD_FLAGS,
                    nodata_flags=NODATA_FLAGS, workers=4, errors='warn', classes=None, exclude_classes=()):
    """
    Statistics of the products within areas, date by date: shares of the area without data, under clouds and
    seen clear, valid water (share and km²), and the statistics of the parameters over the valid water.

    The pixels count from the full-resolution grid of each product. A pixel without data (``nodata`` flag,
    or no viewing angle in an L2A product) counts in ``nodata`` only; a cloudy pixel (``cloud_flags``) with
    data in ``cloud``; ``nodata + cloud + clear = 1``. The valid water (``mask == 0`` of the product) is
    clear water by construction of the GRS mask.

    :param products: table of :func:`grstbx.app.find_products` / :func:`~grstbx.app.select_products` (one
                     product per acquisition: select them first), or paths, glob patterns and folders (see
                     :func:`grstbx.app.catalogue`; then the complete copy of each acquisition is selected)
    :param areas: see :func:`read_areas`
    :param params: parameters (L2B variables, or ``Rrs_<wl>`` of L2A); None: all of them
    :param statistics: of the parameters: ``median``, ``mean``, ``std``, ``count`` and quantiles ``qNN``
    :param name: column of the names of the areas (see :func:`read_areas`)
    :param cloud_flags: names of the flags of clouds and shadows (``flag_names`` of ``flags``)
    :param nodata_flags: names of the flags of the pixels without data
    :param workers: products read in parallel (threads)
    :param errors: ``'warn'``: skip a product that cannot be read, with a warning; ``'raise'``
    :param classes: ``{name: (class layer, class numbers)}``, e.g. ``{'vegetation_like': VEGETATION_LIKE}``:
                    column ``<name>_share``, share of the valid water in these classes (NaN where the
                    product has no such layer); the best class is used for a layer with several
    :param exclude_classes: names of ``classes`` whose pixels are left out of the statistics of the
                            parameters (e.g. the Chl-a of the water without the vegetation-like pixels)
    :return: pandas.DataFrame, one row per area and product (date), sorted by area and time: ``area``,
             ``time``, ``name``, ``path``, ``level``, ``pixels``, ``area_km2``, ``nodata``, ``cloud``,
             ``clear``, ``water``, ``water_km2``, ``<class>_share`` and ``<param>_<statistic>``
    """
    from .app import catalogue, select_products

    if not isinstance(products, pd.DataFrame):
        products = select_products(catalogue(products))
    gdf = read_areas(areas, name=name)

    def one(row):
        try:
            return product_area_statistics(row.path, gdf, params=params, statistics=statistics,
                                           cloud_flags=cloud_flags, nodata_flags=nodata_flags, row=row,
                                           classes=classes, exclude_classes=exclude_classes)
        except Exception as error:  # noqa: BLE001 (errors='warn': skip the product)
            if errors == 'raise':
                raise
            warnings.warn(f'{row.path}: {type(error).__name__}: {error}')
            return []

    rows_ = [row for _, row in products.iterrows()]
    if workers and workers > 1:
        with ThreadPoolExecutor(workers) as pool:
            results = list(pool.map(one, rows_))
    else:
        results = [one(row) for row in rows_]
    table = pd.DataFrame([rec for rows in results for rec in rows])
    if table.empty:
        return table
    return table.sort_values(['area', 'time'], kind='stable').reset_index(drop=True)


def main(argv=None):
    """
    ``grstbx-area-statistics``: statistics of the GRS L2A / L2B products within areas, date by date (no data,
    clouds, valid water, parameters).

    ::

        grstbx-area-statistics /data/satellite/Sentinel-2/L2B_zarr/28PEV --areas waima.geojson \\
            --params Chla_OWTblend_Ta2025 SPM_obs2co -o waima_l2b.csv
    """
    ap = argparse.ArgumentParser(prog='grstbx-area-statistics', description=main.__doc__.strip().split('\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('products', nargs='+', help='products, glob patterns or folders')
    ap.add_argument('--areas', required=True, help='vector file of the areas (lon/lat if no CRS)')
    ap.add_argument('--name', help='column of the names of the areas (default: name, or the row number)')
    ap.add_argument('--params', nargs='+', help='parameters (default: all)')
    ap.add_argument('--statistics', nargs='+', default=list(STATISTICS))
    ap.add_argument('--tile')
    ap.add_argument('--start')
    ap.add_argument('--end')
    ap.add_argument('--max-cloud-cover', type=float, help='of the tile (%%, STAC Items), before reading')
    ap.add_argument('--vegetation-share', action='store_true',
                    help='share of the valid water in the vegetation-like optical water types (L2B)')
    ap.add_argument('--exclude-vegetation', action='store_true',
                    help='statistics of the parameters without the vegetation-like pixels (L2B)')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('-o', '--output', required=True, help='.csv or .parquet')
    a = ap.parse_args(argv)
    from .app import catalogue, select_products

    products = select_products(catalogue(a.products), tile=a.tile, start=a.start, end=a.end,
                               max_cloud_cover=a.max_cloud_cover)
    vegetation = a.vegetation_share or a.exclude_vegetation
    table = area_statistics(products, a.areas, params=a.params, statistics=a.statistics, name=a.name,
                            workers=a.workers, classes={'vegetation_like': VEGETATION_LIKE} if vegetation else None,
                            exclude_classes=('vegetation_like',) if a.exclude_vegetation else ())
    if a.output.endswith('.parquet'):
        table.to_parquet(a.output, index=False)
    else:
        table.to_csv(a.output, index=False)
    n_areas = table['area'].nunique() if len(table) else 0
    print(f'{len(table)} rows ({len(products)} products, {n_areas} areas) written to {a.output}')
