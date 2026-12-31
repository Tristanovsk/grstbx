"""
Export of the statistics of sites (lakes, bays...) for static web pages: a lake portal reads the files written
by :func:`export_web` and needs no server.

For each site, from the L2B (or L2A) products, date by date (:func:`grstbx.area.area_statistics`): the shares
of the site without data, under clouds and seen clear, its valid water, the share of that water in the
vegetation-like optical water types, and the statistics of the parameters. Two flags per date tell the page
what to show:

* ``full_view``: the site is seen whole (no data gap above ``max_nodata``, no cloud above ``max_cloud``);
* ``plants``: more than ``vegetation_max`` of the valid water is vegetation-like (floating plants, mixed
  pixels): the parameters, Chl-a first, are then not those of the water (e.g. Lake Waima since 2024).

Files (``outdir``)::

    manifest.json              format version, date, grstbx version, parameters (units), criteria, sites
    sites.geojson              outlines of the sites (lon/lat), with their id, name, area, dates
    sites/<id>/series.json     the time series, by column (null for a missing value)
    sites/<id>/statistics.csv  the table of area_statistics for the site
    sites/<id>/maps/<time>.png map of a parameter over the valid water, full-view dates (``maps``),
                               in lon/lat, with its bounds in series.json

Command line: ``grstbx-export-web`` (see :func:`main`).
"""

import argparse
import datetime
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .area import VEGETATION_LIKE, area_statistics, read_areas

#: version of the format of the files, for the pages that read them
FORMAT_VERSION = 1
#: parameters exported by default (L2B products of GRSl2bgen)
DEFAULT_PARAMS = ('Chla_OWTblend_Ta2025', 'SPM_OWTblend_Ta2025', 'Zsd_Lee15')
#: statistics exported by default
DEFAULT_STATISTICS = ('median', 'q25', 'q75', 'count')
#: parameters shown on a logarithmic scale
LOG_PREFIXES = ('Chla', 'SPM', 'TURB')


def _slug(name):
    """File-system and URL safe id of a site name."""
    slug = re.sub(r'[^a-z0-9]+', '-', str(name).lower()).strip('-')
    return slug or 'site'


def _ids(names):
    """Unique slugs of the site names."""
    ids, seen = [], {}
    for name in names:
        slug = _slug(name)
        seen[slug] = seen.get(slug, 0) + 1
        ids.append(slug if seen[slug] == 1 else f'{slug}-{seen[slug]}')
    return ids


def _values(series, digits=4):
    """List of a column for JSON: rounded to ``digits`` significant figures, None for a missing value."""
    out = []
    for v in series:
        if v is None or (isinstance(v, float) and not np.isfinite(v)) or pd.isna(v):
            out.append(None)
        elif isinstance(v, (bool, np.bool_)):
            out.append(bool(v))
        elif isinstance(v, (int, np.integer)):
            out.append(int(v))
        else:
            out.append(float(f'{float(v):.{digits}g}'))
    return out


def _describe(products, params):
    """Units and long names of the parameters, from the first product that has them."""
    from .app import _open_level

    out, missing = {}, list(params)
    for path in products.path:
        if not missing:
            break
        try:
            ds = _open_level(str(path))
        except Exception:  # noqa: BLE001 (an unreadable product: try the next one)
            continue
        for param in [p for p in missing if p in ds]:
            attrs = ds[param].attrs
            out[param] = {'units': str(attrs.get('units', '')),
                          'long_name': str(attrs.get('long_name', attrs.get('description', param)))}
            missing.remove(param)
    for param in missing:
        out[param] = {'units': '', 'long_name': param}
    for param in out:
        out[param]['log'] = param.startswith(LOG_PREFIXES)
    return out


def _flags(stats, max_nodata, max_cloud, vegetation_max):
    """Columns ``full_view`` and ``plants`` of a statistics table."""
    stats = stats.copy()
    stats['full_view'] = (stats['nodata'] <= max_nodata) & (stats['cloud'].fillna(np.inf) <= max_cloud)
    share = stats['vegetation_like_share'] if 'vegetation_like_share' in stats else pd.Series(np.nan, stats.index)
    stats['plants'] = share > vegetation_max
    return stats


def site_series(stats, params, statistics=DEFAULT_STATISTICS):
    """
    Time series of one site for the web page, by column.

    :param stats: rows of one site of :func:`grstbx.area.area_statistics`, with ``full_view`` and ``plants``
    :return: dict: ``time`` (ISO 8601, UTC), ``nodata``, ``cloud``, ``clear``, ``water_km2``,
             ``vegetation_like_share``, ``full_view``, ``plants``, ``product`` and ``params``
             (``{param: {statistic: [...]}}``)
    """
    stats = stats.sort_values('time')
    times = pd.to_datetime(stats['time'])
    series = {'time': [t.strftime('%Y-%m-%dT%H:%M:%SZ') for t in times],
              'product': [str(n) for n in stats['name']]}
    for column in ('nodata', 'cloud', 'clear', 'water_km2', 'vegetation_like_share', 'full_view', 'plants'):
        series[column] = _values(stats[column]) if column in stats else [None] * len(stats)
    series['params'] = {param: {stat: _values(stats[f'{param}_{stat}']) for stat in statistics
                                if f'{param}_{stat}' in stats} for param in params}
    return series


def _map_range(stats, param, log):
    """Colour range of the maps of a parameter: 5 and 95 % of the quartiles of the full-view dates."""
    low = stats.loc[stats.full_view, f'{param}_q25'] if f'{param}_q25' in stats else pd.Series(dtype=float)
    high = stats.loc[stats.full_view, f'{param}_q75'] if f'{param}_q75' in stats else pd.Series(dtype=float)
    low, high = low[np.isfinite(low)], high[np.isfinite(high)]
    if log:
        low, high = low[low > 0], high[high > 0]
    if low.empty or high.empty:
        return None
    vmin, vmax = float(np.quantile(low, 0.05)), float(np.quantile(high, 0.95))
    return (vmin, vmax) if vmax > vmin else None


def _to_lonlat(data, x, y, crs):
    """
    Image on a regular lon/lat grid (EPSG:4326) of the same size, by nearest neighbour, NaN outside the source.
    With pyproj rather than rasterio's reproject, which prints a NotGeoreferencedWarning with rasterio 1.3 when
    the maps are drawn in threads.

    :param data: 2D array (y, x)
    :param x: pixel centres, regularly spaced (CRS units)
    :param y: pixel centres, regularly spaced (CRS units)
    :return: the image (north up) and its bounds ``(west, south, east, north)``
    """
    import pyproj

    dx, dy = x[1] - x[0], y[1] - y[0]
    to_lonlat = pyproj.Transformer.from_crs(crs, 4326, always_xy=True)
    west, south, east, north = to_lonlat.transform_bounds(x.min() - abs(dx) / 2, y.min() - abs(dy) / 2,
                                                          x.max() + abs(dx) / 2, y.max() + abs(dy) / 2)
    ny, nx = data.shape
    lon = west + (np.arange(nx) + 0.5) * (east - west) / nx
    lat = north - (np.arange(ny) + 0.5) * (north - south) / ny
    xs, ys = pyproj.Transformer.from_crs(4326, crs, always_xy=True).transform(*np.meshgrid(lon, lat))
    i, j = np.rint((xs - x[0]) / dx).astype(int), np.rint((ys - y[0]) / dy).astype(int)
    inside = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    out = np.full((ny, nx), np.nan, dtype='float64')
    out[inside] = data[j[inside], i[inside]]
    return out, (west, south, east, north)


def write_map(path, geometry, geometry_crs, param, out, vmin, vmax, log=False, cmap='viridis', margin=0.1,
              row=None):
    """
    PNG map of a parameter of a product over the valid water of a site (transparent elsewhere), in lon/lat.

    :param path: product
    :param geometry: outline of the site (shapely), in ``geometry_crs``
    :param out: PNG file written
    :param vmin: lower end of the colour range
    :param vmax: upper end of the colour range
    :param log: logarithmic colour scale
    :param margin: of the image around the site (share of its size)
    :param row: row of the product table (CRS), optional
    :return: bounds ``[west, south, east, north]`` (degrees) of the image, or None if the site has no
             valid water in the product
    """
    import geopandas as gpd
    import matplotlib as mpl
    import matplotlib.image
    import shapely

    from .app import _open_level
    from .area import _crs

    ds = _open_level(str(path))
    crs = _crs(ds, None if row is None else dict(row))
    if crs is None:
        raise ValueError(f'no CRS for {path}')
    geometry = gpd.GeoSeries([geometry], crs=geometry_crs).to_crs(crs).iloc[0]
    xmin, ymin, xmax, ymax = geometry.bounds
    dx, dy = (xmax - xmin) * margin, (ymax - ymin) * margin
    ys = ds.y.values
    window = dict(x=slice(xmin - dx, xmax + dx),
                  y=slice(ymax + dy, ymin - dy) if ys[0] > ys[-1] else slice(ymin - dy, ymax + dy))
    sub = ds[[param, 'mask']].sel(**window)
    if sub.sizes['x'] == 0 or sub.sizes['y'] == 0:
        return None
    values = sub[param].squeeze(drop=True)
    shapely.prepare(geometry)
    inside = shapely.intersects_xy(geometry, *np.meshgrid(sub.x.values, sub.y.values))
    values = values.where((sub['mask'].squeeze(drop=True) == 0) & inside)
    if not np.isfinite(values.values).any():
        return None
    values = values.transpose('y', 'x')
    data, (west, south, east, north) = _to_lonlat(values.values, sub.x.values, sub.y.values, crs)
    norm = mpl.colors.LogNorm(vmin, vmax) if log else mpl.colors.Normalize(vmin, vmax)
    rgba = mpl.colormaps[cmap](norm(np.where(np.isfinite(data), data, vmin if not log else max(vmin, 1e-6))))
    rgba[..., 3] = np.isfinite(data)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    matplotlib.image.imsave(out, rgba)
    return [round(west, 6), round(south, 6), round(east, 6), round(north, 6)]


def export_web(products, sites, outdir, params=DEFAULT_PARAMS, statistics=DEFAULT_STATISTICS, name=None,
               max_nodata=0., max_cloud=0., vegetation_max=0.3, maps=None, cmap='viridis', workers=4,
               errors='warn'):
    """
    Files of a static web page of the water quality of sites (see the module docstring).

    :param products: table of :func:`grstbx.app.select_products`, or paths, glob patterns and folders
    :param sites: outlines of the sites (see :func:`grstbx.area.read_areas`)
    :param outdir: folder of the files (created)
    :param params: parameters exported
    :param statistics: statistics of the parameters (``median``, ``q25``, ``q75``, ``mean``, ``count``...)
    :param name: column of the names of the sites
    :param max_nodata: largest share of a site without data of a full-view date
    :param max_cloud: largest share of a site under clouds of a full-view date
    :param vegetation_max: largest share of the valid water in the vegetation-like optical water types
                           above which a date is flagged ``plants``
    :param maps: parameter mapped on the full-view dates (PNG), or None
    :param cmap: Matplotlib colour map of the maps
    :param workers: products read in parallel
    :param errors: see :func:`grstbx.area.area_statistics`
    :return: the manifest (dict)
    """
    import shapely

    from . import __version__
    from .app import catalogue, select_products

    if not isinstance(products, pd.DataFrame):
        products = select_products(catalogue(products))
    params = list(params)
    if maps and maps not in params:
        params.append(maps)
    stat_list = list(statistics)
    if maps:
        stat_list += [s for s in ('q25', 'q75') if s not in stat_list]   # colour range of the maps
    gdf = read_areas(sites, name=name)
    gdf['id'] = _ids(gdf['area'])
    stats = area_statistics(products, gdf[['area', 'geometry']], params=params, statistics=stat_list,
                            workers=workers, errors=errors, classes={'vegetation_like': VEGETATION_LIKE})
    if not stats.empty:
        stats = _flags(stats, max_nodata, max_cloud, vegetation_max)
    described = _describe(products, params)
    os.makedirs(os.path.join(outdir, 'sites'), exist_ok=True)

    entries, features = [], []
    lonlat = gdf.to_crs('EPSG:4326')
    for (_, site), (_, site_ll) in zip(gdf.iterrows(), lonlat.iterrows()):
        sdir = os.path.join(outdir, 'sites', site['id'])
        os.makedirs(sdir, exist_ok=True)
        rows = stats[stats['area'] == site['area']] if not stats.empty else stats
        series = site_series(rows, params, statistics) if len(rows) else {'time': [], 'params': {}}
        if maps and len(rows):
            log = described[maps]['log']
            crange = _map_range(rows, maps, log)

            def one_map(row, site=site, sdir=sdir, crange=crange, log=log):
                if not row.full_view or crange is None:
                    return None, None
                file = f"maps/{pd.Timestamp(row['time']):%Y%m%dT%H%M%S}.png"
                match = products[products.path == row.path]
                bounds = write_map(row.path, site.geometry, gdf.crs, maps, os.path.join(sdir, file), *crange,
                                   log=log, cmap=cmap, row=match.iloc[0] if len(match) else None)
                return (file, bounds) if bounds is not None else (None, None)

            ordered = [row for _, row in rows.sort_values('time').iterrows()]
            with ThreadPoolExecutor(max(1, workers or 1)) as pool:      # one product read per map
                drawn = list(pool.map(one_map, ordered))
            series['maps'] = {'param': maps, 'range': crange, 'cmap': cmap,
                              'files': [f for f, _ in drawn], 'bounds': [b for _, b in drawn]}
        with open(os.path.join(sdir, 'series.json'), 'w') as f:
            json.dump(series, f, allow_nan=False, separators=(',', ':'))
        if len(rows):
            rows.drop(columns=['path']).to_csv(os.path.join(sdir, 'statistics.csv'), index=False)
        n_full = int(rows['full_view'].sum()) if len(rows) else 0
        info = {'id': site['id'], 'name': str(site['area']),
                'area_km2': float(f"{rows['area_km2'].iloc[0]:.4g}") if len(rows) else None,
                'dates': int(len(rows)), 'full_view_dates': n_full,
                'first': series['time'][0] if series['time'] else None,
                'last': series['time'][-1] if series['time'] else None}
        entries.append(info)
        west, south, east, north = site_ll.geometry.bounds
        features.append({'type': 'Feature', 'properties': info,
                         'bbox': [west, south, east, north],
                         'geometry': json.loads(shapely.to_geojson(site_ll.geometry))})
    with open(os.path.join(outdir, 'sites.geojson'), 'w') as f:
        json.dump({'type': 'FeatureCollection', 'features': features}, f, allow_nan=False)
    manifest = {'format_version': FORMAT_VERSION,
                'created': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                'generator': f'grstbx {__version__}',
                'products': int(len(products)),
                'params': {p: described[p] for p in params}, 'statistics': list(statistics),
                'criteria': {'max_nodata': max_nodata, 'max_cloud': max_cloud, 'vegetation_max': vegetation_max,
                             'vegetation_like': {'layer': VEGETATION_LIKE[0], 'classes': list(VEGETATION_LIKE[1])}},
                'maps': maps, 'sites': entries}
    with open(os.path.join(outdir, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, allow_nan=False, indent=1)
    return manifest


def main(argv=None):
    """
    ``grstbx-export-web``: files of a static web page of the water quality of sites (lakes...), from the
    L2B products: time series per site, with the full-view and plant flags, and maps.

    ::

        grstbx-export-web /data/satellite/Sentinel-2/L2B_zarr/28PEV --sites lakes.geojson \\
            --maps Chla_OWTblend_Ta2025 -o portal/data
    """
    ap = argparse.ArgumentParser(prog='grstbx-export-web', description=main.__doc__.strip().split('\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('products', nargs='+', help='products, glob patterns or folders')
    ap.add_argument('--sites', required=True, help='vector file of the outlines of the sites (lon/lat if no CRS)')
    ap.add_argument('--name', help='column of the names of the sites (default: name, or the row number)')
    ap.add_argument('--params', nargs='+', default=list(DEFAULT_PARAMS))
    ap.add_argument('--statistics', nargs='+', default=list(DEFAULT_STATISTICS))
    ap.add_argument('--max-nodata', type=float, default=0., help='of a full-view date (share of the site)')
    ap.add_argument('--max-cloud', type=float, default=0., help='of a full-view date (share of the site)')
    ap.add_argument('--vegetation-max', type=float, default=0.3,
                    help='share of the valid water in vegetation-like types above which a date is flagged')
    ap.add_argument('--maps', help='parameter mapped on the full-view dates')
    ap.add_argument('--cmap', default='viridis')
    ap.add_argument('--tile')
    ap.add_argument('--start')
    ap.add_argument('--end')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('-o', '--outdir', required=True)
    a = ap.parse_args(argv)
    from .app import catalogue, select_products

    products = select_products(catalogue(a.products), tile=a.tile, start=a.start, end=a.end)
    manifest = export_web(products, a.sites, a.outdir, params=a.params, statistics=a.statistics, name=a.name,
                          max_nodata=a.max_nodata, max_cloud=a.max_cloud, vegetation_max=a.vegetation_max,
                          maps=a.maps, cmap=a.cmap, workers=a.workers)
    sites = manifest['sites']
    print(f"{len(sites)} sites, {sum(s['dates'] for s in sites)} dates "
          f"({sum(s['full_view_dates'] for s in sites)} full views) from {manifest['products']} products, "
          f'written to {a.outdir}')
