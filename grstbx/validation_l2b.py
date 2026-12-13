"""
Validation of the GRSl2bgen Level-2B water-quality products (chlorophyll-a, suspended matter, turbidity...)
with in situ samples of the in situ validation database, on whole Sentinel-2 tiles.

The L2B products are read where they are, in the tree ``<root>/<tile>/YYYY/MM/DD/<name>/<name>.zarr`` (multiscale
Zarr, full resolution in group ``0``; NetCDF also read), with their GRS L2A product (``derived_from`` link of the
STAC Item beside the product) for the Rrs at the station.

The chain:

1. :func:`list_products`: the L2B products of a tile;
2. :func:`read_insitu`: the in situ samples of the harmonised datasets (``rephy``, ``molit``, ``srn``,
   ``archyd``, ``somlit``...) on the tile, times in UTC (REPHY local times converted), surface samples only;
3. :func:`matchup_table`: one row per image and station with an in situ sample within ``max_lag``: the in situ
   values, and the statistics of the valid L2B pixels (L2A ``mask == 0``) in a box around the station: medians of
   every L2B variable, optical water types, L2B flags, L2A Rrs and their homogeneity. The quality criteria stay
   columns (:func:`quality`), to be changed afterwards (e.g. in the dashboard);
4. :func:`long_table`: one row per matchup, in situ variable and algorithm (:data:`PAIRS`);
5. :func:`metrics_table`: agreement statistics (log-ratio based: MdSA, SSPB...) by variable and algorithm.

Example
-------
>>> from grstbx import validation_l2b as v2b
>>> products = v2b.list_products('30TWT')
>>> insitu = v2b.read_insitu(['rephy', 'molit'], bounds=v2b.tile_bounds(products.path[0]))
>>> table = v2b.matchup_table(products, insitu)
>>> v2b.metrics_table(v2b.long_table(table[v2b.quality(table)]))
"""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .matchup import matchup_metrics

#: root of the L2B products (``<root>/<tile>/YYYY/MM/DD/<name>/``; ``GRSTBX_L2B_ROOT`` to change it)
L2B_ROOT = os.environ.get('GRSTBX_L2B_ROOT', '/data/satellite/Sentinel-2/L2B_zarr')
#: harmonised datasets of the in situ validation database (``GRSTBX_INSITU_DB`` to change it)
INSITU_DB = os.environ.get('GRSTBX_INSITU_DB', '/data/insitu/validation_db/harmonised')
#: in situ variable -> L2B variables that estimate it
PAIRS = {
    'chla': ('Chla_OC2nasa', 'Chla_M09B', 'Chla_NIRB', 'Chla_OWTblend_Ta2025'),
    'turbidity': ('TURB_dogliotti',),
    'tss': ('SPM_nechad', 'SPM_obs2co', 'SPM_OWTblend_Ta2025'),
    'secchi': ('Zsd_Lee15',),
    'acdom440': ('acdom_B15', 'adg443_QAAv6'),
}
#: other L2B variables extracted (no in situ counterpart in the French coastal datasets)
EXTRA = ('Kd490_KD2', 'Kd490_Lee13', 'Kd_par', 'Kd_par_Mo07', 'Kd_par_Lee05', 'Zeu_Lee05', 'adg443_QAAv6Chl')
#: optical water type classifications of the L2B (``owt_index_<name>``, ``owt_dist_<name>``)
OWT = ('Spyrakos2018', 'Bi2024', 'Ta2025', 'invRrsWT')
#: bits of ``flags_l2b`` counted as suspect: SWIR module high, negative Rrs high, negative Rrs with SWIR
L2B_SUSPECT_BITS = (3, 6, 7)
#: L2A bands read at the station
RRS_BANDS = (443, 490, 560, 665, 705, 740, 783, 842, 865)
#: in situ columns read from the harmonised datasets (those present)
INSITU_COLUMNS = ('chla', 'chla_hplc', 'chla_method', 'turbidity', 'turbidity_unit', 'tss', 'secchi', 'acdom440',
                  'qc_flag', 'qc_chla', 'qc_turbidity', 'qc_tss', 'src_sampling_level', 'src_sampling_depth',
                  'src_tide', 'src_secchi_depth', 'time_precision')
#: datasets whose ``time`` is local time (converted to UTC with this time zone)
LOCAL_TIME = {'rephy': 'Europe/Paris'}
#: unit of the turbidity of the datasets without a ``turbidity_unit`` column
DEFAULT_TURBIDITY_UNIT = {'molit': 'NTU'}
#: sampling levels kept (surface); observations without a level are kept
SURFACE_LEVELS = ('Surface (0-1m)', 'Surface-Fond (profondeur <3 m)', 'surface', 'Surface')
#: in situ quality flags kept, per dataset and variable: (column, accepted values). MOLIT: SeaDataNet-like flags
#: (1 good, 2 probably good); REPHY: quality levels (0 good, 1 not qualified; 2 doubtful left out)
INSITU_QC = {('molit', 'turbidity'): ('qc_turbidity', (1, 2)),
             ('rephy', 'chla'): ('qc_chla', (0, 1)),
             ('rephy', 'turbidity'): ('qc_turbidity', (0, 1))}
#: default quality criteria (see :func:`quality`)
QC = {'max_lag_h': 3, 'min_valid': 0.5, 'max_cv': 0.3, 'max_suspect': 0.0}


# ------------------------------------------------------------------------------------------------------------
# products
# ------------------------------------------------------------------------------------------------------------

_NAME = re.compile(r'^(S2[ABC])_MSIL2B_(\d{8}T\d{6})_N(\d{4})_R(\d{3})_T(\w{5})_')


def list_products(tile, root=L2B_ROOT, start=None, end=None):
    """
    L2B products of a tile: one row per product (``.zarr`` preferred to ``.nc`` of the same name).

    :return: DataFrame with name, path, platform, time (UTC, from the name), baseline, orbit, tile
    """
    rows = {}
    for path in sorted(Path(root, tile).glob('[12][0-9][0-9][0-9]/[01][0-9]/[0-3][0-9]/*/*')):
        if path.suffix not in ('.zarr', '.nc') or path.name.endswith('_ql_l2b.png'):
            continue
        m = _NAME.match(path.name)
        if not m:
            continue
        name = path.name[:-len(path.suffix)]
        if name in rows and rows[name]['path'].endswith('.zarr'):
            continue
        rows[name] = {'name': name, 'path': str(path), 'platform': f'sentinel-2{m.group(1)[-1].lower()}',
                      'time': pd.Timestamp(m.group(2)), 'baseline': m.group(3), 'orbit': int(m.group(4)),
                      'tile': m.group(5)}
    out = pd.DataFrame(list(rows.values()), columns=['name', 'path', 'platform', 'time', 'baseline', 'orbit',
                                                     'tile'])
    if start is not None:
        out = out[out.time >= pd.Timestamp(start)]
    if end is not None:
        out = out[out.time <= pd.Timestamp(end)]
    return out.sort_values('time').reset_index(drop=True)


def open_product(path):
    """L2B (or L2A) product at full resolution: group ``0`` of a multiscale Zarr, else the store or the NetCDF."""
    path = str(path)
    if path.endswith('.zarr'):
        try:
            return xr.open_zarr(path, group='0')
        except (FileNotFoundError, KeyError, ValueError):
            return xr.open_zarr(path)
    return xr.open_dataset(path, chunks={})


def l2a_path(l2b_path):
    """GRS L2A product of an L2B product: ``derived_from`` link of its STAC Item, else None."""
    item = Path(l2b_path).with_suffix('.json')
    if not item.exists():
        return None
    for link in json.loads(item.read_text()).get('links', []):
        if link.get('rel') == 'derived_from':
            href = Path(link['href'].rstrip('/'))
            if href.suffix in ('.zarr', '.nc') and href.exists():
                return str(href)
            if href.with_name(href.name + '.zarr').exists():
                return str(href.with_name(href.name + '.zarr'))
            if href.is_dir():                         # the folder of the product: the product inside
                found = sorted(href.glob('*.zarr')) or sorted(href.glob('*.nc'))
                if found:
                    return str(found[0])
    return None


def _grid(ds):
    """CRS (EPSG code or WKT) and the x, y coordinates of the pixel centres."""
    crs = None
    if 'spatial_ref' in ds.variables:
        crs = ds.spatial_ref.attrs.get('crs_wkt') or ds.spatial_ref.attrs.get('spatial_ref')
    return crs, ds.x.values, ds.y.values


def tile_bounds(path):
    """(lon_min, lat_min, lon_max, lat_max) of a product, from its STAC Item, else from its grid."""
    item = Path(path).with_suffix('.json')
    if item.exists():
        coords = np.array(json.loads(item.read_text())['geometry']['coordinates'][0])
        return coords[:, 0].min(), coords[:, 1].min(), coords[:, 0].max(), coords[:, 1].max()
    from pyproj import Transformer
    crs, x, y = _grid(open_product(path))
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(
        [x.min(), x.max(), x.min(), x.max()], [y.min(), y.min(), y.max(), y.max()])
    return min(lon), min(lat), max(lon), max(lat)


# ------------------------------------------------------------------------------------------------------------
# in situ samples
# ------------------------------------------------------------------------------------------------------------

def read_insitu(datasets=('rephy', 'molit'), bounds=None, start='2015-06-23', end=None, db=INSITU_DB,
                surface_only=True):
    """
    In situ samples of the harmonised datasets, with at least one variable of :data:`PAIRS`.

    - times in UTC (``LOCAL_TIME`` datasets converted: REPHY gives the French local time); REPHY times at
      exactly 00:00 have no hour (``time_precision`` set to ``day``);
    - surface samples only (``src_sampling_level`` in :data:`SURFACE_LEVELS`) unless ``surface_only=False``;
    - ``station``: the site name, positions = median of the visits of the station.

    :param bounds: (lon_min, lat_min, lon_max, lat_max)
    :return: DataFrame, one row per sample: dataset, station, obs_id, time_insitu, lat, lon and the in situ
             columns of :data:`INSITU_COLUMNS` present
    """
    frames = []
    for name in datasets:
        with xr.open_dataset(Path(db, f'{name}.nc')) as ds:
            keep = [c for c in ('obs_id', 'time', 'lat', 'lon', 'site_name', 'subsource') + INSITU_COLUMNS
                    if c in ds.variables]
            df = ds[keep].to_dataframe().reset_index(drop=True)
        sel = np.ones(len(df), bool)
        if bounds is not None:
            sel &= df.lon.between(bounds[0], bounds[2]).values & df.lat.between(bounds[1], bounds[3]).values
        df = df[sel]
        values = [c for c in PAIRS if c in df]
        df = df[df[values].notna().any(axis=1)]
        if surface_only and 'src_sampling_level' in df:
            lev = df.src_sampling_level.fillna('').astype(str).str.strip()
            df = df[(lev == '') | lev.isin(SURFACE_LEVELS)]
        df = df.copy()
        if 'time_precision' not in df:
            df['time_precision'] = 'minute'
        t = pd.to_datetime(df.time)
        if name in LOCAL_TIME:
            no_hour = (t.dt.hour == 0) & (t.dt.minute == 0)
            df.loc[no_hour, 'time_precision'] = 'day'
            local = t.where(~no_hour, t + pd.Timedelta('12h'))          # date only: noon
            t = (local.dt.tz_localize(LOCAL_TIME[name], ambiguous='NaT', nonexistent='shift_forward')
                 .dt.tz_convert('UTC').dt.tz_localize(None))
        df['time_insitu'] = t
        df = df[df.time_insitu.notna()]
        if start is not None:
            df = df[df.time_insitu >= pd.Timestamp(start)]
        if end is not None:
            df = df[df.time_insitu <= pd.Timestamp(end)]
        df['dataset'] = name
        if 'turbidity' in df and DEFAULT_TURBIDITY_UNIT.get(name):
            unit = df.get('turbidity_unit', pd.Series('', index=df.index)).fillna('').astype(str)
            df['turbidity_unit'] = unit.where(unit != '', DEFAULT_TURBIDITY_UNIT[name])
        site = df.site_name if 'site_name' in df else df.get('subsource', pd.Series(name, index=df.index))
        df['station'] = site.fillna(name).astype(str)
        pos = df.groupby('station')[['lat', 'lon']].median()
        df['lat'] = df.station.map(pos.lat)
        df['lon'] = df.station.map(pos.lon)
        frames.append(df.drop(columns=[c for c in ('time', 'site_name') if c in df]))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return out.sort_values(['dataset', 'station', 'time_insitu']).reset_index(drop=True)


def stations_on_grid(insitu, path):
    """Stations of the in situ samples with their pixel (row, col) on the grid of a product; outside dropped."""
    from pyproj import Transformer
    st = insitu.groupby(['dataset', 'station'], as_index=False)[['lat', 'lon']].first()
    crs, x, y = _grid(open_product(path))
    ex, ny = Transformer.from_crs(4326, crs, always_xy=True).transform(st.lon.values, st.lat.values)
    dx, dy = x[1] - x[0], y[1] - y[0]
    st['col'] = np.floor((np.asarray(ex) - (x[0] - dx / 2)) / dx).astype(int)
    st['row'] = np.floor((np.asarray(ny) - (y[0] - dy / 2)) / dy).astype(int)
    inside = st.col.between(0, len(x) - 1) & st.row.between(0, len(y) - 1)
    return st[inside].reset_index(drop=True)


# ------------------------------------------------------------------------------------------------------------
# extraction at the stations
# ------------------------------------------------------------------------------------------------------------

def _box(ds, row, col, size):
    h = size // 2
    return ds.isel(y=slice(max(row - h, 0), row + h + 1), x=slice(max(col - h, 0), col + h + 1))


def _mode(values):
    v = values[np.isfinite(values)]
    if not v.size:
        return np.nan
    u, n = np.unique(v, return_counts=True)
    return float(u[np.argmax(n)])


def extract_l2b(ds, row, col, size=3, variables=None):
    """
    Statistics of the valid L2B pixels (``mask == 0``) in a ``size`` x ``size`` box centred on (row, col).

    :return: dict: n_window, n_valid, frac_valid, frac_suspect (valid pixels with a suspect ``flags_l2b`` bit),
             for each variable its median (``<var>``) and, for the PAIRS variables, ``<var>_cv`` (coefficient of
             variation), for each OWT classification the most frequent class (``owt_<name>``) and the median
             spectral angle of the best class (``owt_dist_<name>``)
    """
    variables = variables or [v for vs in PAIRS.values() for v in vs] + list(EXTRA)
    box = _box(ds, row, col, size)
    names = [v for v in variables if v in box] + [v for v in ('mask', 'flags_l2b') if v in box]
    names += [f'owt_{k}_{o}' for o in OWT for k in ('index', 'dist') if f'owt_{k}_{o}' in box]
    box = box[names].load()
    valid = (box['mask'].values == 0) if 'mask' in box else np.ones((box.sizes['y'], box.sizes['x']), bool)
    n_win, n = valid.size, int(valid.sum())
    out = {'n_window': n_win, 'n_valid': n, 'frac_valid': n / max(n_win, 1)}
    if 'flags_l2b' in box and n:
        bits = np.zeros_like(valid)
        f = box['flags_l2b'].values.astype(np.uint64)
        for b in L2B_SUSPECT_BITS:
            bits |= (f >> np.uint64(b)) & np.uint64(1) == 1
        out['frac_suspect'] = float((bits & valid).sum() / n)
    else:
        out['frac_suspect'] = np.nan
    pair_vars = {v for vs in PAIRS.values() for v in vs}
    for v in variables:
        if v not in box:
            out[v] = np.nan
            continue
        a = box[v].values[valid].astype(float) if n else np.array([])
        a = a[np.isfinite(a)]
        out[v] = float(np.median(a)) if a.size else np.nan
        if v in pair_vars:
            out[f'{v}_cv'] = float(a.std() / a.mean()) if a.size > 1 and a.mean() != 0 else np.nan
    for o in OWT:
        for k in ('index', 'dist'):
            var = f'owt_{k}_{o}'
            key = f'owt_{o}' if k == 'index' else f'owt_dist_{o}'
            if var not in box or not n:
                out[key] = np.nan
                continue
            da = box[var]
            if 'Nclasses' in da.dims:
                da = da.isel(Nclasses=0)
            a = da.values[valid].astype(float)
            out[key] = _mode(a) if k == 'index' else (float(np.nanmedian(a)) if np.isfinite(a).any() else np.nan)
    return out


def extract_l2a(ds, row, col, size=3, bands=RRS_BANDS):
    """Medians of the valid L2A pixels (``mask == 0``, finite Rrs) in the box: Rrs_<wl>, cv560, aot550, BRDFg."""
    box = _box(ds, row, col, size)
    names = [v for v in ('Rrs', 'mask', 'aot550', 'BRDFg', 'sza', 'vza') if v in box]
    box = box[names]
    wls = [w for w in bands if w in box.wl.values]
    box = box.sel(wl=wls).load()
    valid = np.isfinite(box.Rrs.values).all(0)
    if 'mask' in box:
        valid &= box['mask'].values == 0
    n = int(valid.sum())
    out = {'n_valid_l2a': n}
    for k, w in enumerate(wls):
        out[f'Rrs_{w}'] = float(np.median(box.Rrs.values[k][valid])) if n else np.nan
    if n > 1 and 560 in wls:
        r = box.Rrs.values[wls.index(560)][valid]
        out['cv560'] = float(r.std() / r.mean()) if r.mean() != 0 else np.nan
    else:
        out['cv560'] = np.nan
    for v, key in (('aot550', 'aot550'), ('BRDFg', 'BRDFg'), ('sza', 'sza'), ('vza', 'vza')):
        if v in box and n:
            a = box[v].values
            a = a[valid] if a.shape == valid.shape else a.ravel()
            out[key] = float(np.nanmedian(a)) if np.isfinite(a).any() else np.nan
        else:
            out[key] = np.nan
    return out


def _nearest_samples(insitu, t, max_lag):
    """Per station, the sample nearest in time to ``t`` within ``max_lag`` (with any PAIRS variable)."""
    lag = insitu.time_insitu - t
    cand = insitu[lag.abs() <= max_lag].copy()
    if cand.empty:
        return cand
    cand['lag_h'] = (cand.time_insitu - t).dt.total_seconds() / 3600
    cand['_abs'] = cand.lag_h.abs()
    return cand.sort_values('_abs').groupby(['dataset', 'station'], as_index=False).first().drop(columns='_abs')


def _one_product(prod, insitu, stations, max_lag, size, with_l2a):
    samples = _nearest_samples(insitu, prod.time, max_lag)
    if samples.empty:
        return [], 'no_insitu'
    samples = samples.merge(stations[['dataset', 'station', 'row', 'col']], on=['dataset', 'station'])
    if samples.empty:
        return [], 'no_station'
    ds = open_product(prod.path)
    l2a = None
    if with_l2a:
        p = l2a_path(prod.path)
        l2a = open_product(p) if p else None
    rows = []
    for s in samples.itertuples(index=False):
        rec = {'image': prod.name, 'platform': prod.platform, 'time': prod.time, 'tile': prod.tile}
        rec.update(s._asdict())
        rec.update(extract_l2b(ds, s.row, s.col, size))
        if l2a is not None and rec['n_valid']:      # no valid L2B pixel (cloud...): no L2A read
            rec.update(extract_l2a(l2a, s.row, s.col, size))
        rows.append(rec)
    return rows, ('ok' if l2a is not None or not with_l2a else 'ok_no_l2a')


def matchup_table(products, insitu, max_lag='1D', size=3, workers=4, with_l2a=True, log=print):
    """
    Matchups of L2B products and in situ samples: for each product, each station with a sample within
    ``max_lag`` (the nearest one), the statistics of :func:`extract_l2b` (and :func:`extract_l2a`) in a ``size``
    x ``size`` box centred on the station.

    :param products: :func:`list_products` (one tile)
    :param insitu: :func:`read_insitu`
    :return: DataFrame, one row per image and station
    """
    max_lag = pd.Timedelta(max_lag)
    if products.empty or insitu.empty:
        return pd.DataFrame()
    stations = stations_on_grid(insitu, products.path.iloc[0])
    insitu = insitu.merge(stations[['dataset', 'station']], on=['dataset', 'station'])
    t0, done, rows, states = time.time(), 0, [], {}

    def run(prod):
        try:
            return _one_product(prod, insitu, stations, max_lag, size, with_l2a)
        except Exception as exc:                      # a broken product does not stop the table
            return [], f'failed: {type(exc).__name__}: {exc}'

    with ThreadPoolExecutor(workers) as pool:
        for prod, (out, state) in zip(products.itertuples(index=False), pool.map(run, products.itertuples(index=False))):
            rows += out
            done += 1
            key = state.split(':')[0]
            states[key] = states.get(key, 0) + 1
            if state.startswith('failed'):
                log(f'{prod.name}: {state}')
            if log and (done % 50 == 0 or done == len(products)):
                log(f'{done}/{len(products)} products, {len(rows)} matchups, {states}, {time.time() - t0:.0f} s')
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    first = ['image', 'platform', 'time', 'tile', 'dataset', 'station', 'lat', 'lon', 'row', 'col', 'obs_id',
             'time_insitu', 'lag_h', 'time_precision']
    return table[[c for c in first if c in table] + [c for c in table if c not in first]].sort_values(
        ['dataset', 'station', 'time']).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------------------
# quality, long format, statistics
# ------------------------------------------------------------------------------------------------------------

def quality(table, max_lag_h=QC['max_lag_h'], min_valid=QC['min_valid'], max_cv=QC['max_cv'],
            max_suspect=QC['max_suspect'], hour_known=True):
    """
    Matchups meeting the quality criteria: in situ sample within ``max_lag_h`` hours (tides: a few hours at
    most on the coast), at least ``min_valid`` of the box valid, no more than ``max_suspect`` of the valid
    pixels with a suspect L2B flag, coefficient of variation of Rrs(560) in the box below ``max_cv``, sampling
    hour known (``hour_known``).

    :return: boolean Series aligned with the table
    """
    ok = (table.lag_h.abs() <= max_lag_h) & (table.frac_valid >= min_valid) & (table.n_valid >= 1)
    if max_suspect is not None and 'frac_suspect' in table:
        ok &= table.frac_suspect.fillna(0) <= max_suspect
    if max_cv is not None and 'cv560' in table:
        ok &= ~(table.cv560 > max_cv)
    if hour_known and 'time_precision' in table:
        ok &= table.time_precision != 'day'
    return ok


def long_table(table, pairs=PAIRS, insitu_qc=INSITU_QC):
    """
    One row per matchup, in situ variable and L2B algorithm: ``variable``, ``algorithm``, ``insitu`` and
    ``sat`` (and ``sat_cv``), with the columns of the matchup that describe it. In situ values whose quality
    flag is not accepted by ``insitu_qc`` (:data:`INSITU_QC`; None: all kept) are left out.
    """
    keep = [c for c in table if c not in {v for vs in pairs.values() for v in vs}
            and not c.endswith('_cv') and c not in pairs]
    frames = []
    for var, algos in pairs.items():
        if var not in table:
            continue
        for algo in algos:
            if algo not in table:
                continue
            df = table[keep].copy()
            df['variable'], df['algorithm'] = var, algo
            df['insitu'], df['sat'] = table[var].astype(float), table[algo].astype(float)
            df['sat_cv'] = table.get(f'{algo}_cv', np.nan)
            ok = np.isfinite(df.insitu) & np.isfinite(df.sat)
            for (dataset, v), (col, accepted) in (insitu_qc or {}).items():
                if v == var and col in table:
                    ok &= ~((table.dataset == dataset) & ~table[col].isin(accepted))
            frames.append(df[ok])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def metrics_table(long, by=('variable', 'algorithm'), min_n=3):
    """Agreement statistics (:func:`grstbx.matchup.matchup_metrics`, sat vs in situ) by group of a long table."""
    rows = {}
    for key, g in long.groupby(list(by)):
        if len(g) >= min_n:
            rows[key] = matchup_metrics(g.insitu.values, g.sat.values)
    if not rows:
        return pd.DataFrame(index=pd.MultiIndex.from_tuples([], names=list(by)))
    out = pd.DataFrame.from_dict(rows, orient='index')
    out.index.names = list(by)
    return out


# ------------------------------------------------------------------------------------------------------------
# command line
# ------------------------------------------------------------------------------------------------------------

def main(argv=None):
    """
    ``grstbx-validation-l2b``: matchups of the GRSl2bgen L2B products of a tile with in situ samples.

    ::

        grstbx-validation-l2b matchups --tile 30TWT --datasets rephy molit -o l2b_30TWT.csv
    """
    ap = argparse.ArgumentParser(prog='grstbx-validation-l2b', description=main.__doc__.strip().split('\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='step', required=True)
    p = sub.add_parser('matchups')
    p.add_argument('--tile', required=True)
    p.add_argument('--root', default=L2B_ROOT)
    p.add_argument('--datasets', nargs='+', default=['rephy', 'molit'])
    p.add_argument('--db', default=INSITU_DB)
    p.add_argument('--start', default='2015-06-23')
    p.add_argument('--end')
    p.add_argument('--max-lag', default='1D', help='in situ samples kept within this lag (filter later)')
    p.add_argument('--size', type=int, default=3, help='box around the station (pixels)')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--no-l2a', action='store_true', help='do not read the Rrs of the L2A products')
    p.add_argument('--limit', type=int, help='first products only (test)')
    p.add_argument('-o', '--output', required=True, help='.csv or .parquet')
    a = ap.parse_args(argv)

    products = list_products(a.tile, a.root, a.start, a.end)
    if a.limit:
        products = products.head(a.limit)
    insitu = read_insitu(a.datasets, bounds=tile_bounds(products.path.iloc[0]), start=a.start, end=a.end, db=a.db)
    print(f'{len(products)} L2B products of {a.tile}, {len(insitu)} in situ samples '
          f'({insitu.groupby("dataset").size().to_dict()})', flush=True)
    table = matchup_table(products, insitu, max_lag=a.max_lag, size=a.size, workers=a.workers,
                          with_l2a=not a.no_l2a)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == '.parquet':
        table.to_parquet(out, index=False)
    else:
        table.to_csv(out, index=False)
    ok = quality(table) if len(table) else []
    print(f'{len(table)} matchups (image x station), {int(np.sum(ok))} meeting the default criteria -> {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
