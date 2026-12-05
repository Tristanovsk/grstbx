"""
Sentinel-2 L1C subsets of 5 km x 5 km around the WATERHYPERNET (HYPERNETS) sites, for the matchups of GRS L2A
with the HYPERNETS remote sensing reflectance: the chain of ``aeronet_oc_s2_subsets.py`` (same subsets, plans,
STAC Items and catalogue) with the HYPERNETS measurements of the validation database, in the bucket
``hypernets``::

    /data/satellite/validation/hypernets/
        sentinel-2/l1c/<site>/YYYY/MM/DD/<name>.nc, .json, _ql.png
        stac/s2-l1c-hypernets/...      stations.geojson      work/plans, work/download (not in the bucket)

Measurements: ``hypernets.nc`` of the validation database, quality flag 0 only (QC-approved releases); a
site is the first part of ``subsource`` (``VEIT_H_...`` and ``VEIT_P_...`` are VEIT). Positions: the site
list of https://waterhypernet.org/data/ (GAIT is at 45.0 N, 10.0 E in the database), the median position of
the database otherwise.

VEIT is the Acqua Alta tower, AAOT of AERONET-OC: the subsets of AAOT (same image, box 40 m apart) are
reused (hard links) instead of downloaded again; their Items are rewritten for VEIT.

The STAC properties keep the prefix ``aeronet_oc:`` (station, sites, lon, lat, n_obs, dt_min), read by
``grstbx.validation.read_items``; ``n_obs_lev20`` counts the measurements of quality flag 0.

Usage (as aeronet_oc_s2_subsets.py)::

    python hypernets_s2_subsets.py stations
    python hypernets_s2_subsets.py plan [--stations BEFR ...]
    python hypernets_s2_subsets.py run [--stations BEFR ...] [--workers 3]
    python hypernets_s2_subsets.py catalog

Then GRS and the matchups::

    grstbx-validation grs --root /data/satellite/validation/hypernets
    # matchups: grstbx.validation.matchup_table(items, root=..., reader=functools.partial(read_hypernets, ...))
"""

import json
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aeronet_oc_s2_subsets as base  # noqa: E402

HYPERNETS = '/data/insitu/validation_db/harmonised/hypernets.nc'
AERONET_OUT = base.OUT                              # subsets of the AERONET-OC stations (reused for VEIT)
REUSE = {'VEIT': 'AAOT'}                            # HYPERNETS site -> AERONET-OC station at the same place

#: positions of https://waterhypernet.org/data/ (Release2 site list, read 2026-12-02): lat, lon
POSITIONS = {
    'GAIT': (45.57694, 10.57944),
    'LPAR': (-34.81799, -57.89591),
    'VEIT': (45.31425, 12.50825),
    'O1BE': (51.24640, 2.91933),
    'BEFR': (43.44231, 5.09718),
    'MAFR': (45.54765, -1.04050),
    'WRUK': (51.46380, -0.52927),
    'CBUS': (39.12351, -76.34890),
    'TBBE': (51.53277, 2.95510),
    'THFR': (43.43486, 3.66416),
}

# the bucket of HYPERNETS: same layout as aeronet-oc, its own root and collection
base.DATA_ROOT = Path('/data/satellite/validation/hypernets')
base.OUT = base.DATA_ROOT / 'sentinel-2' / 'l1c'
base.L2A = base.DATA_ROOT / 'sentinel-2' / 'l2a'
base.STAC_DIR = base.DATA_ROOT / 'stac'
base.WORK_ROOT = base.DATA_ROOT / 'work'
base.PLANS = base.WORK_ROOT / 'plans'
# full L1C images, deleted after subsetting: HYPERNETS_DOWNLOAD=<dir> puts them on another disk (SSD)
base.WORK = Path(os.environ.get('HYPERNETS_DOWNLOAD', base.WORK_ROOT / 'download'))
base.BUCKET = 'hypernets'
base.BUCKET_DIR = Path('/data/satellite/s3') / base.BUCKET
base.COLLECTION = 's2-l1c-hypernets'


def hypernets_obs(start=base.START):
    """HYPERNETS measurements of quality flag 0: site, time, lon, lat, level (2: flag 0)."""
    import xarray as xr

    with xr.open_dataset(HYPERNETS) as ds:
        obs = ds[['subsource', 'time', 'lat', 'lon', 'qc_flag']].to_dataframe().reset_index(drop=True)
    obs = obs[obs.qc_flag == 0]
    obs['site'] = obs.subsource.astype(str).str.split('_').str[0]
    for site, (lat, lon) in POSITIONS.items():
        obs.loc[obs.site == site, ['lat', 'lon']] = lat, lon
    obs['level'] = 2
    return obs[obs.time >= start][['site', 'time', 'lon', 'lat', 'level']].reset_index(drop=True)


def stations(obs=None):
    """Sites (one station per site code), positions of :data:`POSITIONS` or of the database."""
    obs = hypernets_obs() if obs is None else obs
    st = obs.groupby('site').agg(lon=('lon', 'median'), lat=('lat', 'median'), n_obs=('time', 'size'),
                                 first=('time', 'min'), last=('time', 'max'))
    st['sites'] = [[s] for s in st.index]
    st.index.name = 'station'
    return st[['lon', 'lat', 'sites', 'n_obs', 'first', 'last']].sort_values('n_obs', ascending=False)


def _reused(row):
    """Subset and Item of the AERONET-OC station at the same place for the same image, or None."""
    station = REUSE.get(row['station'])
    if not station:
        return None
    nc = (AERONET_OUT / station / f"{pd.Timestamp(row['time']):%Y/%m/%d}"
          / f"{base.subset_name(row['name'], station)}.nc")
    return nc if nc.with_suffix('.json').exists() and nc.exists() else None


def _link(src, dst):
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def make_subset(row, info, source='download'):
    """Subset of an image: the AERONET-OC subset of the same place if there is one, else as aeronet-oc."""
    import time

    nc = Path(row['path'])
    if nc.with_suffix('.json').exists():
        return row['name'], 'exists', 0.
    src = _reused(row)
    if src is None:
        return _base_make_subset(row, info, source)
    t0 = time.time()
    nc.parent.mkdir(parents=True, exist_ok=True)
    png = nc.with_name(nc.stem + '_ql.png')
    _link(src, nc)
    src_png = src.with_name(src.stem + '_ql.png')
    if src_png.exists():
        _link(src_png, png)
    item = json.loads(src.with_suffix('.json').read_text())
    item['id'] = nc.stem
    p = item['properties']
    p.update({'aeronet_oc:station': row['station'], 'aeronet_oc:sites': list(info.sites),
              'aeronet_oc:lon': float(info.lon), 'aeronet_oc:lat': float(info.lat),
              'aeronet_oc:n_obs': int(row['n_obs']), 'aeronet_oc:n_obs_lev20': int(row['n_obs_lev20']),
              'aeronet_oc:dt_min': float(row['dt_min']), 'aeronet_oc:window_h': base.WINDOW_H})
    item['links'] = [link for link in item.get('links', []) if link.get('rel') != 'self'] + [
        {'rel': 'via', 'href': src.with_suffix('.json').as_uri(), 'type': 'application/json',
         'title': f'subset of the AERONET-OC station {REUSE[row["station"]]} (same image, reused)'}]
    item['assets']['data']['href'] = f'./{nc.name}'
    if 'thumbnail' in item['assets']:
        item['assets']['thumbnail']['href'] = f'./{png.name}'
    tmp = nc.with_name(f'.{nc.stem}.json.part')
    tmp.write_text(json.dumps(item, indent=2))
    os.replace(tmp, nc.with_suffix('.json'))
    Path(str(nc) + '.err').unlink(missing_ok=True)
    return row['name'], 'reused', time.time() - t0


def build_catalog(out_dir=None):
    """Catalogue of aeronet_oc_s2_subsets.py, titles and descriptions for HYPERNETS."""
    n = _base_build_catalog(out_dir or base.STAC_DIR)
    out = Path(out_dir or base.STAC_DIR)
    coll = out / base.COLLECTION / 'collection.json'
    c = json.loads(coll.read_text())
    c['title'] = 'Sentinel-2 L1C subsets around the WATERHYPERNET (HYPERNETS) sites'
    c['description'] = (c['description'].replace('AERONET-OC stations', 'WATERHYPERNET sites')
                        .replace('AERONET-OC', 'HYPERNETS (quality flag 0)'))
    coll.write_text(json.dumps(c, indent=2))
    cat = out / 'catalog.json'
    c = json.loads(cat.read_text())
    c.update(id='hypernets', title='Satellite subsets around the WATERHYPERNET sites',
             description='Image subsets for the validation of GRS with HYPERNETS (Sentinel-2 L1C for now)')
    cat.write_text(json.dumps(c, indent=2))
    return n


_base_make_subset = base.make_subset
_base_build_catalog = base.build_catalog
base.aeronet_obs = hypernets_obs
base.stations = stations
base.make_subset = make_subset
base.build_catalog = build_catalog

if __name__ == '__main__':
    # the workers must inherit the settings above (fork), not re-import aeronet_oc_s2_subsets
    multiprocessing.set_start_method('fork', force=True)
    sys.exit(base.main())
