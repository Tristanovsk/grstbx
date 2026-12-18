#!/usr/bin/env python
"""Reprocessing of the 31TGJ archive (2025-2026) with GRS pinned at v3.1.1 and GRSl2bgen pinned at 457721d
(see README.md).

Why: 234 of the 243 L2A products of 31TGJ (V3.1.0, made on the CNES cluster) have truncated Zarr pyramids (the
last variables of each level missing, `mask` at the coarse levels), on the local disk and on mag_watqual alike, so
the STAC catalogue leaves them out. The only V3.1.1 product (2025-07-09) was made on 23 Nov 2026 from the editable
grs checkout, i.e. not from pinned code: it is reprocessed too.

Steps (each one is skipped when already done, so the job can be restarted):
  0. check of the code in use: grs and GRSl2bgen imported from the pinned worktrees, grs v3.1.1 with the LUT fix
     (_interp_wl_loglog) and without gas_coupling / pressure_scaling, Ta2025 with the default classes of
     GRSl2bgen (no exclusion: the exclusion of 5a is specific to the Tarasenko study of 30TWT); stops otherwise;
  1. list of the images: one per acquisition (sensing time and satellite) of the L2A products of 31TGJ,
     matched to the latest processing of CDSE: images_31TGJ.csv; CAMS (daily file, else monthly) checked;
  2. the old L2A products and their L2B (NetCDF V3.1.0) moved (not deleted) to SUPERSEDED;
  3. download of the L1C images from CDSE (8 at a time, stops below 30 GB free on /data);
  4. GRS L2A, same settings as the 30TWT archive (20 m, AOT 480 m, Zarr pyramids, STAC, daily CAMS);
  5. GRSl2bgen L2B (Zarr pyramids);
  6. STAC catalogue of the bucket rebuilt;
  7. check of every product (processor grs_cnes_3.1.1, no gas_coupling, processed by this job, complete pyramid,
     L2B present): check_products.csv; exit code 1 if a product is missing or wrong.

Launch with run.sh. Usage: python reprocess_31TGJ.py [--check] [--remove-l1c]
(--check: step 0 and the list only, nothing moved, downloaded or processed).
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import logging
import warnings

os.environ.pop('GRSL2BGEN_TA2025_EXCLUDE', None)   # default classes of GRSl2bgen, also in the child processes

import pandas as pd

import grs
import GRSl2bgen
from grstbx import batch, download, stac

HERE = os.path.dirname(os.path.abspath(__file__))
WT = '/home/harmel/Dropbox/Dropbox/work/git/satellite_app'
GRS_WT, L2BGEN_WT = f'{WT}/grs_v3.1.1', f'{WT}/GRSl2bgen_457721d'
TILE = '31TGJ'
L1C = '/data/satellite/Sentinel-2/L1C'
L2A = '/data/satellite/Sentinel-2/L2A_zarr'
L2B = '/data/satellite/Sentinel-2/L2B_zarr'
SUPERSEDED = '/data/satellite/Sentinel-2/superseded_31TGJ_v310_20261213'
BUCKET = 's3://grstbx-s3'
CATALOG_DIR = '/data/satellite/s3/grstbx-s3/stac'
CATALOG_ROOTS = {L2A: f'{BUCKET}/sentinel-2/l2a', L2B: f'{BUCKET}/sentinel-2/l2b'}
CAMS = {'monthly': '/data/cams/world/cams_forecast_{date:%Y-%m}.nc',
        'daily': '/data/cams/world/{date:%Y/%m/%d}/{date:%Y-%m-%d}-cams-global-atmospheric-composition-forecasts.nc'}
DEM = '/home/harmel/Dropbox/Dropbox/satellite/dem/COP-DEM_GLO-30-DGED_{tile}.tif'   # none for 31TGJ (as 30TWT)
LIST = os.path.join(HERE, 'images_31TGJ.csv')
OLD = os.path.join(HERE, 'old_products_31TGJ.csv')

logging.getLogger().setLevel(logging.INFO)
console = logging.StreamHandler()
console.setLevel(logging.WARNING)
logging.getLogger().addHandler(console)
warnings.filterwarnings('ignore')
START = '2026-12-13T02:30:00'   # first launch (02:30): products of the resumed runs count; was now(), which failed them on resume


def log(msg):
    print(f'{pd.Timestamp.now():%Y-%m-%d %H:%M:%S} {msg}', flush=True)


def git(path, *args):
    return subprocess.run(['git', '-C', path, *args], capture_output=True, text=True).stdout.strip()


def grep(pattern, path):
    return subprocess.run(['grep', '-rl', pattern, path], capture_output=True, text=True).stdout.split()


def key(name):
    """Sensing time and satellite of an L1C, L2A or L2B name (S2A_MSIL1C_20250612T103701_... -> 20250612T103701S2A)."""
    parts = os.path.basename(name).split('_')
    return parts[2] + parts[0]


def cams_file(date):
    daily = CAMS['daily'].format(date=date)
    return daily if os.path.exists(daily) else CAMS['monthly'].format(date=date)


# 0. code in use
grs_dir, l2bgen_dir = os.path.dirname(grs.__file__), os.path.dirname(GRSl2bgen.__file__)
problems = []
if not grs_dir.startswith(GRS_WT + '/'):
    problems.append(f'grs imported from {grs_dir}, not {GRS_WT}')
if not l2bgen_dir.startswith(L2BGEN_WT + '/'):
    problems.append(f'GRSl2bgen imported from {l2bgen_dir}, not {L2BGEN_WT}')
if git(GRS_WT, 'describe', '--tags', '--exact-match') != 'v3.1.1' or git(GRS_WT, 'status', '--porcelain', '--untracked-files=no'):
    problems.append(f'{GRS_WT} is not a clean checkout of v3.1.1')
if not git(L2BGEN_WT, 'rev-parse', 'HEAD').startswith('457721d') or git(L2BGEN_WT, 'status', '--porcelain', '--untracked-files=no'):
    problems.append(f'{L2BGEN_WT} is not a clean checkout of 457721d')
if not grep('_interp_wl_loglog', grs_dir) or grep('gas_coupling', grs_dir) or grep('pressure_scaling', grs_dir):
    problems.append('grs code: LUT fix missing, or gas_coupling / pressure_scaling present')
if GRSl2bgen.config.TA2025_EXCLUDE_CLASSES != ():
    problems.append(f'Ta2025 exclusion {GRSl2bgen.config.TA2025_EXCLUDE_CLASSES}, not the default (none)')
log(f'grs {grs.__version__} {grs_dir} ({git(GRS_WT, "rev-parse", "--short", "HEAD")}), '
    f'GRSl2bgen {GRSl2bgen.__version__} {l2bgen_dir} ({git(L2BGEN_WT, "rev-parse", "--short", "HEAD")}), '
    f'Ta2025 exclusion {GRSl2bgen.config.TA2025_EXCLUDE_CLASSES or "none"}')
if problems:
    log('STOP, code in use:\n  ' + '\n  '.join(problems))
    sys.exit(2)

# 1. list of the images and of the old products
if not os.path.exists(LIST):
    dirs = sorted(d for d in glob.glob(f'{L2A}/{TILE}/*/*/*/*') if os.path.isdir(d))
    l2b = sorted(glob.glob(f'{L2B}/{TILE}/*/*/*/*'))
    old = pd.DataFrame(dict(path=dirs + l2b, level=['L2A'] * len(dirs) + ['L2B'] * len(l2b)))
    old['key'] = old.path.map(key)
    old.to_csv(OLD, index=False)
    keys = set(old[old.level == 'L2A'].key)
    times = pd.to_datetime([k[:15] for k in keys], format='%Y%m%dT%H%M%S')
    found = download.search(tiles=[TILE], start=f'{times.min():%Y-%m-%d}', end=f'{times.max():%Y-%m-%d}',
                            level='L1C', last_processing=True)
    found['key'] = found['name'].map(key)
    images = found[found.key.isin(keys)].drop(columns=['footprint'], errors='ignore')
    images = images.sort_values('time').reset_index(drop=True)
    unmatched = sorted(keys - set(images.key))
    if unmatched:
        log(f'1. {len(unmatched)} acquisitions not found in CDSE: {unmatched}')
    images.to_csv(LIST, index=False)
images = pd.read_csv(LIST)
old = pd.read_csv(OLD)
images['cams_file'] = [cams_file(t) for t in pd.to_datetime(images.time)]
no_cams = images[~images.cams_file.map(os.path.exists)]
log(f'1. {len(images)} L1C images ({images.groupby(pd.to_datetime(images.time).dt.year).size().to_dict()}, baselines '
    f'{images.baseline.value_counts().to_dict()}, {pd.to_numeric(images["size"]).sum() / 1e9:.0f} GB), for '
    f'{int((old.level == "L2A").sum())} old L2A and {int((old.level == "L2B").sum())} old L2B products; '
    f'CAMS: {(~images.cams_file.str.contains("cams_forecast_")).sum()} daily, '
    f'{len(no_cams)} missing {no_cams.time.str[:10].tolist() or ""}')
if len(no_cams):
    log('STOP: CAMS files missing')
    sys.exit(2)
if '--check' in sys.argv:          # code and list only, nothing moved or processed
    log(f'check only: {old.path.map(os.path.exists).sum()} old products still in place, '
        f'{shutil.disk_usage("/data").free / 1e9:.0f} GB free on /data')
    sys.exit(0)

# 2. old products moved aside (same file system: renames)
moved = 0
for src in old.path:
    root = L2A if src.startswith(L2A) else L2B
    dst = os.path.join(SUPERSEDED, os.path.basename(root), os.path.relpath(src, root))
    if os.path.exists(src) and not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.rename(src, dst)
        item = batch.item_path(src)                     # STAC Item next to the product, if any
        if os.path.exists(item):
            os.rename(item, batch.item_path(dst))
        moved += 1
log(f'2. {moved} old products moved to {SUPERSEDED}')

# 3. L1C download
todo = images[~download.on_disk(images, L1C)]
log(f'3. {len(images)} L1C, {len(todo)} to download ({pd.to_numeric(todo["size"]).sum() / 1e9:.0f} GB)')
for i in range(0, len(todo), 8):
    chunk = todo.iloc[i:i + 8]
    free = shutil.disk_usage('/data').free / 1e9
    if free < 30 + pd.to_numeric(chunk['size']).sum() / 1e9:
        log(f'STOP: only {free:.0f} GB free on /data')
        sys.exit(3)
    r = download.download(chunk, L1C, workers=4)
    log(f'  {min(i + 8, len(todo))}/{len(todo)} {r.status.value_counts().to_dict()}')
    for e in r[r.status == 'failed'].itertuples():
        log(f'  FAILED {e.name} {str(e.error)[:200]}')

# 4. GRS L2A
run_l2a = batch.Batch(L2A, None, cams_file_template=CAMS['monthly'], dem_file_template=DEM,
                      resolution=20, aot_resolution=480, l2a_ext='.zarr', max_cloud_cover=1, levname='L2AGRS',
                      l2b_ext='.zarr', pyramid=True, stac=True, l2a_stac=True, persist_input=False,
                      keep_l2a=True, memory_interval=0.5)
level1 = batch.list_images(L1C, [TILE])
level1 = level1[level1['name'].isin(images['name'])]
plan = run_l2a.plan_level1(level1)
plan['cams_file'] = [cams_file(d) for d in plan.index]      # monthly files stop in 2024: daily files
plan['cams_ok'] = plan['cams_file'].map(os.path.exists)
log(f'4. GRS L2A of {len(plan)} images\n{run_l2a.describe(plan)}')
summary = run_l2a.run(plan, workers=int(os.environ.get('GRS_WORKERS', '1')))
path = run_l2a.save_summary(summary, prefix=f'{TILE}_grs311_l2a')
log(f'4. {summary.status.value_counts().to_dict()} (summary {path})')
for r in summary[summary.status.str.contains('failed|no_cams')].itertuples():
    log(f'  {r.status}: {r.name} {str(r.error)[:300]}')

# 5. GRSl2bgen L2B
keys = set(images['name'].map(key))
run_l2b = batch.Batch(L2A, L2B, l2b_ext='.zarr', pyramid=True, stac=True, l2a_stac=True, persist_input=False,
                      memory_interval=0.5)
products = batch.list_l2a_products(L2A, [TILE])
products = products[products['path'].map(key).isin(keys)]
plan_b = run_l2b.plan_l2a(products)
log(f'5. GRSl2bgen L2B of {int(plan_b.run_l2b.sum())} products ({len(plan_b)} L2A, {int(plan_b.l2a_done.sum())} complete)')
summary_b = run_l2b.run(plan_b[plan_b.run_l2b])
path = run_l2b.save_summary(summary_b, prefix=f'{TILE}_grs311_l2b')
log(f'5. {summary_b.status.value_counts().to_dict()} (summary {path})')
for r in summary_b[summary_b.status.str.contains('failed')].itertuples():
    log(f'  {r.status}: {r.name} {str(r.error)[:300]}')

# 6. STAC catalogue
skipped = []
for attempt in range(5):
    try:
        counts, skipped = stac.build_catalog(CATALOG_ROOTS, CATALOG_DIR)
        log(f'6. STAC catalogue {counts}, {len(skipped)} incomplete products left out '
            f'({sum(TILE in str(s) for s in skipped)} of {TILE})')
        break
    except Exception as exc:
        log(f'6. STAC catalogue attempt {attempt + 1} failed ({type(exc).__name__}: {exc})')
        time.sleep(60)

# 7. check of the new products
rows = []
for name, t in zip(images['name'], pd.to_datetime(images['time'])):
    day = f'{L2A}/{TILE}/{t:%Y/%m/%d}'
    dirs = [d for d in glob.glob(f'{day}/*') if os.path.isdir(d) and key(d) == key(name)]
    row = dict(l1c=name, l2a_dir=dirs[0] if dirs else '', l2a=False, complete=False)
    store = os.path.join(dirs[0], os.path.basename(dirs[0]) + '.zarr') if dirs else ''
    if dirs and os.path.exists(store):
        row['l2a'] = True
        a = json.load(open(os.path.join(store, 'zarr.json'))).get('attributes', {})
        row.update(processor=a.get('processor'), gas_coupling=a.get('gas_coupling', ''),
                   processing_time=a.get('processing_time', ''), complete=bool(batch.zarr_complete(store)))
    no_water = bool(dirs) and os.path.exists(batch.no_water_marker(store))
    row['l2b'] = bool(glob.glob(f'{L2B}/{TILE}/{t:%Y/%m/%d}/*{key(name)[:15]}*/*.zarr'))
    row['no_water'] = no_water
    row['ok'] = no_water or (row['l2a'] and row['complete'] and row.get('processor') == 'grs_cnes_3.1.1'
                             and not row.get('gas_coupling') and row.get('processing_time', '') >= START
                             and row['l2b'])
    rows.append(row)
check = pd.DataFrame(rows)
check.to_csv(os.path.join(HERE, 'check_products.csv'), index=False)
log(f'7. {int(check.ok.sum())}/{len(check)} products OK (check_products.csv)')

if '--remove-l1c' in sys.argv and check.ok.all():
    for p in level1['path']:
        shutil.rmtree(p, ignore_errors=True)
    log(f'{len(level1)} L1C images removed')
log('done')
sys.exit(0 if check.ok.all() else 1)
