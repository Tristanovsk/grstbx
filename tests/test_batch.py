"""Batch processing helpers (grstbx.batch) on synthetic product trees: no processing, GRS and GRSl2bgen
are replaced by stand-ins."""
import json
import os
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from grstbx import batch

matplotlib.use('Agg')

L1C = 'S2A_MSIL1C_20250801T104041_N0511_R008_T31TEJ_20250801T131318.SAFE'
L2A = 'S2A_MSIL2AGRS_20250801T104041_N0511_R008_T31TEJ_20250801T131318_V3.1.0'
L2B = 'S2A_MSIL2B_20250801T104041_N0511_R008_T31TEJ_20250801T131318_V3.1.0'


def make_level1(root, tile, date, name, cloud):
    path = root / tile / date.replace('-', '/') / name
    path.mkdir(parents=True)
    (path / 'MTD_MSIL1C.xml').write_text(f'<a><Cloud_Coverage_Assessment>{cloud}</Cloud_Coverage_Assessment></a>')
    return path


def make_zarr(store, levels=2, complete=True):
    """Zarr L2A store with the root metadata and the Rrs and mask arrays of each level."""
    layout = [{'group': str(k), 'scale': 2**k} for k in range(levels)]
    store.mkdir(parents=True)
    (store / 'zarr.json').write_text(json.dumps({'attributes': {'multiscales': [{'layout': layout}]},
                                                 'zarr_format': 3, 'node_type': 'group'}))
    for k in range(levels):
        for var in ['.', 'Rrs', 'mask']:
            if not complete and k == levels - 1 and var == 'mask':
                continue
            (store / str(k) / var).mkdir(parents=True, exist_ok=True)
            (store / str(k) / var / 'zarr.json').write_text('{}')
    return store


def make_netcdf(folder, name, variables=('Rrs', 'mask')):
    folder.mkdir(parents=True)
    ds = xr.Dataset({v: (('y', 'x'), np.zeros((2, 2))) for v in variables})
    ds.to_netcdf(folder / f'{name}.nc')
    xr.Dataset({'aod550': (('y', 'x'), np.zeros((2, 2)))}).to_netcdf(folder / f'{name}_anc.nc')
    return folder


@pytest.fixture
def level1(tmp_path):
    """Three Level-1 images of tile 31TEJ, the last one cloudy."""
    root = tmp_path / 'L1C'
    make_level1(root, '31TEJ', '2025-08-01', L1C, 35.2)
    make_level1(root, '31TEJ', '2025-08-01', L1C.replace('S2A', 'S2B').replace('R008', 'R108'), 16.2)
    make_level1(root, '31TEJ', '2025-08-02', L1C.replace('20250801T104041', '20250802T105051'), 82.5)
    cams = tmp_path / 'cams'
    cams.mkdir()
    (cams / 'cams_2025-08.nc').write_text('')
    return root


def test_names():
    assert batch.l2a_name(L1C, suffix='_V3.1.0') == L2A
    assert batch.l2a_name('LC08_L1TP_199027_20250801_20250805_02_T1', suffix='_V2.2.0') == \
        'LC08_L2AGRS_199027_20250801_20250805_02_T1_V2.2.0'
    assert batch.l2b_name(f'/data/{L2A}.zarr') == L2B
    assert batch.l2b_name(f'/data/{L2A.replace("L2AGRS", "L2A")}/') == L2B
    assert batch.image_name(f'{L2A}.zarr') == L2A and batch.image_name(L1C) == L1C[:-5]
    assert batch.item_path(f'/out/{L2B}/{L2B}.nc') == f'/out/{L2B}/{L2B}.json'


def test_list_images(level1):
    images = batch.list_images(level1, ['31TEJ'])
    assert len(images) == 3 and list(images.columns) == ['tile', 'name', 'path', 'cloud_cover']
    assert images.index[0] == pd.Timestamp('2025-08-01')
    assert images['cloud_cover'].round(3).tolist() == [0.352, 0.162, 0.825]
    assert len(images.loc['2025-08-02':]) == 1


def test_complete_products(tmp_path):
    store = make_zarr(tmp_path / L2A / f'{L2A}.zarr')
    assert batch.l2a_format(tmp_path / L2A) == 'zarr'
    assert batch.zarr_complete(store) and batch.l2a_complete(tmp_path / L2A)
    partial = make_zarr(tmp_path / 'partial' / 'partial.zarr', complete=False)
    assert not batch.zarr_complete(partial)
    assert not batch.l2a_complete(tmp_path / 'missing.zarr')

    name = L2A.replace('L2AGRS', 'L2A')
    folder = make_netcdf(tmp_path / 'nc' / name, name)
    assert batch.l2a_format(folder) == 'nc' and batch.l2a_complete(folder)
    assert batch.l2a_complete(folder / f'{name}.nc')
    (folder / f'{name}_anc.nc').write_bytes(b'truncated')
    assert not batch.netcdf_complete(folder)
    other = make_netcdf(tmp_path / 'nc2' / name, name, variables=('Rrs',))
    assert not batch.l2a_complete(other)

    l2b = tmp_path / L2B / f'{L2B}.nc'
    l2b.parent.mkdir()
    l2b.write_text('')
    assert batch.l2b_complete(l2b, stac=False) and not batch.l2b_complete(l2b)
    (tmp_path / L2B / f'{L2B}.json').write_text('{}')
    assert batch.l2b_complete(l2b)


def test_list_l2a_products(tmp_path):
    day = tmp_path / '31TEJ' / '2025' / '08' / '01'
    make_zarr(day / L2A / f'{L2A}.zarr')
    old = L2A.replace('V3.1.0', 'V3.0.0')
    make_zarr(day / old / f'{old}.zarr', complete=False)
    products = batch.list_l2a_products(tmp_path)
    assert len(products) == 2 and products['complete'].tolist().count(True) == 1
    assert set(products['version']) == {'V3.1.0', 'V3.0.0'} and set(products['tile']) == {'31TEJ'}
    latest = batch.select_versions(products)
    assert latest['version'].tolist() == ['V3.1.0']
    assert batch.select_versions(products, 'V3.0.0')['version'].tolist() == ['V3.0.0']


def new_batch(tmp_path, **kwargs):
    options = dict(cams_file_template=str(tmp_path / 'cams' / 'cams_{date:%Y-%m}.nc'),
                   max_cloud_cover=0.6, version='3.1.0', isolate=False)   # stand-ins of this process
    return batch.Batch(str(tmp_path / 'L2A'), str(tmp_path / 'L2B'), **options | kwargs)


def test_plan_level1(tmp_path, level1):
    images = batch.list_images(level1, ['31TEJ'])
    run = new_batch(tmp_path)
    plan = run.plan_level1(images)
    assert plan['l2a'].iloc[0] == str(tmp_path / 'L2A' / '31TEJ' / '2025/08/01' / L2A / f'{L2A}.zarr')
    assert plan['l2b'].iloc[0] == str(tmp_path / 'L2B' / '31TEJ' / '2025/08/01' / L2B / f'{L2B}.nc')
    assert plan['profile'].iloc[0].endswith(f'profiles/31TEJ/{L1C[:-5]}_profile.json')
    assert plan['cams_ok'].all() and plan['cloudy'].tolist() == [False, False, True]
    assert plan['run_l2a'].all() and plan['run_l2b'].all()
    assert 'L2A: 0 done, 2 to compute, 1 too cloudy' in run.describe(plan)

    # L2A of the first image done: reused; L2B of the second done: nothing to run
    make_zarr(tmp_path / 'L2A' / '31TEJ' / '2025/08/01' / L2A / f'{L2A}.zarr')
    l2b = plan['l2b'].iloc[1]
    os.makedirs(os.path.dirname(l2b))
    open(batch.item_path(l2b), 'w').close()
    plan = run.plan_level1(images)
    assert plan[['l2a_done', 'l2b_done', 'run_l2a', 'run_l2b']].values.tolist() == \
        [[True, False, False, True], [False, True, False, False], [False, False, True, True]]
    plan = new_batch(tmp_path, overwrite_l2b=True).plan_level1(images)
    assert plan['run_l2b'].all() and plan['run_l2a'].tolist() == [False, True, True]
    plan = new_batch(tmp_path, overwrite_l2a=True).plan_level1(images)
    assert plan['run_l2a'].all() and plan['run_l2b'].all()

    # L2A only, GRS 2.x: NetCDF products, no L2B step
    run = batch.Batch(str(tmp_path / 'L2A_nc'), version='2.2.0')
    plan = run.plan_level1(images)
    assert plan['l2a'].iloc[0].endswith(f'{L2A[:-6]}V2.2.0.nc') and 'l2b' not in plan
    assert plan['run_l2a'].all() and not plan['run_l2b'].any() and plan['cams_ok'].all()


def test_plan_l2a(tmp_path):
    day = tmp_path / 'L2A' / '31TEJ' / '2025' / '08' / '01'
    make_zarr(day / L2A / f'{L2A}.zarr')
    old = L2A.replace('20250801T104041', '20250801T102559')
    make_zarr(day / old / f'{old}.zarr', complete=False)
    run = batch.Batch(l2b_dir=str(tmp_path / 'L2B'))
    plan = run.plan_l2a(batch.list_l2a_products(tmp_path / 'L2A'))
    assert plan['l2b'].tolist()[1] == str(tmp_path / 'L2B' / '31TEJ' / '2025/08/01' / L2B / f'{L2B}.nc')
    assert plan['run_l2b'].tolist() == [False, True] and not plan['run_l2a'].any()
    with pytest.raises(ValueError):
        batch.Batch(str(tmp_path / 'L2A')).plan_l2a(batch.list_l2a_products(tmp_path / 'L2A'))


@pytest.fixture
def stub_processors(monkeypatch):
    """GRS and GRSl2bgen replaced by stand-ins writing complete products; failures on request."""
    calls, fail = [], set()

    def run_grs(level1, l2a, **kwargs):
        calls.append('L2A')
        if 'L2A' in fail:
            raise RuntimeError('GRS failed')
        if 'water' in fail:         # GRS 3.1.1 on an image without water: marker instead of the product
            os.makedirs(os.path.dirname(l2a), exist_ok=True)
            Path(batch.no_water_marker(l2a)).write_text('no water')
            return 'no_water'
        make_zarr(Path(l2a))
        return 'done'

    def run_grsl2bgen(l2a, l2b, **kwargs):
        calls.append('L2B')
        if 'L2B' in fail:
            raise RuntimeError('GRSl2bgen failed')
        os.makedirs(os.path.dirname(l2b), exist_ok=True)
        open(l2b, 'w').close()
        open(batch.item_path(l2b), 'w').close()

    monkeypatch.setattr(batch, 'run_grs', run_grs)
    monkeypatch.setattr(batch, 'run_grsl2bgen', run_grsl2bgen)
    return calls, fail


def test_run(tmp_path, level1, stub_processors, capsys):
    calls, fail = stub_processors
    images = batch.list_images(level1, ['31TEJ'])
    run = new_batch(tmp_path, memory_interval=0.05)
    plan = run.plan_level1(images)
    summary = run.run(plan)
    assert summary['status'].tolist() == ['done', 'done', 'cloudy']
    assert summary['l2a'].tolist() == ['done', 'done', ''] and calls == ['L2A', 'L2B'] * 2
    assert '[3/3] cloudy' in capsys.readouterr().out
    profiles = batch.read_profiles(plan['profile'])
    assert profiles['step'].tolist() == ['L2A', 'L2B'] * 2 and (profiles['status'] == 'done').all()
    assert (profiles['rss_peak_mb'] >= profiles['rss_start_mb']).all()
    profile = batch.read_profile(plan['profile'].iloc[0])
    assert profile['status'] == 'done' and profile['l1'] == plan['path'].iloc[0] and profile['memory']
    assert batch.plot_memory(plan['profile'].iloc[0]).get_title() == L1C[:-5]

    # second run: all done or cloudy; then the L2B products again, from the existing L2A products
    calls.clear()
    assert run.run(run.plan_level1(images), verbose=False)['status'].tolist() == ['skipped', 'skipped', 'cloudy']
    rerun = new_batch(tmp_path, overwrite_l2b=True)
    summary = rerun.run(rerun.plan_level1(images), verbose=False)
    assert summary['l2a'].tolist() == ['reused', 'reused', ''] and calls == ['L2B', 'L2B']

    # failures: L2B not run after a failed L2A, a failed L2B keeps its L2A
    calls.clear()
    fail.add('L2A')
    failing = new_batch(tmp_path, overwrite_l2a=True, max_cloud_cover=1)
    record = failing.process(failing.plan_level1(images).iloc[2])
    assert record['status'] == 'L2A failed' and 'GRS failed' in record['error'] and calls == ['L2A']
    steps = batch.read_profile(failing.plan_level1(images)['profile'].iloc[2])['steps']
    assert [(s['step'], s['status']) for s in steps] == [('L2A', 'failed'), ('L2B', 'not run')]
    fail.clear()
    fail.add('L2B')
    record = rerun.process(rerun.plan_level1(images).iloc[0])
    assert record['status'] == 'L2B failed' and record['l2a'] == 'reused'

    path = run.save_summary(summary, prefix='test')
    assert os.path.basename(path).startswith('test_') and len(pd.read_csv(path)) == 3


def test_no_cams(tmp_path, level1, stub_processors):
    images = batch.list_images(level1, ['31TEJ'])
    run = new_batch(tmp_path, cams_file_template=str(tmp_path / 'cams' / 'missing_{date:%Y}.nc'))
    record = run.process(run.plan_level1(images).iloc[0])
    assert record['status'] == 'no_cams' and 'missing_2025.nc' in record['error']


def test_no_water(tmp_path, level1, stub_processors):
    """An image without water (GRS 3.1.1 marker) is reported, has no L2B step, and is not run again."""
    calls, fail = stub_processors
    images = batch.list_images(level1, ['31TEJ'])
    run = new_batch(tmp_path)
    plan = run.plan_level1(images)
    assert not plan['no_water'].any()
    fail.add('water')
    record = run.process(plan.iloc[0])
    assert record['status'] == 'no_water' and record['l2a'] == 'no_water' and calls == ['L2A']
    marker = batch.no_water_marker(plan['l2a'].iloc[0])
    assert marker.endswith('_no_water.txt') and os.path.dirname(marker) == os.path.dirname(plan['l2a'].iloc[0])
    steps = batch.read_profile(plan['profile'].iloc[0])['steps']
    assert [(s['step'], s['status']) for s in steps] == [('L2A', 'no water'), ('L2B', 'not run')]

    # next plan: nothing to run for this image, reported as no_water; overwrite_l2a runs it again
    fail.clear()
    calls.clear()
    plan = run.plan_level1(images)
    assert plan['no_water'].tolist() == [True, False, False]
    assert not plan['run_l2a'].iloc[0] and not plan['run_l2b'].iloc[0]
    assert '1 without water' in run.describe(plan)
    assert run.process(plan.iloc[0])['status'] == 'no_water' and calls == []
    rerun = new_batch(tmp_path, overwrite_l2a=True)
    plan = rerun.plan_level1(images)
    assert plan['run_l2a'].iloc[0] and plan['run_l2b'].iloc[0]


def test_run_grs_no_water(tmp_path, monkeypatch):
    """run_grs returns 'no_water' when GRS stops on an image without water and writes its marker."""
    import sys
    import types

    class Process:
        def execute(self, level1, odir, **kwargs):
            self.odir, self.no_water = odir, 'water' not in level1

        def write_output(self):
            if self.no_water:
                Path(batch.no_water_marker(self.odir)).write_text('no water')
            else:
                make_zarr(Path(self.odir))

    monkeypatch.setitem(sys.modules, 'grs', types.SimpleNamespace(__version__='3.1.1', Process=Process))
    l2a = str(tmp_path / 'L2A' / 'name' / 'name.zarr')
    assert batch.run_grs('dry_land.SAFE', l2a) == 'no_water'
    assert os.path.exists(tmp_path / 'L2A' / 'name' / 'name_no_water.txt') and not os.path.exists(l2a)
    assert batch.run_grs('water.SAFE', l2a) == 'done'
    assert os.path.exists(l2a) and not os.path.exists(tmp_path / 'L2A' / 'name' / 'name_no_water.txt')


def test_profiler_step_failure(tmp_path):
    profiler = batch.Profiler('image.SAFE', interval=0.01)
    with pytest.raises(ZeroDivisionError), profiler.step('L2A'):
        1 / 0
    profiler.skip('L2B', 'not run')
    path = profiler.write(str(tmp_path / 'p' / 'image_profile.json'), status='L2A failed')
    profile = batch.read_profile(path)
    assert [s['status'] for s in profile['steps']] == ['failed', 'not run']
    assert profile['steps'][0]['wall_s'] >= 0 and profile['cpus'] == os.cpu_count()


def test_commands(tmp_path, level1):
    images = batch.list_images(level1, ['31TEJ'])
    run = new_batch(tmp_path, aot_resolution=480)
    commands = run.commands(run.plan_level1(images))
    assert len(commands) == 2                              # the cloudy image is left out
    line = commands[0]
    assert line.startswith(f'[ -e {tmp_path}/L2B/31TEJ/2025/08/01/{L2B}/{L2B}.json ] || {{')
    assert '--aot_resolution 480' in line and '--no_clobber' in line and '--cams_file' in line
    assert f'GRSl2bgen {tmp_path}/L2A/31TEJ/2025/08/01/{L2A} -o {tmp_path}/L2B/31TEJ/2025/08/01/{L2B}.nc' in line
    assert f'{L2A}.zarr/0/mask/zarr.json ] && /usr/bin/time -v' in line
    assert '_profile_L2A.txt grs' in line and '_profile_L2B.txt GRSl2bgen' in line
    assert '--pyramid' not in line

    # Zarr L2B pyramid: --pyramid passed to GRSl2bgen
    zarr = new_batch(tmp_path, l2b_ext='.zarr', pyramid=True)
    line = zarr.commands(zarr.plan_level1(images))[0]
    assert f'-o {tmp_path}/L2B/31TEJ/2025/08/01/{L2B}.zarr --product_dir --stac --pyramid' in line

    # L2A done: GRSl2bgen only; GRS only: no L2B step, no guard
    make_zarr(tmp_path / 'L2A' / '31TEJ' / '2025/08/01' / L2A / f'{L2A}.zarr')
    line = run.commands(run.plan_level1(images))[0]
    assert ' grs ' not in line and 'GRSl2bgen' in line
    only = batch.Batch(str(tmp_path / 'L2A_nc'), version='2.2.0', profile_dir=False)
    line = only.commands(only.plan_level1(images))[0]
    assert line.startswith('{ grs ') and 'GRSl2bgen' not in line and '/usr/bin/time' not in line


# ---------------------------------------------------------------------------------------------------
# inputs and outputs in a bucket: fsspec memory file system
# ---------------------------------------------------------------------------------------------------

@pytest.fixture
def bucket(tmp_path, level1):
    """memory:// bucket holding the Level-1 images of `level1`; emptied at the end."""
    import fsspec

    fs = fsspec.filesystem('memory')
    url = f'memory:///bucket-{tmp_path.name}'
    fs.put(str(level1) + '/', f'{url}/L1C', recursive=True)
    yield fs, url
    fs.rm(url, recursive=True)


def test_list_from_bucket(bucket):
    fs, url = bucket
    images = batch.list_images(f'{url}/L1C', ['31TEJ'])
    assert len(images) == 3 and images['path'].iloc[0].startswith('memory:///')
    assert images['cloud_cover'].round(3).tolist() == [0.352, 0.162, 0.825]

    store = f'{url}/L2A/31TEJ/2025/08/01/{L2A}/{L2A}.zarr'
    for path in ['zarr.json', '0/zarr.json', '0/Rrs/zarr.json', '0/mask/zarr.json']:
        fs.pipe(f'{store}/{path}', b'{}')
    assert batch.l2a_format(store) == 'zarr' and batch.zarr_complete(store)
    fs.rm(f'{store}/0/mask/zarr.json')
    assert not batch.l2a_complete(f'{url}/L2A/31TEJ/2025/08/01/{L2A}')
    products = batch.list_l2a_products(f'{url}/L2A')
    assert products['path'].tolist() == [f'{url}/L2A/31TEJ/2025/08/01/{L2A}'] and not products['complete'].any()


def test_upload_order(tmp_path, bucket):
    fs, url = bucket
    store = make_zarr(tmp_path / 'p' / 'p.zarr')
    (tmp_path / 'p' / 'p.json').write_text('{}')
    (store / '0' / 'Rrs' / 'c').mkdir()
    (store / '0' / 'Rrs' / 'c' / '0').write_text('chunk')
    order = []
    put_file = fs.put_file
    fs.put_file = lambda local, remote, **kw: (order.append(remote), put_file(local, remote, **kw))
    try:
        batch.upload(str(tmp_path / 'p'), f'{url}/p', last=str(tmp_path / 'p' / 'p.json'))
    finally:
        del fs.put_file
    names = [p.split('/p/', 1)[1] for p in order]
    assert names[0] == 'p.zarr/0/Rrs/c/0' and names[-1] == 'p.json' and names[-2] == 'p.zarr/zarr.json'
    assert batch.zarr_complete(f'{url}/p/p.zarr')
    batch.download(f'{url}/p', str(tmp_path / 'copy'))
    assert batch.zarr_complete(tmp_path / 'copy' / 'p.zarr') and (tmp_path / 'copy' / 'p.json').exists()


def test_run_with_bucket(tmp_path, bucket, stub_processors, monkeypatch):
    fs, url = bucket
    calls, _ = stub_processors
    items = []
    monkeypatch.setattr(batch, 'write_l2a_item', lambda l2a: items.append(l2a) or
                        open(batch.item_path(l2a), 'w').write('{}'))
    work = tmp_path / 'work'
    run = batch.Batch(f'{url}/L2A', f'{url}/L2B', isolate=False,
                      cams_file_template=str(tmp_path / 'cams' / 'cams_{date:%Y-%m}.nc'),
                      max_cloud_cover=0.6, version='3.1.0', l2a_stac=True, work_dir=str(work), memory_interval=0.05)
    images = batch.list_images(f'{url}/L1C', ['31TEJ'])
    plan = run.plan_level1(images)
    assert plan['l2a'].iloc[0] == f'{url}/L2A/31TEJ/2025/08/01/{L2A}/{L2A}.zarr'
    summary = run.run(plan, verbose=False)
    assert summary['status'].tolist() == ['done', 'done', 'cloudy'] and calls == ['L2A', 'L2B'] * 2
    # products and Items in the bucket, nothing left in the work folder
    assert batch.l2a_complete(plan['l2a'].iloc[0]) and fs.exists(batch.item_path(plan['l2a'].iloc[0]))
    assert batch.l2b_complete(plan['l2b'].iloc[0]) and len(items) == 2
    assert not [p for p in work.rglob('*') if p.is_file()]
    assert batch.read_profiles(plan['profile'])['step'].tolist() == ['L2A', 'L2B'] * 2
    assert run.plan_level1(images)[['l2a_done', 'l2b_done']].values.tolist() == [[True, True]] * 2 + [[False, False]]

    # L2B again from the L2A products of the bucket: downloaded to the work folder
    seen = []
    monkeypatch.setattr(batch, 'run_grsl2bgen', lambda l2a, l2b, **kw: seen.append((l2a, kw['l2a_href'])) or
                        (os.makedirs(os.path.dirname(l2b), exist_ok=True), open(l2b, 'w').close(),
                         open(batch.item_path(l2b), 'w').close()))
    rerun = batch.Batch(f'{url}/L2A', f'{url}/L2B', version='3.1.0', overwrite_l2b=True, work_dir=str(work), isolate=False,
                        max_cloud_cover=0.6, cams_file_template=run.cams_file_template)
    summary = rerun.run(rerun.plan_level1(images), verbose=False)
    assert summary['l2a'].tolist() == ['reused', 'reused', ''] and len(seen) == 2
    assert seen[0][0].startswith(str(work)) and seen[0][1] == plan['l2a'].iloc[0]
    assert run.save_summary(summary).startswith(f'{url}/L2B/batch_')
    with pytest.raises(ValueError, match='local folders'):
        run.commands(plan)


def test_l2b_to_zarr(tmp_path):
    pytest.importorskip('GRSl2bgen')
    import xarray as xr
    from conftest import l2b_product

    from grstbx.driver import open_zarr_image, zarr_levels

    ds = l2b_product('2025-01-03T10:33:39', chla=1.5, size=1100).drop_vars('forecast_period')
    ds['Chla_OC2nasa'] = ds.Chla_OC2nasa * (1 + ds.x / ds.x.max())
    ds['owt_index_Bi2024'] = xr.where(ds['mask'] == 0, 3., np.nan)
    name = 'S2A_MSIL2B_20250103T103339_N0511_R108_T31TGJ_20250103T150000_V3.1.0'
    path = tmp_path / '31TGJ' / '2025' / '01' / '03' / f'{name}.nc'
    path.parent.mkdir(parents=True)
    encoding = {v: {'dtype': 'int16', 'scale_factor': 0.001, 'add_offset': 30., '_FillValue': -32768}
                for v in ('Chla_OC2nasa', 'TURB_dogliotti')}
    encoding['owt_index_Bi2024'] = {'dtype': 'uint8', '_FillValue': 0}
    ds.to_netcdf(path, encoding=encoding)

    store = batch.l2b_to_zarr(str(path), stac=False)
    assert store == str(path.parent / name / f'{name}.zarr')
    assert zarr_levels(store) == ['0', '1', '2']           # down to 256 pixels
    original, converted = xr.open_dataset(path, decode_coords='all'), open_zarr_image(store, float32=False)
    for variable in original.data_vars:
        assert np.array_equal(original[variable].values, converted[variable].values, equal_nan=True), variable
    assert converted.Chla_OC2nasa.encoding['dtype'] == 'int16'
    assert converted.Chla_OC2nasa.encoding['scale_factor'] == 0.001
    assert open_zarr_image(store, level=1).sizes['x'] == 550
    assert not batch.l2b_complete(store)                     # no Item
    assert batch.l2b_to_zarr(str(path), stac=False) == store


FAKE_GRS = """
import json, os, signal
from pathlib import Path
__version__ = '3.1.0'


class Process:
    def execute(self, level1, odir=None, **kwargs):
        self.odir = odir
        Path(os.environ['FAKE_PIDS']).open('a').write(f'{os.getpid()}\\n')
        if os.path.basename(level1).startswith('S2B'):       # the second image: killed as by the OOM killer
            os.makedirs(odir, exist_ok=True)                  # partial product left behind
            os.kill(os.getpid(), signal.SIGKILL)

    def write_output(self):
        store = Path(self.odir)
        store.mkdir(parents=True, exist_ok=True)
        (store / 'zarr.json').write_text(json.dumps({'attributes': {'multiscales': [{'layout': [{'group': '0'}]}]},
                                                     'zarr_format': 3, 'node_type': 'group'}))
        for var in ['.', 'Rrs', 'mask']:
            (store / '0' / var).mkdir(parents=True, exist_ok=True)
            (store / '0' / var / 'zarr.json').write_text('{}')
"""


def test_run_isolated(tmp_path, level1, monkeypatch):
    """Each image in its own process (spawn): a child killed (SIGKILL) fails its image only."""
    pkg = tmp_path / 'fake_pkgs' / 'grs'
    pkg.mkdir(parents=True)
    (pkg / '__init__.py').write_text(FAKE_GRS)
    monkeypatch.syspath_prepend(str(tmp_path / 'fake_pkgs'))      # sys.path is passed on to the children
    monkeypatch.setenv('FAKE_PIDS', str(tmp_path / 'pids.txt'))
    images = batch.list_images(level1, ['31TEJ'])
    run = batch.Batch(str(tmp_path / 'L2A'), cams_file_template=str(tmp_path / 'cams' / 'cams_{date:%Y-%m}.nc'),
                      max_cloud_cover=0.6, version='3.1.0', memory_interval=0.05)
    assert run.isolate
    plan = run.plan_level1(images)
    summary = run.run(plan, verbose=False)
    killed = plan['name'].str.startswith('S2B')
    assert summary['status'].tolist() == ['L2A failed' if k else s for k, s in zip(killed, ['done', 'done', 'cloudy'])]
    error = summary.loc[killed.values, 'error'].iloc[0]
    assert 'signal 9' in error and 'out of memory' in error
    assert not os.path.exists(os.path.dirname(plan.loc[killed.values, 'l2a'].iloc[0]))   # partial output removed
    done = plan[~killed & ~plan['cloudy']]
    assert batch.l2a_complete(done['l2a'].iloc[0])
    assert batch.read_profile(done['profile'].iloc[0])['status'] == 'done'           # written by the child
    pids = {int(p) for p in (tmp_path / 'pids.txt').read_text().split()}
    assert len(pids) == 2 and os.getpid() not in pids                              # one process per image

    # the failed image again, two at a time: still killed, the others skipped, records in the order of the plan
    rerun = run.run(run.plan_level1(images), verbose=False, workers=2)
    assert rerun['name'].tolist() == plan['name'].tolist()
    assert rerun['status'].tolist() == ['L2A failed' if k else s for k, s in zip(killed, ['skipped', 'skipped', 'cloudy'])]


def test_for_child_main_subclass(tmp_path):
    """A subclass defined in a notebook (__main__) reaches the child as its importable base class."""
    Notebook = type('TrexBatch', (batch.Batch,), {'__module__': '__main__', '_l2a_complete': lambda self, p: True})
    run = Notebook(str(tmp_path / 'L2A'), version='3.1.0')
    run.quick_check = True
    clone = run._for_child()
    assert type(clone) is batch.Batch and clone.quick_check and clone.l2a_dir == run.l2a_dir
    import pickle
    assert type(pickle.loads(pickle.dumps(clone))) is batch.Batch
    plain = batch.Batch(str(tmp_path / 'L2A'))
    assert plain._for_child() is plain


def test_run_long_lived_workers(tmp_path, level1, monkeypatch):
    """images_per_process: images processed one after the other by each child process, which is replaced after that
    many images or when it dies (the image it had fails, the next ones go to a new process); a package in the
    working folder does not shadow the one on the import path of the batch (children run with python -P)."""
    pkg = tmp_path / 'fake_pkgs' / 'grs'
    pkg.mkdir(parents=True)
    (pkg / '__init__.py').write_text(FAKE_GRS)
    monkeypatch.syspath_prepend(str(tmp_path / 'fake_pkgs'))
    monkeypatch.setenv('FAKE_PIDS', str(tmp_path / 'pids.txt'))
    shadow = tmp_path / 'checkout' / 'grs'               # e.g. a checkout of GRS as working folder
    shadow.mkdir(parents=True)
    (shadow / '__init__.py').write_text("raise ImportError('grs of the working folder')")
    monkeypatch.chdir(tmp_path / 'checkout')
    for day in ('03', '04', '05'):                       # 4 clear images, 1 killed (S2B), 1 cloudy
        make_level1(level1, '31TEJ', f'2025-08-{day}', L1C.replace('20250801T104041', f'202508{day}T104041'), 10.)
    images = batch.list_images(level1, ['31TEJ'])
    run = batch.Batch(str(tmp_path / 'L2A'), cams_file_template=str(tmp_path / 'cams' / 'cams_{date:%Y-%m}.nc'),
                      max_cloud_cover=0.6, version='3.1.0', memory_interval=0.05, images_per_process=2)
    plan = run.plan_level1(images)
    summary = run.run(plan, verbose=False, workers=2)
    killed = plan['name'].str.startswith('S2B').values
    expected = ['cloudy' if c else 'L2A failed' if k else 'done' for k, c in zip(killed, plan['cloudy'])]
    assert summary['status'].tolist() == expected and summary['name'].tolist() == plan['name'].tolist()
    assert 'signal 9' in summary.loc[killed, 'error'].iloc[0]
    assert not os.path.exists(os.path.dirname(plan.loc[killed, 'l2a'].iloc[0]))      # partial output removed
    done = plan[~killed & ~plan['cloudy'].values]
    assert all(batch.l2a_complete(p) for p in done['l2a'])
    assert all(batch.read_profile(p)['status'] == 'done' for p in done['profile'])
    pids = pd.Series([int(p) for p in (tmp_path / 'pids.txt').read_text().split()]).value_counts()
    assert os.getpid() not in pids.index and pids.sum() == len(done) + 1
    assert pids.max() == 2 and len(pids) < len(done) + 1                             # processes reused, 2 images at most

    # nothing left to do: no process started
    (tmp_path / 'pids.txt').unlink()
    rerun = run.run(run.plan_level1(images), verbose=False, workers=2)
    assert rerun.loc[~killed, 'status'].tolist() == ['cloudy' if c else 'skipped' for c in plan['cloudy'][~killed]]
    assert (tmp_path / 'pids.txt').read_text().split().__len__() == 1               # the failed image only, again
