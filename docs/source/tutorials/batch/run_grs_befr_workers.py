"""GRS on the BEFR L1C subsets with long-lived workers: each worker process imports GRS (and torch) once and
keeps the OmniCloudMask models (lru_cache of omnicloudmask), instead of one new process per image.
Same products and layout as run_grs_befr.py: <OUT>/YYYY/MM/DD/<L2A name>/<L2A name>.nc

Run it from pinned code (worktrees of grs, GRSdriver, GRSl2bgen and grstbx first on PYTHONPATH), under runjob:
  runjob -m 14G -n befr-grs -- /usr/bin/env YEARS='2024' PYTHONPATH=<pin>/grs:<pin>/GRSdriver:<pin>/GRSl2bgen:<pin>/grstbx \
      python -P -u run_grs_befr_workers.py 3
-P keeps the working folder off sys.path (a checkout there would shadow the pins); the spawned workers inherit
the parent's sys.path. Each worker logs the files of the packages it imported.
Tested on 2026-12-22 (grs v3.1.1, GRSdriver 2.2.0): products identical to one process per image (all variables
of the L2A and _anc files; only processing_time differs), ~110 s per image after the first, against ~165 s.

Usage: python -P run_grs_befr_workers.py [workers]     env: YEARS (default 2024), OUT, TASKS_PER_WORKER (default 20)
A Python error in one image writes <name>.err and the worker goes on. <name>.inprogress exists while an
image is processed: a product left with it (worker killed while writing) is partial, and it is redone. A worker that dies (segfault, OOM kill)
breaks the pool: the pool is rebuilt and the images in flight are run again, each in a fresh single-image
worker; an image that kills its worker there too gets <name>.err.
"""
import glob, os, re, sys, json, time, traceback
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

L1C = '/data/satellite/Sentinel-2/subset/hypernets/L1C/BEFR'
YEARS = os.environ.get('YEARS', '2024').split()
OUT = os.environ.get('OUT', '/data/satellite/Sentinel-2/subset/hypernets/L2A_v311/BEFR')
TASKS = int(os.environ.get('TASKS_PER_WORKER', '20'))   # a worker is replaced after this many images (memory)


def out_path(l1c):
    name = os.path.basename(l1c)[:-3].replace('MSIL1C', 'MSIL2A')
    d = re.search(r'_(\d{4})(\d{2})(\d{2})T', name).groups()
    return name, ''.join(d), os.path.join(OUT, *d, name, name + '.nc')


def init():
    import grs, GRSdriver, grstbx
    print(f'worker {os.getpid()}: grs {grs.__version__} {grs.__file__} | {GRSdriver.__file__} | {grstbx.__file__}',
          flush=True)


def one(l1c):
    import grs
    from grstbx.validation import cams_file  # only the CAMS lookup
    name, day, out = out_path(l1c)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    mark = out[:-3] + '.inprogress'   # removed once the product is complete: a product left with it is partial
    for leftover in (out, out[:-3] + '_anc.nc'):
        if os.path.exists(mark) and os.path.exists(leftover):
            os.remove(leftover)
    open(mark, 'w').write(f'{os.getpid()} {time.ctime()}\n')
    t = time.time()
    try:
        p = grs.Process()
        p.execute(l1c, cams_file=str(cams_file(day)), resolution=20)
        if p.no_water:
            open(out[:-3] + '_no_water.txt', 'w').write(json.dumps(p.no_water_info, default=str))
            os.remove(mark)
            return name, f'no_water {time.time() - t:.0f}s'
        p.odir = out
        p.write_output()
        os.remove(mark)
        return name, f'ok {time.time() - t:.0f}s'
    except Exception:
        open(out[:-3] + '.err', 'w').write(traceback.format_exc()[-20000:])
        return name, f'FAIL {time.time() - t:.0f}s'


def done(f):
    stem = out_path(f)[2][:-3]
    return os.path.exists(stem + '_no_water.txt') or (os.path.exists(stem + '.nc') and not os.path.exists(stem + '.inprogress'))


def todo(files):
    """Images without a complete product: no product, or one left partial (``.inprogress``) by a dead worker"""
    return [f for f in files if not done(f)]


def run(files, workers, tasks):
    """Run `files`; return those in flight when a worker died (empty if none died)."""
    ctx = mp.get_context('spawn')   # no fork of a process holding torch / dask threads
    queue, lost = list(files), []
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=init, max_tasks_per_child=tasks) as ex:
        # only `workers` images submitted at a time: when a worker dies, the pool fails every submitted image,
        # so only these few are run again one by one
        futs = {ex.submit(one, f): f for f in queue[:workers]}
        del queue[:workers]
        while futs:
            fu = next(as_completed(futs))
            f = futs.pop(fu)
            try:
                name, s = fu.result()
                print(name, s, flush=True)
            except BrokenProcessPool:
                lost = [f] + list(futs.values())
                break
            if queue:
                nxt = queue.pop(0)
                futs[ex.submit(one, nxt)] = nxt
    return lost


if __name__ == '__main__':
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    files = sorted(f for y in YEARS for f in glob.glob(os.path.join(L1C, y, '*.nc')))
    print(len(files), 'images,', len(todo(files)), 'to do', flush=True)
    dead = set()   # images that killed a single-image worker: not tried again
    while True:
        lost = run([f for f in todo(files) if f not in dead], workers, TASKS)
        if not lost:
            break
        # a worker died: run the images that were in flight one per fresh worker, to isolate the culprit
        print('worker died; images in flight run again one by one:', len(todo(lost)), flush=True)
        for f in todo(lost):
            if run([f], 1, 1):
                dead.add(f)
                name, _, out = out_path(f)
                open(out[:-3] + '.err', 'w').write('worker process died (segfault or OOM kill)\n')
                print(name, 'FAIL worker died', flush=True)
    print('end:', len(todo(files)), 'images without product', flush=True)
