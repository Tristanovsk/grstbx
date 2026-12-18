# Reprocessing of 31TGJ with pinned GRS v3.1.1 (Dec 2026)

## Why
- 234 of the 243 L2A products of 31TGJ (V3.1.0, made on the CNES cluster, 2025-01 to 2026) have truncated Zarr
  pyramids: the last variables of each level are missing, and `mask` is missing at the coarse levels. The STAC
  catalogue (`grstbx.stac.build_catalog`, `l2a_complete`) leaves them out.
- `fix_31TGJ.sh` (12 Dec 2026) copied 31TGJ again from `mag_watqual:data/satellite/sentinel2/L2A_zarr/31TGJ`
  with `rclone copy`. It did not help: the remote copies are truncated in the same way, and 234 products are still
  left out (`fix_31TGJ.log`). No other copy exists.
- The only V3.1.1 product (2025-07-09, R108) was made on 23 Nov 2026 from the editable grs checkout, not from
  pinned code. It is reprocessed too.

## What
`reprocess_31TGJ.py`, launched by `run.sh`:
1. One image per acquisition of the old L2A products (241 acquisitions, 2025: 184, 2026: 57), matched to the
   latest processing of CDSE (`images_31TGJ.csv`; baselines 05.11 and 05.12, 83 GB). CAMS: daily files (the
   monthly files stop in Dec 2024).
2. The old products (243 L2A, 249 L2B, mostly NetCDF V3.1.0) are moved, not deleted, to
   `/data/satellite/Sentinel-2/superseded_31TGJ_v310_20261213` (`old_products_31TGJ.csv`).
3. L1C download from CDSE.
4. GRS L2A, same settings as the 30TWT archive: 20 m, AOT 480 m, Zarr pyramids, STAC.
5. GRSl2bgen L2B in Zarr pyramids, Ta2025 with the default classes of GRSl2bgen (no exclusion; the exclusion
   of 5a is specific to the Tarasenko study of 30TWT).
6. STAC catalogue rebuilt.
7. Check of every product: `check_products.csv` (processor grs_cnes_3.1.1, no gas_coupling, processed by this
   job, complete pyramid, L2B present).

## Code
- grs: worktree `satellite_app/grs_v3.1.1` at tag v3.1.1 (72d72da)
- GRSl2bgen: worktree `satellite_app/GRSl2bgen_457721d` at 457721d (version 1.2.0)
- grstbx: the editable checkout (batch, download, stac), as for 30TWT.
- GRSdriver: worktree `satellite_app/GRSdriver_2.1.1` at tag 2.1.1 (16dc21b) in `run.sh` since 13 Dec 2026 14:40,
  after an out-of-memory kill (whole machine, 14:27, image 229). Before that, and in the run resumed at 14:31
  (job-grs311_31TGJ-20261213-143112, launched before the pin), GRSdriver came from the editable checkout at
  d2d9209, whose package code is identical to 2.1.1 (no diff in `GRSdriver/`). Keep that checkout unchanged
  until this run ends (GRSdriver 2.2.0 changes the Sentinel-2 angles).
Step 0 stops the job if the imports do not come from the worktrees. Remove the worktrees once the products are
checked.

There is no DEM file for 31TGJ, as for 30TWT. In v3.1.1 the DEM is only written to the output (the kernel uses the
CAMS surface pressure), so the new products have a NaN `dem` variable, whereas the V3.1.0 products had the
Copernicus DEM of the CNES cluster.

## Run
    ./run.sh --check     # code and list only (passed on 12 Dec 2026: 241 images, 0 missing CAMS, 788 GB free)
    ./run.sh             # the job (runjob, 24 GB cap); rerun to resume; log: reprocess.log
    GRS_WORKERS=2 ./run.sh   # two GRS processes at a time, if memory allows
Afterwards: `python reprocess_31TGJ.py --remove-l1c` (with the same PYTHONPATH) once all products are OK.

## Outcome (13–18 Dec 2026)
- Run from `/data/satellite/Sentinel-2/fix_31TGJ` (the scripts use their own directory for the lists, the check
  and the log); this folder is the record of that run. `reprocess_steps.log` keeps the step lines of
  `reprocess.log` (2.4 MB with the processing messages, left on `/data`).
- The job was killed three times by the out-of-memory killer of the whole machine (13 Dec 14:27, 14:57 and 23:38,
  never at its own 24 GB cap) and resumed each time; it ended on 14 Dec 06:02.
- 241/241 products OK (`check_products.csv`): 230 L2A + L2B V3.1.1, 11 images without water. STAC catalogue:
  grs-l2a 2765, grs-l2b 2553 items, no incomplete product left out (234 before).
- Bug fixed in step 7: `START` was the launch time of the current run, so a resumed run failed the products of the
  earlier ones (11/241 OK at 06:01); it is now the first launch, 2026-12-13T02:30, and the check was recomputed.
- 14 Dec 09:10: `--remove-l1c` run (241 L1C removed, 83 GB); worktrees `grs_v3.1.1`, `GRSl2bgen_457721d` and
  `GRSdriver_2.1.1` removed.
- 18 Dec: `superseded_31TGJ_v310_20261213` removed (492 old products, 8.4 GB; list in `old_products_31TGJ.csv`).
