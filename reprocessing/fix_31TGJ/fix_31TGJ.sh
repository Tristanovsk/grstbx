#!/bin/bash
# 222 L2A products of 31TGJ incomplete after an interrupted rclone sync (pyramid levels without Rrs or mask):
# copy (not sync: the local ..._V3.1.1 product of 20250709 is not on the remote) from mag_watqual, then STAC rebuild.
set -eo pipefail
D=/data/satellite/Sentinel-2/fix_31TGJ
exec >> $D/fix_31TGJ.log 2>&1
echo "$(date '+%F %T') rclone copy"
rclone copy --transfers 8 --checkers 16 --stats 5m --stats-one-line \
    mag_watqual:data/satellite/sentinel2/L2A_zarr/31TGJ /data/satellite/Sentinel-2/L2A_zarr/31TGJ
echo "$(date '+%F %T') STAC rebuild"
/home/harmel/anaconda3/envs/py12/bin/python - <<'P'
from grstbx import stac
L2A, L2B, B = '/data/satellite/Sentinel-2/L2A_zarr', '/data/satellite/Sentinel-2/L2B_zarr', 's3://grstbx-s3'
counts, skipped = stac.build_catalog({L2A: f'{B}/sentinel-2/l2a', L2B: f'{B}/sentinel-2/l2b'}, '/data/satellite/s3/grstbx-s3/stac')
print('STAC catalogue', counts, f'{len(skipped)} incomplete products left out')
for s in list(skipped)[:20]: print('  skipped:', s)
P
echo "$(date '+%F %T') done"
