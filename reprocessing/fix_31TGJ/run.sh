#!/bin/bash
# Reprocessing of 31TGJ with GRS pinned at v3.1.1, GRSl2bgen at 457721d and GRSdriver at 2.1.1 (see README.md).
#   ./run.sh --check     code and list only (foreground, nothing moved)
#   ./run.sh             the job, in jobs.slice (runjob: 24 GB cap, waits for free RAM); rerun it to resume
# Log: reprocess.log next to this file. Reads /data: no other archive-scale /data job at the same time.
set -euo pipefail
cd "$(dirname "$0")"
W=/home/harmel/Dropbox/Dropbox/work/git/satellite_app
export PYTHONPATH=$W/grs_v3.1.1:$W/GRSl2bgen_457721d:$W/GRSdriver_2.1.1
PY=/home/harmel/anaconda3/envs/py12/bin/python
if [ "${1:-}" = "--check" ]; then
    exec env -u GRSL2BGEN_TA2025_EXCLUDE $PY -u reprocess_31TGJ.py --check
fi
exec ~/.local/bin/runjob -m 24G -n grs311_31TGJ -w -- \
    /usr/bin/env -u GRSL2BGEN_TA2025_EXCLUDE PYTHONPATH=$PYTHONPATH /bin/bash -c "cd $PWD && exec $PY -u reprocess_31TGJ.py $* >> reprocess.log 2>&1"
