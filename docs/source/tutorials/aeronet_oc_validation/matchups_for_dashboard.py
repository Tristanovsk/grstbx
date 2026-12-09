"""
Matchup tables of ``grstbx-validation matchups`` trimmed for the published dashboard of the matchups (Claude
artifact, files attached in its Sources): only the columns the dashboard reads, the rows with a valid window (finite
Rrs_sat, Rrs_insitu and cv560: the others never pass :func:`grstbx.validation.quality`), rounded so that the
quality criteria keep the same matchups, and the list of the stations with their positions::

    python matchups_for_dashboard.py -o <folder> \\
        --table AERONET-OC aeronet_oc /data/satellite/validation/matchups/grs_3.1.1.csv \\
        --table HYPERNETS hypernets /data/satellite/validation/hypernets/matchups/hypernets_grs_3.1.1.csv

writes ``<folder>/aeronet_oc_grs_<version>.csv``, ``hypernets_grs_<version>.csv`` and ``stations.csv``, and prints
the matchups meeting the default criteria before and after (they must be equal).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from grstbx import validation as val

COLUMNS = ['station', 'time', 'wl', 'wl_insitu', 'Rrs_sat', 'Rrs_sat_std', 'Rrs_insitu', 'Rrs_insitu_fQ',
           'Rrs_insitu_IOP', 'Rrs_insitu_nadir', 'level', 'lag_min', 'frac_valid', 'cv560', 'n_valid', 'aot550_sat',
           'BRDFg', 'sza', 'platform', 'aerosol_model']
#: decimals: enough for the thresholds of the quality criteria to keep the same matchups
DECIMALS = {'Rrs_sat': 6, 'Rrs_sat_std': 6, 'Rrs_insitu': 6, 'Rrs_insitu_fQ': 6, 'Rrs_insitu_IOP': 6,
            'Rrs_insitu_nadir': 6, 'lag_min': 3, 'frac_valid': 5, 'cv560': 6, 'aot550_sat': 3, 'BRDFg': 5, 'sza': 2}


def trim(table):
    """Rows with a valid window, columns of the dashboard, rounded; times as ``YYYY-MM-DDTHH:MMZ``."""
    table = table[np.isfinite(table.Rrs_sat) & np.isfinite(table.Rrs_insitu) & np.isfinite(table.cv560)]
    table = table[[c for c in COLUMNS if c in table]].round(DECIMALS)
    return table.assign(time=pd.to_datetime(table.time).dt.strftime('%Y-%m-%dT%H:%MZ'))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-o', '--output', required=True, help='folder of the trimmed tables')
    ap.add_argument('--table', nargs=3, action='append', required=True, metavar=('NETWORK', 'NAME', 'CSV'),
                    help='in situ network (as in the dashboard), file name prefix, matchup table')
    a = ap.parse_args(argv)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    stations = []
    for network, name, path in a.table:
        table = val.read_table(path)
        # levels of the default criteria: AERONET-OC Level 2.0 and 1.5; all the others (HYPERNETS qc0)
        levels = {} if network == 'AERONET-OC' else {'levels': None}
        small = trim(table)
        print(f'{network}: {len(table)} rows -> {len(small)}; default criteria: {int(val.quality(table, **levels).sum())}'
              f' -> {int(val.quality(small, **levels).sum())}')
        version = '_'.join(sorted(table.version.astype(str).unique()))
        small.to_csv(out / f'{name}_grs_{version}.csv', index=False)
        stations.append(table.groupby('station')[['lon', 'lat']].first().round(4).assign(network=network)
                        .reset_index())
    pd.concat(stations)[['network', 'station', 'lon', 'lat']].to_csv(out / 'stations.csv', index=False)


if __name__ == '__main__':
    main()
