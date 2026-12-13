"""
Matchup table of ``grstbx-validation-l2b matchups`` trimmed for the dashboard of the L2B matchups: only the
columns the dashboard reads, the rows with at least one valid pixel in the box (the others never pass
:func:`grstbx.validation_l2b.quality`), rounded so that the quality criteria keep the same matchups::

    python l2b_matchups_for_dashboard.py /data/satellite/Sentinel-2/validation_l2b/l2b_30TWT_rephy_molit.csv \\
        -o /data/satellite/Sentinel-2/validation_l2b/l2b_30TWT_dashboard.csv

prints the matchups meeting the default criteria before and after, by variable and algorithm (they must be equal).
"""

import argparse

import pandas as pd

from grstbx import validation_l2b as v2b

COLUMNS = ['image', 'platform', 'time', 'dataset', 'station', 'lat', 'lon', 'time_insitu', 'lag_h', 'time_precision',
           'chla', 'chla_method', 'qc_chla', 'turbidity', 'turbidity_unit', 'qc_turbidity', 'src_sampling_depth',
           'n_valid', 'frac_valid', 'frac_suspect', 'cv560', 'aot550', 'sza',
           'Chla_OC2nasa', 'Chla_M09B', 'Chla_NIRB', 'Chla_OWTblend_Ta2025', 'TURB_dogliotti',
           'Chla_OC2nasa_cv', 'Chla_M09B_cv', 'Chla_NIRB_cv', 'Chla_OWTblend_Ta2025_cv', 'TURB_dogliotti_cv',
           'owt_Spyrakos2018', 'owt_Bi2024', 'owt_Ta2025',
           'Rrs_443', 'Rrs_490', 'Rrs_560', 'Rrs_665', 'Rrs_705', 'Rrs_740', 'Rrs_783', 'Rrs_842', 'Rrs_865']
#: decimals: enough for the thresholds of the quality criteria to keep the same matchups
DECIMALS = {'lat': 5, 'lon': 5, 'lag_h': 3, 'frac_valid': 4, 'frac_suspect': 4, 'cv560': 5, 'aot550': 3, 'sza': 2,
            'Chla_OC2nasa': 4, 'Chla_M09B': 4, 'Chla_NIRB': 4, 'Chla_OWTblend_Ta2025': 4, 'TURB_dogliotti': 4,
            'Chla_OC2nasa_cv': 4, 'Chla_M09B_cv': 4, 'Chla_NIRB_cv': 4, 'Chla_OWTblend_Ta2025_cv': 4,
            'TURB_dogliotti_cv': 4, **{f'Rrs_{wl}': 6 for wl in (443, 490, 560, 665, 705, 740, 783, 842, 865)}}


def trim(table):
    """Rows with a valid pixel in the box, columns of the dashboard, rounded; times as ``YYYY-MM-DDTHH:MM``."""
    table = table[table.n_valid > 0]
    table = table[[c for c in COLUMNS if c in table]].round(DECIMALS)
    fmt = {c: pd.to_datetime(table[c]).dt.strftime('%Y-%m-%dT%H:%M') for c in ('time', 'time_insitu')}
    return table.assign(**fmt)


def counts(table):
    """Matchups meeting the default criteria, by variable and algorithm."""
    long = v2b.long_table(table[v2b.quality(table)])
    return long.groupby(['variable', 'algorithm']).size()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('table', help='matchup table of grstbx-validation-l2b matchups (.csv or .parquet)')
    ap.add_argument('-o', '--output', required=True, help='trimmed table (.csv)')
    a = ap.parse_args(argv)
    table = pd.read_parquet(a.table) if a.table.endswith('.parquet') else pd.read_csv(a.table)
    small = trim(table)
    small.to_csv(a.output, index=False)
    before, after = counts(table), counts(small)
    print(f'{len(table)} rows -> {len(small)}, {len(small.columns)} columns -> {a.output}')
    print(pd.DataFrame({'before': before, 'after': after}).to_string())
    if not before.equals(after):
        raise SystemExit('the trimmed table does not give the same matchups')


if __name__ == '__main__':
    main()
