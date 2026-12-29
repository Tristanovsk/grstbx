"""
Validation of the GRSl2bgen algorithms alone, without atmospheric correction: the in situ Rrs of the validation
database are convolved with the spectral responses of the Sentinel-2 MSI bands and processed by the GRSl2bgen
chain as a one-line image (OWT, SPM and turbidity, Chl-a, CDOM, transparency), and each result is paired with the
in situ water quality of the same sampling event.

The errors are those of the algorithms (and of the in situ Rrs), not of GRS: compare them with the end-to-end
matchups of :mod:`grstbx.validation_l2b` to separate the two.

::

    grstbx-validation-algo --datasets telquel -o l2b_algo_telquel.csv
    grstbx-validation-algo --datasets telquel --owt_distance mahalanobis -o l2b_algo_telquel_maha.csv

or in Python::

    from grstbx import validation_algo as va

    table = va.matchup_table(['telquel'])              # one row per observation with Rrs
    long = va.long_table(table[va.quality(table)])
    va.metrics_table(long)

``owt_distance`` chooses the spectral distance of the OWT classifications of GRSl2bgen, as the option of the same
name of ``GRSl2bgen.process.Process``: ``'default'`` (spectral angle, Euclidean distance for Cordeiro2022SPM),
``'angle_magnitude'`` or ``'mahalanobis'`` (GRSl2bgen with these options, ``GRSl2bgen.owt.ANGLE_MAGNITUDE`` and
``MAHALANOBIS``). The blended Chl-a and SPM follow the classes and distances of this choice.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .validation_l2b import INSITU_DB as HARMONISED, OWT, PAIRS as L2B_PAIRS, long_table as _long_table, metrics_table

#: root of the in situ validation database (harmonised/, srf/)
INSITU_DB = str(Path(HARMONISED).parent)
#: MSI bands of the SRF file of the validation database -> nominal wavelengths of the GRS L2A products
MSI_BANDS = {'B1': 443, 'B2': 490, 'B3': 560, 'B4': 665, 'B5': 705, 'B6': 740, 'B7': 783, 'B8': 842,
             'B8A': 865, 'B11': 1610, 'B12': 2190}
#: in situ variable -> GRSl2bgen products compared with it (those of the end-to-end validation, and Kd490)
PAIRS = {**L2B_PAIRS, 'kd490': ('Kd490_KD2', 'Kd490_Lee13')}
#: in situ columns kept in the matchup table
INSITU_COLUMNS = ['obs_id', 'source_id', 'subsource', 'time', 'lat', 'lon', 'water_body', 'country', 'site_name',
                  'rrs_method', 'qc_rrs', 'qc_flag', 'chla', 'chla_hplc', 'chla_method', 'tss', 'turbidity',
                  'turbidity_unit', 'acdom440', 'secchi', 'kd490', 'bottom_depth', 'time_precision']
#: rrs_method -> protocol of the variables src_time_rrs_<protocol> (SCHEMA of the validation database)
RRS_PROTOCOLS = {'skylight_blocked': 'swr', 'above_water': 'awr'}
#: default quality criteria: Rrs flag of the source (0 good), all the bands to 865 nm
#: spectral distances of the OWT classifications (``owt_distance`` of GRSl2bgen; 'default': its own default)
OWT_DISTANCES = ('default', 'angle_magnitude', 'mahalanobis')
QC = {'qc_rrs': (0,), 'max_negative': 0}


def srf(sensor='S2A', db=INSITU_DB):
    """
    Spectral responses of the MSI bands (SRF CSV of the validation database), as the DataArray (wl, wl_hr)
    normalised to a unit sum expected by :func:`grstbx.validation.convolve_srf`, ``wl`` the nominal wavelengths of
    the GRS products.
    """
    table = pd.read_csv(Path(db) / 'srf' / f'{sensor}_MSI_srf.csv').set_index('wl')
    table = table[list(MSI_BANDS)].rename(columns=MSI_BANDS)
    da = xr.DataArray(table.values.T, dims=('wl', 'wl_hr'),
                      coords={'wl': list(MSI_BANDS.values()), 'wl_hr': table.index.values.astype(float)})
    da = da.clip(min=0)
    return da / da.sum('wl_hr')


def read_insitu(dataset, db=INSITU_DB, variables=INSITU_COLUMNS):
    """Observations of a harmonised dataset that have an Rrs spectrum: (table of the in situ values, Rrs (obs, wl))."""
    ds = xr.open_dataset(Path(db) / 'harmonised' / f'{dataset}.nc')
    keep = np.flatnonzero(ds['Rrs'].notnull().any('wl').values)
    ds = ds.isel(obs=keep)
    table = pd.DataFrame({v: ds[v].values for v in variables if v in ds and ds[v].dims == ('obs',)})
    table.insert(0, 'dataset', dataset)
    # time of the radiometry: src_time_rrs_<protocol> of the protocol of Rrs when the source gives it (telquel),
    # else the time of the observation
    table['time_rrs'] = pd.to_datetime(table['time'])
    from_source = np.zeros(len(table), bool)
    for method, protocol in RRS_PROTOCOLS.items():
        var = f'src_time_rrs_{protocol}'
        if var in ds and 'rrs_method' in table:
            use = (table.rrs_method == method).values & ~np.isnat(ds[var].values)
            table.loc[use, 'time_rrs'] = ds[var].values[use]
            from_source |= use
    # an observation dated to the day only (00:00) gives no time of day, hence no sun position
    day_only = (table['time_precision'] == 'day').values if 'time_precision' in table else np.zeros(len(table), bool)
    table['time_rrs_known'] = from_source | (~day_only & table['time_rrs'].notna().values)
    rrs = ds['Rrs'].load().assign_coords(obs=np.arange(len(keep)))
    ds.close()
    return table, rrs


def sun_zenith(time, lat, lon):
    """
    Solar zenith angle (degrees) at UTC times and positions (NOAA approximation, ~0.1 degree; Spencer 1971 for
    the declination and the equation of time).
    """
    t = pd.DatetimeIndex(pd.to_datetime(time))
    gamma = 2 * np.pi / 365 * (t.dayofyear.values - 1 + (t.hour.values - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma) - 0.006758 * np.cos(2 * gamma)
            + 0.000907 * np.sin(2 * gamma) - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma))
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
                       - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma))
    minutes = t.hour.values * 60 + t.minute.values + t.second.values / 60
    hour_angle = np.radians((minutes + eqtime + 4 * np.asarray(lon, float)) / 4 - 180)
    lat = np.radians(np.asarray(lat, float))
    cos_sza = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    return np.degrees(np.arccos(np.clip(cos_sza, -1, 1)))


def _raster(rrs_bands, sza=None):
    """One-line image (wl, y, x) of band Rrs (obs, wl), as the L2A raster read by the GRSl2bgen modules, with the
    sun zenith angle ``sza`` (degrees, one per observation) if given."""
    rrs = rrs_bands.transpose('wl', 'obs').values.astype('float32')[:, None, :]
    n = rrs.shape[-1]
    ds = xr.Dataset({'Rrs': (('wl', 'y', 'x'), rrs)},
                    coords={'wl': rrs_bands.wl.values, 'y': [0.], 'x': np.arange(n, dtype=float)})
    if sza is not None:
        ds['sza'] = (('y', 'x'), np.asarray(sza, 'float32')[None, :])
    return ds


def _owt_process(raster, owt_distance='default'):
    """``GRSl2bgen.owt.OWT_process`` of the raster with the spectral distance `owt_distance` (see `OWT_DISTANCES`)."""
    from GRSl2bgen.owt import OWT_process

    if owt_distance in (None, 'default'):
        return OWT_process(raster, chunk=None)
    if owt_distance not in OWT_DISTANCES:
        raise ValueError(f'unknown owt_distance {owt_distance!r}: one of {OWT_DISTANCES}')
    try:
        return OWT_process(raster, owt_distance=owt_distance, chunk=None)
    except (TypeError, ValueError) as e:
        import GRSl2bgen
        raise RuntimeError(f'GRSl2bgen {getattr(GRSl2bgen, "__version__", "")} ({GRSl2bgen.__file__}) has no '
                           f'owt_distance={owt_distance!r}: {e}') from e


def l2b_from_rrs(rrs_bands, sza=None, owt_distance='default'):
    """
    GRSl2bgen products of band Rrs, computed as on the L2A images (same modules and order as
    ``GRSl2bgen.process.Process.execute``, without the QC of the SWIR bands, which in situ Rrs do not cover).

    :param rrs_bands: DataArray (obs, wl) at the nominal wavelengths of the GRS L2A products
    :param sza: sun zenith angle of each observation (degrees), needed by the QAA products of transparency
                (Secchi depth Zsd_Lee15, Kd490_Lee13, Zeu_Lee05)
    :param owt_distance: spectral distance of the OWT classifications, one of `OWT_DISTANCES` (default: that of
                         GRSl2bgen)
    :return: DataFrame, one row per observation: every scalar product, and for each OWT classification the class
             of smallest distance ``owt_<name>`` and its distance ``owt_dist_<name>``
    """
    from GRSl2bgen.cdom import Cdom
    from GRSl2bgen.chlorophyll_a import Chl
    from GRSl2bgen.suspended_particulate_matter import Spm
    from GRSl2bgen.transparency import Transparency

    raster = _raster(rrs_bands, sza)
    owt = _owt_process(raster, owt_distance)
    owt.execute()
    spm = Spm(raster, xowt_prod=owt.xowt_Cordeiro2022SPM)
    spm.process()
    chl = Chl(raster, xowt_prod=owt.xowt_spyrakos2018)
    chl.process()
    cdom = Cdom(raster, chl=chl.output.get('Chla_OWTblend_Ta2025'))
    cdom.process()
    trans = Transparency(raster)
    trans.process()
    out = xr.merge([owt.output, chl.output, spm.output, cdom.output, trans.output], compat='override').load()
    table = {}
    for name, da in out.data_vars.items():
        dims = [d for d in da.dims if d not in ('y', 'x')]
        if not dims:
            table[name] = da.transpose('y', 'x').values[0]
    for name in OWT:
        index, dist = out.get(f'owt_index_{name}'), out.get(f'owt_dist_{name}')
        if index is not None:
            other = [d for d in index.dims if d not in ('y', 'x')]     # classes ranked by distance, or best only
            first = {other[0]: 0} if other else {}
            table[f'owt_{name}'] = index.isel(first).transpose('y', 'x').values[0]
            table[f'owt_dist_{name}'] = dist.isel(first).transpose('y', 'x').values[0]
    return pd.DataFrame(table)


def grsl2bgen_version():
    """Version and commit of the GRSl2bgen package used (commit empty if not a git checkout)."""
    import GRSl2bgen
    path = Path(GRSl2bgen.__file__).parent
    try:
        commit = subprocess.run(['git', '-C', str(path), 'rev-parse', '--short', 'HEAD'], capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = ''
    return getattr(GRSl2bgen, '__version__', ''), commit


def matchup_table(datasets, db=INSITU_DB, sensor='S2A', owt_distance='default'):
    """
    One row per observation with an Rrs spectrum: in situ values, Rrs of the MSI bands (``Rrs_<wl>``), number of
    negative band values in 400-865 nm (``n_negative``), GRSl2bgen products of these Rrs, with the OWT spectral
    distance `owt_distance` (one of `OWT_DISTANCES`, recorded in ``table.attrs``).
    """
    if owt_distance not in OWT_DISTANCES:
        raise ValueError(f'unknown owt_distance {owt_distance!r}: one of {OWT_DISTANCES}')
    from .validation import convolve_srf

    response = srf(sensor, db)
    tables = []
    for dataset in datasets:
        insitu, rrs = read_insitu(dataset, db)
        bands = convolve_srf(rrs, response)
        visible = bands.sel(wl=[w for w in bands.wl.values if 400 <= w <= 865])
        insitu['n_negative'] = (visible < 0).sum('wl').values
        insitu['n_bands'] = visible.notnull().sum('wl').values
        for w in bands.wl.values:
            insitu[f'Rrs_{w}'] = bands.sel(wl=w).values
        # sun at the time of the radiometry (UTC); unknown for a date without time (no QAA transparency then)
        insitu['sza'] = np.where(insitu.time_rrs_known, sun_zenith(insitu.time_rrs, insitu.lat, insitu.lon), np.nan)
        l2b = l2b_from_rrs(bands, insitu.sza.values, owt_distance=owt_distance)
        tables.append(pd.concat([insitu, l2b], axis=1))
    table = pd.concat(tables, ignore_index=True)
    version, commit = grsl2bgen_version()
    table.attrs = {'GRSl2bgen': version, 'GRSl2bgen_commit': commit, 'sensor': sensor, 'owt_distance': owt_distance}
    return table


def quality(table, qc_rrs=QC['qc_rrs'], max_negative=QC['max_negative'], min_bands=9):
    """In situ Rrs accepted: flag of the source in ``qc_rrs`` (None: all), at most ``max_negative`` negative
    bands in 400-865 nm and at least ``min_bands`` bands (443 to 865 nm) covered. Where a dataset has no Rrs flag
    (``qc_rrs`` empty), its overall flag ``qc_flag`` stands for it: for GLORIA, BRAZA and China lakes it sums up
    the spectral quality control of the source (noisy red or blue, baseline shift, QWIP...)."""
    ok = table.n_bands >= min_bands
    if qc_rrs is not None:
        flag = table['qc_rrs'] if 'qc_rrs' in table else pd.Series(np.nan, index=table.index)
        if 'qc_flag' in table:
            flag = flag.fillna(table['qc_flag'])
        ok &= flag.isin(qc_rrs)
    if max_negative is not None:
        ok &= table.n_negative <= max_negative
    return ok


def long_table(table, pairs=PAIRS):
    """One row per observation, in situ variable and algorithm (``insitu``, ``sat``), see
    :func:`grstbx.validation_l2b.long_table`; no in situ quality flag applied."""
    return _long_table(table, pairs=pairs, insitu_qc=None)


def main(argv=None):
    """``grstbx-validation-algo``: GRSl2bgen algorithms on the in situ Rrs of the validation database."""
    ap = argparse.ArgumentParser(prog='grstbx-validation-algo', description=main.__doc__.strip())
    ap.add_argument('--datasets', nargs='+', default=['telquel'])
    ap.add_argument('--db', default=INSITU_DB)
    ap.add_argument('--sensor', default='S2A', help='SRF of the validation database (S2A or S2B)')
    ap.add_argument('--owt_distance', choices=OWT_DISTANCES, default='default',
                    help='spectral distance of the OWT classifications of GRSl2bgen (default: its own)')
    ap.add_argument('-o', '--output', required=True, help='.csv or .parquet')
    a = ap.parse_args(argv)
    table = matchup_table(a.datasets, db=a.db, sensor=a.sensor, owt_distance=a.owt_distance)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False) if out.suffix == '.parquet' else table.to_csv(out, index=False)
    ok = quality(table)
    print(f'{len(table)} observations with Rrs ({table.groupby("dataset").size().to_dict()}), {int(ok.sum())} '
          f'meeting the default criteria; GRSl2bgen {table.attrs["GRSl2bgen"]} ({table.attrs["GRSl2bgen_commit"]}), '
          f'OWT distance {a.owt_distance} -> {out}')
    m = metrics_table(_positive(long_table(table[ok])))
    if len(m):
        print(m[['N', 'eps', 'beta']].round(1).rename(columns={'eps': 'MdSA', 'beta': 'SSPB'}).to_string())
    return 0


def _positive(long):
    return long[(long.insitu > 0) & (long.sat > 0)]


if __name__ == '__main__':
    sys.exit(main())
