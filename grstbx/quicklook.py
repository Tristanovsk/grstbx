"""
Quicklooks of sites at 10 m: true-colour (RGB) and red-edge (ReGB) composites of Sentinel-2 Level-1C images,
true-colour images of the GRS remote sensing reflectance, and catalogues of sites (grids of quicklooks).

The Level-1C images are read in place: only the window of the bands around the site is read, from a local
``.SAFE`` folder or from the S3 interface of the Copernicus Data Space Ecosystem (``s3://eodata/...``, keys of
:func:`grstbx.download.cdse_storage_options`). The bands at 20 m (B05 of the ReGB composite) are resampled to
the 10 m grid of B02, B03 and B04.

Composites (:data:`COMPOSITES`):

- ``'rgb'``: B04, B03, B02 (665, 560, 490 nm), true colour;
- ``'regb'``: B05, B03, B02 (705, 560, 490 nm), red edge: phytoplankton blooms (high reflectance at 705 nm)
  in red.

Contrast of the Level-1C images (:func:`stretch_toa`): TOA reflectance (radiometric offset of the processing
baselines >= 04.00 removed), minus a dark value per band over the water (first-order removal of the path
radiance, which dominates the signal of the water), then the water (NDWI of B03 and B08 > 0) and the land
stretched separately, each with a white point common to the three bands (so that the hue is kept) and a
gamma. The white point of the water is not taken below ``min_range`` above the dark value, so that the noise
and the striping of the homogeneous clear waters are not stretched. The colours of different images are
therefore not directly comparable.

Example
-------
>>> from grstbx import quicklook as ql
>>> win = ql.read_l1c_window('/data/L1C/31TFJ/2021/08/22/S2B_MSIL1C_20210822T...SAFE', 5.097, 43.442,
...                          size=10000, composite='regb')
>>> fig, ax = plt.subplots()
>>> ql.plot_quicklook(ax, win, title='BEFR', marker=(5.097, 43.442))
>>> items = [ql.QuickLook('AAOT', ql.read_l1c_window(safe_aaot, 12.508, 45.314)), ...]
>>> ql.catalogue(items, 'catalogue.jpg', ncol=5)

Reading many sites: :func:`read_l1c_windows` reads them in processes (GDAL ``/vsis3/`` reads of JPEG2000 from
threads returned windows of zeros), and the S3 interface of CDSE may answer ``429 Too Many Requests`` when too
many windows are read at once (keep ``workers`` around 4).
"""
import glob
import os
import re
from dataclasses import dataclass, field

import numpy as np
import xarray as xr

#: bands (red, green, blue) of the composites, and their central wavelengths (nm)
COMPOSITES = {
    'rgb': ('B04', 'B03', 'B02'),
    'regb': ('B05', 'B03', 'B02'),
}
WAVELENGTHS = {'B02': 490, 'B03': 560, 'B04': 665, 'B05': 705, 'B08': 842}
#: band of the water mask (NDWI with B03)
NIR_BAND = 'B08'

_BASELINE = re.compile(r'_N(\d{4})_')
_SENSING = re.compile(r'_(\d{8})T(\d{6})_')


# ----------------------------------------------------------------------------------------------------------
# reading
# ----------------------------------------------------------------------------------------------------------

def _is_url(path):
    return '://' in str(path)


def band_paths(safe, bands, storage_options=None):
    """
    Paths of the JPEG2000 files of `bands` in a Level-1C product, readable by rasterio (``/vsis3/`` for
    ``s3://`` URLs).

    :param safe: ``.SAFE`` folder, local or ``s3://bucket/...``
    :param bands: band names, e.g. ``('B04', 'B03', 'B02')``
    :return: dict band -> path
    """
    safe = str(safe).rstrip('/')
    if _is_url(safe):
        import s3fs
        from .download import cdse_storage_options

        fs = s3fs.S3FileSystem(**(storage_options or cdse_storage_options()))
        files = fs.glob(safe.split('://', 1)[1] + '/GRANULE/*/IMG_DATA/*.jp2')
        files = ['/vsis3/' + f for f in files]
    else:
        files = glob.glob(os.path.join(safe, 'GRANULE', '*', 'IMG_DATA', '*.jp2'))
    out = {}
    for band in bands:
        match = [f for f in files if f.endswith(f'_{band}.jp2')]
        if not match:
            raise FileNotFoundError(f'no {band} band in {safe}')
        out[band] = match[0]
    return out


def reflectance_offset(name):
    """Offset of the digital numbers (``-1000`` for the processing baselines >= 04.00, else 0)."""
    m = _BASELINE.search(os.path.basename(str(name).rstrip('/')))
    return -1000. if m and int(m.group(1)) >= 400 else 0.


def _rasterio_env(path, storage_options=None):
    """rasterio environment of a product: S3 session for the ``s3://`` URLs (endpoint and keys of fsspec)."""
    import rasterio

    if not _is_url(path):
        return rasterio.Env()
    from rasterio.session import AWSSession
    from .download import cdse_storage_options

    so = storage_options or cdse_storage_options()
    endpoint = so.get('client_kwargs', {}).get('endpoint_url', '')
    https = not endpoint.startswith('http://')
    session = AWSSession(aws_access_key_id=so.get('key'), aws_secret_access_key=so.get('secret'),
                         profile_name=so.get('profile'),
                         endpoint_url=endpoint.split('://', 1)[-1] or None)
    # not GDAL_DISABLE_READDIR_ON_OPEN: with it, the JPEG2000 tiles decoded as zeros (GDAL 3.8, OpenJPEG)
    return rasterio.Env(session, AWS_VIRTUAL_HOSTING=False, AWS_HTTPS='YES' if https else 'NO',
                        GDAL_HTTP_MAX_RETRY=4, GDAL_HTTP_RETRY_DELAY=2)


def read_l1c_window(safe, lon, lat, size=5000., composite='rgb', resolution=10., storage_options=None):
    """
    TOA reflectance of the bands of a composite (and of the NIR band of the water mask) in a square window
    centred on a point, at 10 m.

    :param safe: Level-1C ``.SAFE`` folder, local or ``s3://eodata/...`` (CDSE)
    :param lon, lat: centre of the window (degrees)
    :param size: side of the window (m)
    :param composite: key of :data:`COMPOSITES`, or a tuple of three band names
    :param resolution: pixel size of the output grid (m); the bands of another resolution are resampled
                       (bilinear)
    :param storage_options: options of s3fs for the ``s3://`` URLs (default: CDSE keys)
    :return: xarray.DataArray (band, y, x) of TOA reflectance, NaN outside the image, with the coordinates
             band, wl, y, x and the attributes crs (WKT), product, date, platform, lon, lat, composite
    """
    import pyproj
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds

    rgb = COMPOSITES[composite] if isinstance(composite, str) else tuple(composite)
    bands = list(dict.fromkeys(rgb + (NIR_BAND, 'B03')))
    paths = band_paths(safe, bands, storage_options)
    offset = reflectance_offset(safe)
    n = int(round(size / resolution))
    out, crs, x0, y1 = {}, None, None, None
    with _rasterio_env(safe, storage_options):
        for band in bands:
            with rasterio.open(paths[band]) as src:
                if crs is None:
                    crs = src.crs
                    x, y = pyproj.Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat)
                    # grid of `resolution` aligned on the pixels of the tile
                    x0 = np.floor((x - size / 2) / resolution) * resolution
                    y1 = np.floor((y + size / 2) / resolution) * resolution
                win = from_bounds(x0, y1 - n * resolution, x0 + n * resolution, y1, src.transform)
                dn = src.read(1, window=win, out_shape=(n, n), boundless=True, fill_value=0,
                              resampling=Resampling.bilinear).astype(np.float32)
            rho = (dn + offset) / 1e4
            rho[dn == 0] = np.nan
            out[band] = rho
    if all(np.isnan(v).all() for v in out.values()):
        raise IOError(f'empty window (outside the image, or read failure) in {safe}')
    name = os.path.basename(str(safe).rstrip('/'))
    sensing = _SENSING.search(name)
    da = xr.DataArray(np.stack([out[b] for b in bands]), dims=('band', 'y', 'x'),
                      coords={'band': bands, 'wl': ('band', [WAVELENGTHS.get(b, np.nan) for b in bands]),
                              'y': y1 - (np.arange(n) + 0.5) * resolution,
                              'x': x0 + (np.arange(n) + 0.5) * resolution},
                      name='rho_toa')
    da.attrs.update(crs=crs.to_wkt(), product=name, platform=name[:3], lon=lon, lat=lat,
                    composite=composite if isinstance(composite, str) else ','.join(rgb),
                    rgb_bands=','.join(rgb),
                    date=(f'{sensing.group(1)[:4]}-{sensing.group(1)[4:6]}-{sensing.group(1)[6:]}'
                          if sensing else ''))
    return da


def _read_job(job):
    safe, lon, lat, kwargs = job
    try:
        return read_l1c_window(safe, lon, lat, **kwargs)
    except Exception as exc:  # one failing site does not stop the others
        return exc


def read_l1c_windows(jobs, workers=4, **kwargs):
    """
    :func:`read_l1c_window` for several sites, in processes.

    :param jobs: iterable of ``(safe, lon, lat)``
    :param workers: number of processes (about 4 for CDSE, which limits the request rate)
    :param kwargs: arguments of :func:`read_l1c_window` (size, composite, resolution, storage_options)
    :return: list of DataArrays, or of the exceptions of the failed reads, in the order of `jobs`
    """
    jobs = [(str(s), float(lo), float(la), kwargs) for s, lo, la in jobs]
    if workers <= 1 or len(jobs) <= 1:
        return [_read_job(j) for j in jobs]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        return list(pool.map(_read_job, jobs))


def _check_complete(ds, path):
    """Error on an incomplete store (coordinates not written: NaN x/y), instead of reading its fill values."""
    for c in ('x', 'y'):
        if c in ds.coords and ds.sizes.get(c) and np.isnan(ds[c].values[:1]).any():
            raise ValueError(f'{path}: NaN {c} coordinates, incomplete product (see grstbx.batch.l2a_complete)')


def read_rrs_window(l2a, lon, lat, size=5000., wavelengths=(665, 560, 490)):
    """
    Rrs of a GRS L2A product (NetCDF, or Zarr store at full resolution) in a square window centred on a point.

    :param l2a: path of the product (``.nc`` or ``.zarr``)
    :param wavelengths: wavelengths (nm, nearest) of the red, green and blue channels
    :return: xarray.DataArray (wl, y, x) of Rrs (sr-1) with a ``water`` coordinate (y, x), True for the
             valid water pixels of GRS (``mask == 0``), and the attributes crs, product, date, lon, lat
    """
    import pyproj

    l2a = str(l2a)
    if l2a.rstrip('/').endswith('.zarr'):
        try:
            ds = xr.open_zarr(l2a, group='0')            # GRS 3.x: multiscale pyramid
        except Exception:
            ds = xr.open_zarr(l2a)
    else:
        ds = xr.open_dataset(l2a)
    _check_complete(ds, l2a)
    with ds:
        if 'spatial_ref' in ds and 'crs_wkt' in ds['spatial_ref'].attrs:
            crs = pyproj.CRS.from_wkt(ds['spatial_ref'].attrs['crs_wkt'])
        else:
            crs = pyproj.CRS(ds.rio.crs)
        x, y = pyproj.Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat)
        h = size / 2
        ys = slice(y + h, y - h) if ds.y[0] > ds.y[-1] else slice(y - h, y + h)
        sub = ds.sel(x=slice(x - h, x + h), y=ys)
        rrs = sub['Rrs'].sel(wl=list(wavelengths), method='nearest').load()
        water = (sub['mask'] == 0).load() if 'mask' in sub else np.isfinite(rrs).all('wl')
        if sub.y[0] < sub.y[-1]:
            rrs, water = rrs.isel(y=slice(None, None, -1)), water.isel(y=slice(None, None, -1))
        name = os.path.basename(l2a.rstrip('/'))
        sensing = _SENSING.search(name)
        rrs = rrs.assign_coords(water=water.drop_vars([c for c in water.coords if c not in ('y', 'x')]))
        rrs.attrs = {'crs': crs.to_wkt(), 'product': name, 'platform': name[:3], 'lon': lon, 'lat': lat,
                     'composite': 'rrs',
                     'date': (f'{sensing.group(1)[:4]}-{sensing.group(1)[4:6]}-{sensing.group(1)[6:]}'
                              if sensing else '')}
    return rrs


# ----------------------------------------------------------------------------------------------------------
# contrast
# ----------------------------------------------------------------------------------------------------------

def water_mask(green, nir):
    """Water pixels: NDWI of the green and NIR bands > 0."""
    with np.errstate(invalid='ignore', divide='ignore'):
        return (green - nir) / (green + nir) > 0.


def stretch_toa(rgb, green=None, nir=None, gamma_water=0.5, gamma_land=0.6, white_water=99.8,
                white_land=99.5, dark=0.5, min_range=0.03):
    """
    Contrast of a composite of TOA reflectance (see the module documentation).

    :param rgb: array (y, x, 3) of TOA reflectance (red, green, blue channels), or a DataArray of
                :func:`read_l1c_window` (then `green` and `nir` are taken from it)
    :param green, nir: TOA reflectance of B03 and B08 (y, x) for the water mask
    :param gamma_water, gamma_land: gamma of the water and of the land
    :param white_water, white_land: percentile of the white point (common to the three channels)
    :param dark: percentile of the dark value of each channel over the water
    :param min_range: minimum of the white point of the water above the dark value (reflectance)
    :return: array (y, x, 3) in [0, 1], white where there is no data
    """
    if isinstance(rgb, xr.DataArray):
        da = rgb
        bands = da.attrs.get('rgb_bands', 'B04,B03,B02').split(',')
        green, nir = da.sel(band='B03').values, da.sel(band=NIR_BAND).values
        rgb = np.stack([da.sel(band=b).values for b in bands], -1)
    water = water_mask(green, nir)
    if water.sum() < 100:                    # no water: one stretch for the whole image
        water = np.ones_like(water)
    x = rgb - np.array([np.nanpercentile(rgb[..., k][water], dark) for k in range(3)])
    img = np.ones_like(x)
    for m, wp, g, floor in ((water, white_water, gamma_water, min_range), (~water, white_land, gamma_land, 0.)):
        if m.sum() < 100:
            continue
        w = max(np.nanpercentile(x[m], wp), floor)
        img[m] = np.clip(x[m] / w, 0, 1) ** g
    return np.where(np.isfinite(img), img, 1.)


def stretch_rrs(rrs, water=None, gamma=0.7, white=99.9, min_white=0.008, masked=0.85):
    """
    Contrast of a true-colour image of Rrs: white point common to the three channels (percentile of the
    water pixels, not below `min_white` sr-1), no dark value (the atmosphere and the sunglint are already
    removed), gamma; the pixels other than valid water in grey.

    :param rrs: array (y, x, 3) of Rrs, or a DataArray of :func:`read_rrs_window`
    :param water: boolean array (y, x) of the valid water pixels (default: the ``water`` coordinate)
    :param masked: grey level of the other pixels
    :return: array (y, x, 3) in [0, 1]
    """
    if isinstance(rrs, xr.DataArray):
        if water is None and 'water' in rrs.coords:
            water = rrs.coords['water'].values
        rrs = rrs.transpose('y', 'x', 'wl').values
    ok = np.isfinite(rrs).all(-1)
    if water is not None:
        ok &= np.asarray(water, bool)
    w = max(np.nanpercentile(rrs[ok], white), min_white) if ok.sum() > 100 else min_white
    img = np.clip(np.nan_to_num(rrs) / w, 0, 1) ** gamma
    img[~ok] = masked
    return img


# ----------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------

@dataclass
class QuickLook:
    """One panel of a catalogue: a title and a window of :func:`read_l1c_window` or :func:`read_rrs_window`."""
    title: str
    data: xr.DataArray
    stretch: dict = field(default_factory=dict)       #: options of stretch_toa / stretch_rrs
    marker: bool = True                               #: circle at the centre (lon, lat of the window)


def _image(data, **stretch):
    if 'wl' in data.dims:                             # Rrs window
        return stretch_rrs(data, **stretch)
    return stretch_toa(data, **stretch)


def _halo(width=2):
    from matplotlib import patheffects
    return [patheffects.withStroke(linewidth=width, foreground='k', alpha=0.7)]


def plot_quicklook(ax, data, title='', stretch=None, marker=True, fontsize=9, label=True):
    """
    Quicklook of a window on matplotlib axes (map coordinates of the window, in m).

    :param data: DataArray of :func:`read_l1c_window` (TOA) or :func:`read_rrs_window` (Rrs)
    :param title: written in the top left corner
    :param stretch: options of :func:`stretch_toa` or :func:`stretch_rrs`
    :param marker: red circle at the centre point (lon, lat of the window)
    :param label: platform, date and composite in the bottom right corner
    :return: the axes
    """
    import pyproj

    img = _image(data, **(stretch or {}))
    x, y = data.x.values, data.y.values
    dx, dy = abs(x[1] - x[0]), abs(y[1] - y[0])
    ext = (x.min() - dx / 2, x.max() + dx / 2, y.min() - dy / 2, y.max() + dy / 2)
    ax.imshow(img, extent=ext, interpolation='none')
    if marker and 'lon' in data.attrs:
        crs = pyproj.CRS.from_wkt(data.attrs['crs'])
        px, py = pyproj.Transformer.from_crs(4326, crs, always_xy=True).transform(data.attrs['lon'],
                                                                                   data.attrs['lat'])
        ax.plot(px, py, marker='o', ms=fontsize * 0.8, mfc='none', mec='#ff3b30', mew=1.2)
    if title:
        ax.annotate(title, (0.03, 0.97), xycoords='axes fraction', va='top', color='w', fontsize=fontsize,
                    weight='bold', path_effects=_halo())
    if label:
        kind = {'rgb': 'RGB', 'regb': 'ReGB', 'rrs': 'Rrs'}.get(data.attrs.get('composite', ''),
                                                                 data.attrs.get('composite', ''))
        ax.annotate(f"{data.attrs.get('platform', '')} {data.attrs.get('date', '')} {kind}".strip(),
                    (0.97, 0.03), xycoords='axes fraction', ha='right', color='w', fontsize=fontsize - 1,
                    path_effects=_halo())
    ax.set(xlim=ext[:2], ylim=ext[2:])
    ax.set_axis_off()
    return ax


def scale_bar(ax, length=1000., label=None, fontsize=6):
    """Scale bar of `length` m in the bottom left corner of map axes."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    bx, by = x0 + 0.06 * (x1 - x0), y0 + 0.08 * (y1 - y0)
    ax.plot([bx, bx + length], [by, by], c='w', lw=2, solid_capstyle='butt', path_effects=_halo(3))
    ax.annotate(label or (f'{length / 1000:g} km' if length >= 1000 else f'{length:g} m'),
                (bx + length / 2, by), xytext=(0, 3), textcoords='offset points', ha='center', color='w',
                fontsize=fontsize, path_effects=_halo())


def catalogue(items, out=None, ncol=5, width=7.2, scalebar=1000., dpi=300, quality=90, fontsize=6):
    """
    Catalogue of sites: grid of quicklooks, one panel per item, with a scale bar on the first panel.

    :param items: list of :class:`QuickLook` (or of ``(title, data)``)
    :param out: output file (``.jpg``, ``.png``, ``.pdf``...), or None
    :param ncol: number of columns
    :param width: width of the figure (inches; 7.2 for a page of a journal)
    :param scalebar: length of the scale bar (m), or None
    :return: the matplotlib figure
    """
    import matplotlib.pyplot as plt

    items = [it if isinstance(it, QuickLook) else QuickLook(*it) for it in items]
    nrow = int(np.ceil(len(items) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(width, width * nrow / ncol), squeeze=False)
    for ax in axs.flat:
        ax.set_axis_off()
    for ax, it in zip(axs.flat, items):
        plot_quicklook(ax, it.data, it.title.replace('_', ' '), it.stretch, it.marker, fontsize=fontsize)
    if scalebar and items:
        scale_bar(axs.flat[0], scalebar, fontsize=fontsize - 1)
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.995, 0.02, 0.02)
    if out:
        kw = {'pil_kwargs': {'quality': quality}} if str(out).lower().endswith(('.jpg', '.jpeg')) else {}
        fig.savefig(out, dpi=dpi, **kw)
    return fig
