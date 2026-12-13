# Quicklooks and catalogues of sites

{mod}`grstbx.quicklook` makes the images of sites at 10 m used to present study areas, in situ stations or
events (blooms, plumes) in reports and articles, from Sentinel-2 Level-1C images read in place:

- {func}`~grstbx.quicklook.read_l1c_window` reads only the window of the bands around a point, from a local
  `.SAFE` folder (tree of the batches) or from the S3 interface of the Copernicus Data Space Ecosystem
  (`s3://eodata/...`, keys of {func}`~grstbx.download.cdse_storage_options`), on a grid of 10 m aligned on the
  pixels of the tile; the bands at 20 m are resampled;
- two composites ({data}`~grstbx.quicklook.COMPOSITES`): **RGB** (B04, B03, B02, true colour) and **ReGB**
  (B05, B03, B02, red edge), where the high reflectance of phytoplankton blooms at 705 nm comes out in red;
- {func}`~grstbx.quicklook.stretch_toa` sets the contrast of the TOA images: a dark value of each band over
  the water is removed (first-order removal of the path radiance), and the water and the land (NDWI of B03 and
  B08) are stretched separately, with a white point common to the three channels and a gamma; the white point
  of the water is not taken below `min_range` above the dark value, so that the noise of clear waters is not
  stretched;
- {func}`~grstbx.quicklook.read_rrs_window` and {func}`~grstbx.quicklook.stretch_rrs` give the same area in
  the remote sensing reflectance of a GRS L2A product (NetCDF or Zarr), with the pixels other than valid water
  in grey: the comparison of the TOA and Rrs images shows the removal of the atmosphere and of the sunglint;
- {func}`~grstbx.quicklook.catalogue` draws a grid of quicklooks, one panel per site, with the site marked,
  the platform and date of each image and a scale bar, written as JPEG, PNG or PDF;
  {func}`~grstbx.quicklook.read_l1c_windows` reads the windows of many sites in processes.

```python
from grstbx import quicklook as ql

win = ql.read_l1c_window('/data/L1C/31TFJ/2021/08/22/S2B_MSIL1C_20210822T102559_..._T31TFJ_....SAFE',
                         5.097, 43.442, size=20000, composite='regb')
windows = ql.read_l1c_windows([(safe, lon, lat) for safe, lon, lat in sites], workers=4, size=5000)
fig = ql.catalogue([ql.QuickLook(name, w) for name, w in zip(names, windows)], 'catalogue.jpg', ncol=5)
```

The colours are stretched image by image: they show the structures of each site but are not comparable from
one panel to the other. Reads from CDSE take a few seconds to a minute per window depending on the load of the
service, which answers `429 Too Many Requests` when too many windows are read at once (keep `workers` around
4; the requests are retried). The windows are read in processes rather than threads: GDAL reads of JPEG2000
files over S3 from several threads returned windows of zeros.

The first notebook makes the RGB, ReGB and Rrs quicklooks of a site from a local image and shows the options
of the contrast; the second one makes the catalogue of AERONET-OC stations of the GRS validation from images
read on CDSE, before and after GRS. They are rendered with the outputs of a run in November 2026.

```{toctree}
:maxdepth: 1

quicklooks/site_rgb_regb
quicklooks/stations_catalogue
```
