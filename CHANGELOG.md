# Changelog

All notable changes of grstbx. The format follows [Keep a Changelog](https://keepachangelog.com) and
the versions follow [Semantic Versioning](https://semver.org); each version is published on
[PyPI](https://pypi.org/project/grstbx/) from the git tag `vX.Y.Z`.

## [Unreleased]

### Added

- `grstbx.web.export_web` and the command `grstbx-export-web`: files of a static web page of the water
  quality of sites (lake portal, no server): `manifest.json` (format version, parameters and units, criteria),
  `sites.geojson`, and per site `series.json` (time series by column: no data, cloud, clear, valid water,
  vegetation-like share, parameter statistics, and two flags per date, `full_view` and `plants`),
  `statistics.csv`, and PNG maps of a parameter in lon/lat on the full-view dates, with their bounds.
- `area_statistics`: share of the valid water in classes of a class layer (`classes`, column
  `<name>_share`), such as the vegetation-like optical water types of the L2B products
  (`grstbx.area.VEGETATION_LIKE`: 5b and 11 of `owt_index_Ta2025`), and the statistics of the parameters
  without those pixels (`exclude_classes`); command options `--vegetation-share` and `--exclude-vegetation`.
  At Lake Waima, these types are 44-80 % of the valid water of the open lake after the rains since 2024, and
  the Chl-a of the water without them rises much less than the Chl-a of all of it.
- `read_areas` takes the names of the areas from an `area` column when there is no `name` column (a table
  returned by `read_areas` keeps its names).
- `grstbx.area.area_statistics` and the command `grstbx-area-statistics`: statistics of the L2A / L2B products
  within areas (lakes, bays...), date by date, from the `flags` and `mask` of the products: shares of the area
  without data (`nodata` flag, or no viewing angle in an L2A product, e.g. outside the swath of a partial copy),
  under clouds and cloud shadows (OmniCloudMask flags) and seen clear, valid water (share and km²), and the
  median, quartiles, mean and count of the parameters (L2B) or Rrs bands (L2A) over that water. The tile cloud
  cover says little about a small lake: `nodata == 0` and `cloud == 0` select the dates that see the whole
  area. Lake Waima box (279 km²), 28PEV, November-December 2026: 3.3-3.9 km² of valid water on the six clear
  dates; on 2026-11-19 the box is 35 % cloudy for a tile cloud cover of 6.8 %, on 2026-11-16 44 % for 57 %.
- `grstbx.quicklook`: quicklooks of sites at 10 m from Sentinel-2 Level-1C windows read in place (local `.SAFE`
  or CDSE `s3://eodata`), RGB (B04, B03, B02) and red-edge ReGB (B05, B03, B02) composites with a contrast
  separating water and land, true-colour images of the GRS Rrs, and catalogues of sites (grid of quicklooks,
  `catalogue`); windows of many sites read in processes (`read_l1c_windows`).
- Documentation: section "Images and catalogues of sites" with two notebooks (RGB, ReGB and Rrs of a site;
  catalogue of AERONET-OC stations from CDSE).
- `grstbx.validation_algo` and the command `grstbx-validation-algo`: validation of the GRSl2bgen algorithms alone,
  without atmospheric correction: in situ Rrs of the validation database (e.g. `telquel`) convolved with the MSI
  bands, processed by the GRSl2bgen chain as a one-line image (OWT, SPM, Chl-a, CDOM, transparency with the sun
  zenith angle at the time of the radiometry) and paired with the in situ values of the same event; quality
  criteria, long table and statistics as in `validation_l2b` (adds Kd490).
- `grstbx.validation_l2b` and the command `grstbx-validation-l2b`: validation of the GRSl2bgen L2B
  water-quality products on whole tiles with the in situ samples of the validation database (REPHY, MOLIT, SRN,
  ARCHYD...; REPHY local times converted to UTC, surface samples): for each image and station with a sample
  within a lag, medians of every L2B variable in a box at the station, optical water types, suspect L2B flags and
  the L2A Rrs; quality criteria kept as columns (`quality`), long table by variable and algorithm with the in
  situ quality flags (`long_table`), statistics (`metrics_table`).

### Changed

- `Batch(images_per_process=...)`: long-lived child processes in `Batch.run` (with `isolate`), each processing up to
  `images_per_process` images one after the other before a new one takes its place (default 1: one process per
  image, as before). GRS, GRSl2bgen and torch are imported once per process and the OmniCloudMask models kept from
  one image to the next, instead of once per image (about 100 s per image with GRS 3.1). Each process still has one
  image at a time: a crash fails that image only, the next ones go to a new process.
- Child processes of `Batch` run with `python -P`, with the import path of the batch in the same order: the working
  folder is no longer put first on their import path by `python -m`, where a checkout (e.g. of grstbx or GRS)
  shadowed the packages pinned on `PYTHONPATH`.
- Processes of `validation.process_subsets` run with `PYTHONSAFEPATH=1` (as `python -P`, Python >= 3.11, ignored
  before), for the same reason; with the interpreter of the caller, `PYTHONPATH` is followed by its import path, in
  the same order; with another interpreter (`python=`), `PYTHONPATH` is left as it is.
- `validation.extract_l2a`: products read in processes, only the window of the station read (same statistics).
- `download.cdse_storage_options`: adaptive retries of the requests (429 Too Many Requests of CDSE).

### Fixed

- `select_products`: no `TypeError` when the `version` of the products is missing (None, e.g. a table built from
  another source); a missing version counts as a release. The docstring now says that a release is preferred to
  a `dev` version only for the same processing time, as the sort does.
- `SelectFiles.list_file_path`: `cc_max=0` selects the images without cloud (it disabled the filter), the limit
  is inclusive and the images without cloud coverage are kept, as in `search_stac` and `select_products` (it
  was strict and dropped them).
- `download.search`: the requests to the CDSE catalogue are retried (5 attempts, backoff from 2 s doubled each
  time, `Retry-After` followed) on a rate limit (429), a server error (5xx), a network error or a timeout; a
  failure lost the whole search.
- `grstbx.download.search`: of the products of one acquisition and tile, the one kept by default
  (`last_processing=True`) is now the complete copy, then the latest baseline, then the latest processing
  (`keep_one_copy`), instead of the latest processing alone. Some acquisitions have a partial copy, covering only
  an edge of the tile, processed after the complete one: for 28PEV on 2026-11-24, the search returned the partial
  copy (T130643, 0.16 deg² of footprint), which misses Lake Waima, instead of the full one (T115222, 0.98 deg²).
  The footprints are compared within `area` when the search is by area.
- `grstbx.app.select_products` (viewers, `open_products`): of the processed products of one acquisition, tile
  and level, the one kept by default is now the complete copy, then the latest processing, instead of the latest
  processing alone, which was again the partial copy of 28PEV on 2026-11-24. The products of a partial copy
  have the grid of the whole tile and no no-data flag: the coverage (`product_coverage`) is the share of the tile
  where the viewing angles of the L2A product are defined (0.98 against 0.16), read on a coarse level of the Zarr
  pyramid, and for an L2B product that of its L2A product (`derived_from` link of its STAC Item). It is read
  only when an acquisition has several products.

### Documentation

- Notebook of the validation of the L2B products of the tile 30TWT with REPHY and MOLIT
  (`tutorials/validation/grstbx_l2b_30TWT_rephy_molit.ipynb`): quality criteria, statistics by algorithm, dataset,
  station and optical water type, effect of the time lag, time series at a station; script
  `l2b_matchups_for_dashboard.py` that trims the matchup table for the dashboard of the L2B matchups and checks
  that the default criteria keep the same matchups.
- Online dashboard of the GRS 3.1.1 Sentinel-2 matchups with AERONET-OC and HYPERNETS
  (`validation_dashboard/` at the root of the documentation site, linked from the validation pages): static page
  that runs in the browser on the trimmed matchup tables (gzip-compressed CSV, 0.7 MB): quality criteria, scatter
  plots and statistics by band and station, relative residuals, MdSA heat map, spectral angle and Euclidean
  distance (overall, by station, per year), seasonal cycle of the errors and of their drivers (sun zenith, in situ
  Rrs(560), AOT); the address keeps the chosen view. `matchups_for_dashboard.py --gzip` writes its data
  reproducibly. The scatter plots colour the points by a parameter of the matchups (station, platform, level,
  aerosol model, year, time lag, AOT, sunglint, sun zenith, valid fraction, CV) with a chosen colormap and
  opacity, and draw the regression line also where it leaves the plot; the page recomputes only what a change
  affects and draws the charts as they scroll into view, and fits a phone screen.
- CNES TREX datalake batch notebooks, safer long batches: assumerole tried 4 times with a growing delay (120 s
  timeout per attempt instead of 900 s); first login of each SLURM array task delayed by 0-60 s (no burst of
  logins when the tasks start together); a failed renewal of the credentials no longer stops the task (images
  still to download recorded as `not started`, left to a next run, summary saved); Kerberos ticket checked at the
  start of each task (`klist -s`) and its validity printed with the `sbatch` command; L1C listed month by month
  (`{month}` in `l1c_layout`) instead of the whole year; adaptive retries of the datalake requests.

## [2.9.1] - 2026-11-20

Fix of the CAMS surface pressure of the AERONET-OC validation tutorial and update of the CNES TREX batch notebooks.

### Fixed

- `fill_cams_surface_pressure.py` (AERONET-OC validation tutorial): the months whose CAMS files have the surface
  pressure for part of their times only (2016-06: from 2016-06-21 09:00) keep the delivered values and get the
  missing times derived (`--months 2016-06`); GRS stopped on the subsets of 2016-06-01..21 ("no valid value to
  compute the transmittance", 19 subsets).

### Documentation

- CNES TREX datalake batch notebooks: several images at a time (`GRS_WORKERS`, default 2 for GRS 3.x, 1 for
  GRS 2.2), each staging its L1C in a thread and processed in a child process of `Batch.process`, SLURM tasks
  sized with it; settings in one cell (tiles, dates, OT account, role, SLURM account, environment); records of the
  runs kept out of the product folders; login errors explained.

## [2.9.0] - 2026-11-18

Performance: each image of a batch processed in its own child process (memory given back after each image,
killed images recorded as failures, `Batch.run(workers=N)`); subset datacube read once and flag statistics counted
chunk by chunk (less memory); in situ files of the validation read once per process; several subsets per GRS
process in the validation (half the CPU per subset).

### Changed

- `batch.Batch`: each image is processed in its own child process (`isolate=True`, default; started with
  `python -m grstbx.batch`): all the memory of the image is given back to the system when it ends, so that the
  memory does not grow along a long batch, and an image whose process is killed (e.g. by the system when it runs
  out of memory) is recorded as `L2A failed` / `L2B failed` with its exit code, its partial outputs removed, and
  the batch goes on. `Batch.run(plan, workers=N)`: N images at a time. A subclass of `Batch` defined in a notebook
  is sent to the children as `Batch`. `isolate=False`: in the process of the batch, as before.
- `L2grs.get_l2a_datacube(subset=...)`: the flag statistics computed first, the images with too many nodata pixels
  dropped without being read, the others read once into the datacube, without an intermediate copy of each subset
  (`load=False`: lazy datacube). 3 dates over 60 km of a tile 31TEJ (cube of 1.6 GB): peak memory 4.1-4.3 ->
  3.2-3.6 GB.
- Flag statistics (`L2grs.get_flag_stats`, `get_l2a_datacube`): bits counted chunk by chunk and the counts added,
  instead of loading the full bitmask of each image: 3 full tiles, peak memory 0.59 -> 0.31 GB.
- In situ data of the validation (`validation.read_aeronet_oc`, `read_hypernets`): only the variables used are read
  (the 10 text variables of the harmonised AERONET-OC file took about 50 s to decode at each opening), once per
  process and file version, and the stations taken from memory: about 1 min for the first station, 0.1-0.2 s for
  the next ones, instead of about 1 min for each station of a matchup table.
- `validation.process_subsets(..., images_per_process=20)`: several subsets processed by each GRS process
  (`grstbx-validation grs-batch`), grs imported once per process instead of once per subset, the memory released
  at the end of each process; the images left by a process that died run again one per process, so that a crash
  only fails its image (as `process_subset.py --batch` of the GRS validation). `grstbx-validation grs
  --images-per-process`. 6 HYPERNETS subsets, 1 worker: CPU 169 -> 82 s per subset.

## [2.8.0] - 2026-11-17

Validation of the GRS L2A remote sensing reflectance with AERONET-OC and HYPERNETS on Sentinel-2 subsets of 5 km
around the stations (`grstbx.validation`, command `grstbx-validation`), with the aerosol model of GRS and a
dashboard of the matchups; products decoded in float32 instead of float64 (half the memory) and faster import;
documentation reorganised by topic, with an HPC section (CNES TREX) and the validation tutorials.

### Added

- `grstbx.validation` and the command `grstbx-validation`: validation of the GRS L2A Rrs with AERONET-OC on the
  Sentinel-2 L1C subsets of 5 km x 5 km around the AERONET-OC stations (static STAC catalogue of the bucket
  `aeronet-oc`, made by `aeronet_oc_s2_subsets.py` of the AERONET-OC tutorial): subsets of the catalogue
  (`read_items`), GRS on the subsets, one process per image, L2A products with their STAC Item in the tree of the
  bucket (`process_subsets`, `grstbx-validation grs`), statistics of the water pixels of a ring (or box) around the
  station without the platform (`extract_window`, `extract_l2a`), AERONET-OC measurements of the in situ validation
  database with the three normalisations (`read_aeronet_oc`), matchup table, one row per image and band, nearest
  Level 2.0 measurement first and nearest band within 15 nm (`matchup_table`, `grstbx-validation matchups`), quality
  criteria kept as columns (`quality`: lag, valid fraction, CV(560), level, AOT, sunglint) and statistics by group
  (`metrics_table`).
- `grstbx.validation_app`: dashboard of the matchups (panel, holoviews, bokeh), in a notebook
  (`validation.dashboard(table)`) or as a web application (`grstbx-validation dashboard <tables> --show`, several
  tables to compare GRS versions): criteria and selections changed interactively, map of the stations, scatter
  plots per band or all bands (1:1 and regression lines, statistics, hover), statistics by band, station and both
  with a heat map, distributions of the residuals, spectra of a matchup with the quicklooks of the L2A product,
  residuals in time and against their drivers (AOT, sunglint, geometry, wind, lag, homogeneity), download of the
  selected matchups.
- `matchup_metrics`: MAE, MedAPE and the log-space RMSE, bias and MAE (`rmse_log`, `bias_log`, `mae_log`), as in
  satmatchup and the ACIX intercomparisons.
- Aerosol model of GRS in the matchup table (`aerosol_model`: the OPAC model selected by GRS, or the mixture of the
  LUT models `'0.90 WASO_rh0 + 0.10 MACL_rh70'`; `aerosol_combination`: the weights, JSON), read from the attributes
  of the L2A products (`validation.aerosol_model`; `validation.add_aerosol_model` for the tables made before), and in
  the dashboard: colour of the scatter plots, selection, statistics and residuals by aerosol model and band.
- Dashboard of the matchups: square scatter plots (frame of the same size in all the panels whatever the axis
  labels, legend or colour bar) in a tight grid (axis labels on the outer panels, one legend or one colour bar per
  row, shared toolbar, colours of the categories and colour scale the same in all the panels), colormap and opacity
  of the points chosen in the sidebar, same range on both axes kept by the box zoom; web style after the Bokeh
  demos, with an earth palette (gold, cream, brick red, sage, olive): warm page, plots on a cream background with
  faint grid lines, serif titles, terracotta widgets, gold download button.
- Validation with HYPERNETS (WATERHYPERNET): `validation.read_hypernets` reads the HYPERNETS measurements of the in
  situ validation database (QC-approved, `qc_flag == 0`), convolved with the spectral response functions of the
  Sentinel-2 bands (`band_srf`, `convolve_srf`; SRF of the GRSdriver L1C products), optionally normalised to nadir
  viewing (`Rrs_nadir_<wl>`), in the format of `read_aeronet_oc`; `matchup_table(..., reader=...)` takes any such
  in situ reader (default: AERONET-OC), its normalisations giving the columns `Rrs_insitu_<norm>`;
  `quality(..., levels=None)` keeps all the in situ levels; the dashboard takes the in situ choices and the network
  name (`dashboard(table, insitu={...}, network='HYPERNETS')`), its levels from the table. Tutorial "L2A validation:
  remote-sensing reflectance against HYPERNETS" redone with this chain: GRS 3.1.1 on Sentinel-2 subsets of 5 km
  centred on the BEFR and MAFR stations instead of the datacube of the full tiles.
- `validation.run_grs`: an image on which GRS stops with `ValueError: zero-size array to reduction operation fmin
  which has no identity` (no clear water pixel: all cloudy or outside the swath) gets the marker
  `<name>_no_water.txt` (status `no_water`, not run again) instead of an `.err` file (status `failed`), as in the
  TREX batch notebook.
- Documentation: the tutorials grouped by topic, from the exploration of the products to the research (Getting
  started: explore the products; Data and processing; Validation; Research and case studies), and a section HPC
  with the CNES TREX notebooks (batch L1C → L2A → L2B from the datalake with GRS 2.2 and 3.x, export to Google
  Drive; SLURM job arrays flagged by `GRS_BATCH_JOB` / `EXPORT_BATCH_JOB`, as JupyterHub of TREX also runs in a
  SLURM job).

### Changed

- Products decoded in float32 instead of float64: the GRS products store their reflectances, AOT, sunglint and
  angles as int16 with a float64 `scale_factor`, which xarray decoded to float64. `driver.to_float32` casts them
  lazily, keeping their encoding (the exports still write int16); applied by default by `open_zarr_image`, `L2grs`
  (L2A and L2B, NetCDF and Zarr), `open_hgrs_l2a`, the dashboard and `validation.extract_l2a` (`float32=False`:
  float64 as before). Same values to 1e-7 relative, half the memory: on a full Sentinel-2 tile at 20 m, peak memory
  5.5 -> 3.3 GB for the Rrs of an L2A Zarr product, 9.1 -> 6.3 GB for an L2B NetCDF product; about 15 % less CPU.
- `import grstbx` in about 1 s instead of 2.5 s: rioxarray (with rasterio and dask.array) is imported on the first
  use of the `.rio` accessor (lazy accessor of `grstbx._rio`, replaced by the one of rioxarray), and dask and
  `rasterio.features` inside the functions that use them; faster command lines and batch processes.

### Fixed

- Dashboard of the matchups with pandas >= 3: the text columns (station, level, aerosol model...) have the `str`
  dtype instead of `object`, and were taken for numbers when colouring the points (`ValueError: could not convert
  string to float`); categories now detected from a non-numeric dtype.
- Dashboard of the matchups: the axes of the views are not linked any more (the in situ Rrs `x` of the scatter
  plots took the range of the easting `x` of the map, and the ranges were not refreshed when the in situ
  normalisation changed); the scatter plot of all the bands keeps its square size instead of the page width.
- Notebooks of the AERONET-OC validation in the documentation (`docs/source/tutorials/aeronet_oc_validation/`): the
  dataset of subsets (`aeronet_oc_s2_l1c_subsets.ipynb`, script `aeronet_oc_s2_subsets.py`, with
  `fill_cams_surface_pressure.py`) and the validation with the dashboard (`grs_aeronet_oc_validation.ipynb`).
- Repository: the working folder `notebook/` is no longer tracked (ignored); the notebooks published are those of
  the documentation, `docs/source/`.

## [2.7.0] - 2026-11-16

Products in an S3 bucket (local bucket served by `grstbx-s3-bucket`, batches reading and writing buckets, static
STAC catalogue), download of Sentinel-2 images from the Copernicus Data Space Ecosystem, *Open the area only* over
several tiles and UTM zones with the Zarr pyramids, time series of polygons, and export of the images of an area
to Google Drive.

### Added

- Documentation: tutorial *Export*, with the notebooks exporting the images of an area (point and box, bounding
  box or vector file) between two dates, for the levels L1C, L2A and L2B, tile by tile, to a Google Drive folder
  with rclone: NetCDF (L2A with the GRS writers, L2B with its packing) or zipped Zarr stores, L1C as a zip of
  GeoTIFFs with their metadata, and a manifest of the exports. One notebook for the local bucket `grstbx-s3`, one
  for the TREX datalake of CNES (example: Lake Balaton, six tiles over two UTM zones; SLURM job array per year,
  upload from a login node through the proxy).

- `grstbx-s3-bucket` command (`grstbx.bucket`): serves the local S3 bucket of the products with `rclone serve s3`,
  read-only or writable (`--write`), with options for the folders linked (`<prefix>=<folder>`), the bucket name, the
  root folder, the address and the AWS profile. It runs the script `s3_bucket.sh`, now shipped with the package
  (`grstbx/data`, path given by `grstbx-s3-bucket --script`) instead of the tutorial folder; its default layout
  also links the Level-1C images (`sentinel-2/l1c`).
- `batch.l2b_to_zarr`: conversion of an L2B NetCDF product into the Zarr pyramid of GRSl2bgen (its writer, with
  the packing of the NetCDF variables, so that the values are the same), in a product folder next to the file with
  its STAC Item and quick look.
- *Open the area only* and `open_products(area=...)` use the pyramids of the Zarr products: one level of the area per
  level of the pyramids, made of the same level of the tiles, all lazy, so that only the window displayed is read and
  large areas over several tiles open (9050 x 4711 pixels at 20 m over 31TFJ and 31TGJ, displayed at 160 m in about
  5 s); the tiles of the other UTM zone reprojected block by block when displayed. At most 65536 pixels per side
  (4096 for products without pyramid).
- Viewers: the time series of the pixels (points drawn and pixel under the mouse) read their dates in threads,
  `Multiscale.timeseries_workers` (8) at a time: 3 to 4 times faster from the S3 bucket (0.7 s instead of 2.5 s for
  40 L2B dates). They stay at full resolution: the chunks of the coarser levels of the pyramids have the same number
  of pixels as those of level 0, so that reading a pixel from them is not faster (1.3 to 2.4 times slower for L2A).
- Viewers: the map opens on the valid pixels of the first image (their box, from the coarsest level), or on
  their densest part when they are sparse (`Multiscale.valid_bounds`, less than 5 % of their box): a land tile
  with only a few rivers and lakes (e.g. 28PEV) no longer opens looking empty; the whole image if it has no
  valid pixel.
- Viewers: the images whose pyramid is still larger than `min_size` at its coarsest level (e.g. an area over many
  tiles) get coarser levels computed from it (2x2 mean), so that a zoomed-out map displays about the size of the
  screen (762 x 801 pixels instead of 3048 x 3204 for an area of 1000 km).
- Viewers: the spectra (L2A) or time series (L2B) of the points and under the mouse in a panel on the right of the map,
  with a fixed size so that their updates at each move of the mouse no longer make the page scroll; the time series of
  the polygons below the map and the panel (`visu(side=False)`: plot below the map); the empty time series show the
  period of the images.
- Dashboard: the search map starts on metropolitan France (`--search-area`, `create_app(search_area=...)`, `world` for
  the whole world); start page with the search map first and the full help folded (*How to use the viewer*); map of
  820 x 620 pixels by default, so that the map and its panel fit next to the sidebar.
- Viewers: *Minimum valid pixels (%)* next to *Time series of the polygons* sets the share of valid pixels below
  which a date is left out (10 % by default, `polygon_min_valid`); the plot of the last series is updated without
  reading the dates again.
- `grstbx.download`: search of the Sentinel-2 images (L1C or L2A) in the catalogue of the Copernicus Data Space
  Ecosystem by tile or by area, period and cloud cover, the last processing of each acquisition kept (`search`), and
  download from its S3 interface into the tree of the batches, several images at a time, each written to
  `<image>.SAFE.part` and renamed at the end so that a download can be resumed (`download`, `on_disk`); keys from
  `~/.s3cfg`, an AWS profile or the environment (`cdse_storage_options`); `s3cmd sync` commands (`s3cmd_commands`).
- Documentation: tutorial *Download of Sentinel-2 images*, with the notebooks of the download by tile or area and
  from a list of sites (rewritten on `grstbx.download`).
- Dashboard and `open_products(area=...)`: *Open the area only* opens the area of a STAC search alone, one image
  per acquisition, the products of its tiles clipped to the bounding box of the area and combined on one grid
  (UTM zone of most products, the other zone reprojected), so that an area across several tiles or UTM zones opens
  as one time series. A pin opens 5 km around it; at most 4096 pixels per side.
- Dashboard: empty search map (*Area of the STAC search*) to draw the area of the STAC search before opening
  products, with pins (Point Draw), polygons (Polygon Draw) and lasso shapes (Freehand Draw); *Search map* in
  the *STAC search* card searches the products intersecting the shapes. `grstbx.app.SearchMap`.
- STAC: the PNG quicklooks written by GRS next to an L2A product (`<name>_ql_l1c_rgb.png`, `_ql_l2a_rgb.png`,
  `_ql_sunglint.png`) are assets of its Item, the L2A RGB with the `thumbnail` role.
- Viewers: *Time series of the polygons* plots the median and quartiles of the selected parameter or band over the
  polygons drawn on the map, date by date with a progress bar, without freezing the page, and can be stopped; a
  large polygon is read at a coarser level of the pyramid. `polygon_timeseries` gives the table, from
  `Multiscale.polygon_statistics`.
- `grstbx.batch` on buckets: the inputs and the roots of the outputs of the batches can be bucket URLs
  (`s3://`, through fsspec, credentials from the environment or `storage_options`). `list_images`,
  `list_l2a_products`, the completeness checks, the profiles and the summary read and write the bucket;
  `Batch` downloads the inputs of each image to `work_dir`, runs GRS and GRSl2bgen there, uploads the
  product folders (chunks, then Zarr metadata, then STAC Item, so that an interrupted upload leaves an
  incomplete product) and removes the local copies. `download`, `upload`, `exists`, `is_url`.
- `Batch(l2a_stac=True)` and `write_l2a_item`: STAC Item of each L2A product computed, next to it, as for the
  L2B products; the `derived_from` link of an L2B Item written to a bucket points to the URL of its L2A
  product.
- `build_catalog` builds the catalogue from the STAC Items of the products in a bucket (`bucket_items`), given
  bucket URLs instead of local folders, and writes it to a local folder or to the bucket.
- Documentation: section *Inputs and outputs in an S3 bucket* of the batch tutorial, with the STAC catalogue
  of the products; the four batch notebooks take bucket URLs (`work_dir`, `storage_options`), and the L1C to
  L2B and GRSl2bgen notebooks end with the catalogue of the products (`catalog_dir`). `s3_bucket.sh`:
  `WRITE=1` serves a writable bucket.

### Fixed

- `export_l2a` (and `crop_and_export`) failed with GRS 3.1 ("'L2aExporter' object has no attribute 'prod'"):
  the exporter has no Level-1 product, hence no L1C quick look.
- `Batch.commands`: `--pyramid` is passed to `GRSl2bgen` for a Zarr L2B pyramid (`l2b_ext='.zarr'`,
  `pyramid=True`); the command lines wrote single-resolution stores.
- Batch processing: the images without water of GRS 3.1.1 (it stops early and writes the marker file
  `<name>_no_water.txt` instead of the L2A product) were reported as `L2A failed` (or `L2B failed` without
  `l2a_stac`) and processed again at each run. `run_grs` now returns `'no_water'`, the image gets the status
  `no_water` with no L2B step, the marker is uploaded with products in a bucket, and the plans have a
  `no_water` column: the image is not run again unless `overwrite_l2a` (`batch.no_water_marker`).
- Batch notebook: the L2B quick look opens level `0` of the Zarr pyramids (`pyramid=True`), whose root holds no
  variable (the maps of the L2B parameters were left out); the optical water type shown is `owt_index_Ta2025`
  (Tarasenko et al., 2025, with the Optical Bloom Types of Gernez et al., 2023).
- `grstbx-viewer`: the Zarr pyramids of GRS (`multiscales` attribute as a list, levels by `group` and `scale`) open
  again ("'list' object has no attribute 'get'"); only those of GRSl2bgen (a dict, levels by `asset`) were read.
- *Open the area only*: the incomplete products (Zarr store without coordinates) are left out of the area with a
  warning, instead of failing.
- `select_products`: the last processing of an acquisition is kept per level; the L2A and L2B products of an
  image were taken for two processings of the same product, and one of the two levels was dropped without
  notice.
- `grstbx-viewer`: a STAC search that returns L2A and L2B products, e.g. over the polygon of the map without
  collection, asks for the *Level to open* of the time series, instead of failing. A failed opening keeps the
  viewer already open, with its polygons and points, instead of going back to the home page.

### Added

- `grstbx.stac`: static STAC catalogue of GRS L2A and GRSl2bgen L2B products, to publish them in an S3
  bucket. `build_catalog` writes the collections `grs-l2a` and `grs-l2b`: the Items of GRSl2bgen are reused,
  those of the products without Item come from their attributes, the assets are URLs in the bucket, each L2B
  Item is linked to the Item of its L2A product, and the incomplete products are left out.
- `search_items`, `SelectFiles.search_stac` and `grstbx-viewer --stac` read static STAC catalogues, by
  their `catalog.json` or `collection.json`, on disk or at a URL (`s3://`, `https://`). `catalogue` opens
  STAC Items in a bucket and `open_products` remote NetCDF files, read with h5netcdf through fsspec (new
  dependency of the `remote` extra).
- Documentation: tutorial *Products in an S3 bucket*, from the local S3 service (`s3_bucket.sh`, `rclone
  serve s3` of the product folders, nothing copied) to the search in the catalogue and the time series
  read from the bucket.
- `grstbx.batch`: batch processing, image by image, from Level-1 images to GRS L2A products (GRS 2.x
  NetCDF or 3.x Zarr) and GRSl2bgen L2B products, or from L2A to L2B products. `list_images` and
  `list_l2a_products` (with `select_versions`) list the inputs of the `<tile>/YYYY/MM/DD` trees,
  `l2a_name` and `l2b_name` name the products as the `grs` and `GRSl2bgen` command lines,
  `l2a_complete` and `l2b_complete` check them, `run_grs` and `run_grsl2bgen` process one image,
  `Profiler`, `read_profiles` and `plot_memory` profile the steps (wall and CPU times, peak memory, memory
  curve). `Batch` gathers the options of the two processors: `plan_level1` and `plan_l2a` give the state
  of the products (`l2a_done`, `l2b_done`) and the steps to run, `run` processes them, `commands` writes
  the shell commands of a plan. `grs` and `GRSl2bgen` are imported only to process the images; new
  dependency `psutil`.
- Documentation: *Batch processing* tutorial, from Sentinel-2 L1C (or Landsat Level-1) images to GRS L2A
  (GRS 3.1) and GRSl2bgen L2B products, image by image, merging the batch notebooks of the two
  processors: products already written are skipped or reused, failures logged without stopping the
  batch, a summary table, a profiling file per image (wall time, CPU time and peak memory of each step,
  memory curve) and the same batch from the command line profiled with GNU `time`. The state of the
  products of each image (`l2a_done`, `l2b_done`) decides the steps to run: GRS for the images without
  complete L2A product, GRSl2bgen for those without complete L2B product, an existing L2A product being
  reused; `overwrite_l2a` and `overwrite_l2b` recompute them.
- Documentation: batch processing from L1C to L2A with GRS alone, for GRS 2.x (NetCDF products) and GRS
  3.x (Zarr products): the batch notebook of the GRS documentation of each version, and a bash script for
  each, one `grs` process per image (images processed in parallel with `xargs -P`), skipping the complete
  products, too cloudy images and images without CAMS file, checking each product after the run (`grs`
  exits with 0 even when it fails), with a summary CSV file and a GNU `time` profile per image.
- Documentation: batch processing from L2A to L2B with GRSl2bgen alone, the batch notebook of the
  GRSl2bgen documentation, for the Zarr products of GRS 3.x and the NetCDF products of GRS 2.x.

### Changed

- Documentation: the L1C to L2A and L2B batch notebook is written for GRS 3.1.1, GRSl2bgen 1.2.0dev1 and
  GRSdriver 2.1.1 (versions printed and checked), with Zarr L2B pyramids and STAC Items of the L2A and L2B
  products by default.
- Time series of the polygons about 4 times faster on the products of a bucket (87 s to 21 s for 40 dates and 3
  polygons on the local bucket): the polygons close to each other are read in one window per date, the masks of the
  polygons are kept for the dates on the same grid, and several dates are read at the same time
  (`polygon_workers`). The Zarr pyramids open their levels from one read of the metadata of the store
  (`open_zarr_image(root=...)`), and the pixel size of a level comes from the `multiscales` attribute without
  opening it. `Multiscale.polygons_statistics`.
- Documentation: the local bucket of the tutorials is `s3://grstbx-s3`, with one prefix per sensor and level
  (`sentinel-2/l2a`, `sentinel-2/l2b`) and the catalogue in `stac/`; `s3_bucket.sh` links the folders as
  `<prefix>=<folder>`.
- Documentation: the four batch notebooks (L1C to L2A and L2B, GRS 2.x and 3.x, GRSl2bgen) use
  `grstbx.batch` instead of their own functions; the GRS and GRSl2bgen batches also write a profile per
  image, and the generated shell commands follow the plan; GRSl2bgen now runs when the L2A product exists,
  also when `grs --no_clobber` skips it with the exit code 255 (it stopped the chained commands).

## [2.6.0] - 2026-10-22

STAC Items and STAC search in the dashboard, remote products over https / s3, GRSl2bgen L2B product
folders, and the dashboard inline in Jupyter notebooks and JupyterHub sessions.

### Added

- L2B product folders of GRSl2bgen (`--product_dir`): `<name>/` holding `<name>.nc` (or `<name>.zarr`),
  its log `<name>.log` and its STAC Item `<name>.json`, in the tree `<tile>/YYYY/MM/DD/<name>/`. They
  are found by `find_products` and the file browser, and opened from their NetCDF file (`grstbx-viewer
  /data/L2B --tile 31TFJ`), instead of being taken for GRS 2 L2A folders (which hold `<name>_anc.nc`).
- STAC Items of the products: a product with an Item (`<name>/<name>.json`, or `<name>.json` next to the
  product) is described from it rather than from its name (`product_info`, `item_info`): acquisition
  time (`datetime`), tile (`grid:code`), level (`processing:level`), GRS version (`processing:software`),
  and the new columns `cloud_cover` (`eo:cloud_cover`), `crs` (`proj:code`) and `item`. Items can be
  given directly, e.g. a glob pattern `.../*/*/*/*/*.json` (`is_stac_item`: the data asset, a relative
  `href`, must exist). Plain JSON reading, no new dependency.
- Maximum cloud cover of the products with a STAC Item: `select_products(max_cloud_cover=)`,
  `open_products(max_cloud_cover=)`, *Time series* card of the dashboard, `grstbx-viewer
  --max-cloud-cover`; the products without Item are kept.
- *STAC search* card of the dashboard (`grstbx-viewer --stac <catalogue>`): catalogue (STAC API URL, or
  folder / glob pattern of local Items), collections, area (everywhere, last polygon drawn on the map,
  or bounding box), period and maximum cloud cover; lists the matching products and opens them as a time
  series. `search_items` does the search: STAC API Item Search (`POST /search`, `next` links followed,
  cloud cover through the query extension), or local Items filtered by bbox, period, tile and cloud
  cover; plain HTTP (`urllib`), no new dependency. Remote data assets of a STAC API go to the *Products*
  field as their Item URLs (`expand_paths` and `catalogue` accept URLs).
- Remote products: Zarr stores over `https` (and `s3`) and remote STAC Items (`https://.../item.json`
  or the `.../items/<id>` of a STAC API), fetched and described from the Item, their relative data
  asset resolved from the Item URL. Tested with GRS L2A (sharded, read with byte ranges) and L2B
  (pyramid) full tiles served over HTTP: a tile opens in about 2 s (7 to 9 requests, about 1 MB) and a
  window at full resolution is read in 0.3 s, with the same values as the local files. Optional
  dependencies `grstbx[remote]` (fsspec, aiohttp, s3fs).
- `SelectFiles.search_stac`: selection of the products from their STAC Items (local Items below the root
  or a folder, Item files or glob patterns, or a STAC API) by tile, area, period, cloud cover, GRS version
  and collections, into the usual `file_list` table (plus an `item` column), then `list_file_path`.
- `search_items(version=)`: GRS version(s) to keep (`processing:software`, or the name).
- `app.panel`: the dashboard displayed inline in a Jupyter notebook cell (sidebar and map of
  `create_app` in a row), served by the kernel; it takes the arguments of `grstbx-viewer`. Documentation
  of the notebook usage, with a tutorial notebook for JupyterHub sessions: inline, or in a browser tab
  through `jupyter-server-proxy` started from the notebook or a terminal, and troubleshooting.

## [2.5.0] - 2026-10-20

Time series of folders in the dashboard, faster viewers with bounded caches, tests and continuous
integration.

### Added

- `grstbx-viewer`: time series from folders, e.g. the tree `<tile>/YYYY/MM/DD/<product>` of the GRS
  batches (`find_products`), with the GRS >= 3 product folders `<name>/<name>.zarr`. The *Time series*
  card (and `--tile`, `--start`, `--end`, `--all-processings`) selects the tile (required when the
  folders hold several UTM zones), the period and the last processing of each acquisition
  (`select_products`). The products of a series are opened when they are displayed, so that hundreds of
  products open in a second; for more than 30 dates the live time series of L2B is off at opening.
- `grstbx-viewer`: the invalid pixels (`mask != 0`) of the L2A products are hidden too, by default
  (option of the *Options* card, `--show-invalid-l2a`; `--show-invalid-l2b` for the L2B products;
  `open_products(mask_l2a=)`).
- `ViewSpectral` and `ViewParam`: `live=` option (initial state of the live spectrum / time series).
- `L2grs.get_l2b_datacube`: `variables=` option to read only the variables needed from the large L2B
  products.
- Tests on synthetic data (`tests/`, `pip install "grstbx[test]"`, `pytest`) and continuous integration
  (`.github/workflows/ci.yml`): build, tests and command line of the installed wheel on Python 3.11 to
  3.13, and build of the documentation, for each push and pull request.
- Documentation: case study of the L2B time series of the Lac de Sainte-Croix (tile 31TGJ), replacing
  the Lac de Saint-Cassien notebook; tutorial pages on the template of the GRS examples, processing
  chain description, utilities tutorial illustrated with figures, roadmap for S3 object storage and STAC
  catalogues; this changelog.

### Changed

- `Multiscale`: the windows of the map are read with a margin of 25 % and kept, so that panning and
  zooming inside it read no data (about 3 times faster). The caches (windows, coarser levels computed
  for the images without pyramid, blocks of the spectra and time series) are bounded in memory
  (`cache_size`, 2 GB by default, least recently used data dropped first); they were unbounded or
  bounded in number only. `grstbx-viewer --cache-size` (GB per session).
- Viewers: widgets on four rows.
- Documentation: the notebooks of the tutorials are kept (and tracked) in `docs/source/tutorials/`, they
  are no longer copied from `notebook/` at each build. Read the Docs builds the HTML and PDF
  documentation only (no EPUB).

### Fixed

- Viewers: the colorbar is hidden when the RGB composite is displayed (it showed a meaningless -1 to 1
  scale, or the range of the band displayed before) and shown again for the single bands and parameters
  (`colorbar_visibility_hook`).
- Viewers: the *Live*, *Reverse* and *Log scale* checkboxes were cut at the right of the map.
- `L2grs.get_l2b_datacube`: the scalar coordinates of the ancillary data (e.g. `forecast_period` of
  CAMS, stored as a float or a timedelta depending on the products) are no longer concatenated along
  time, which failed for such mixed series.
- `grstbx-viewer`: the level of the products (L2A, L2B) is checked on their content when their names
  disagree.

## [2.4.0] - 2026-10-16

First release published on PyPI (`pip install grstbx`).

### Added

- Web dashboard `grstbx-viewer` (`grstbx.app`): opens GRS L2A and L2B products (Zarr stores, NetCDF
  products, hGRS L2A files), one image, a time series of products (paths or glob patterns, possibly on
  different grids) or a NetCDF datacube, chosen in a file browser of the server; the L2A products are
  displayed with `ViewSpectral`, the L2B products with `ViewParam` (invalid pixels hidden); exports of
  the full-resolution values of the drawn points and of the statistics of the drawn polygons for all the
  dates (CSV) and of the geometries (GeoJSON); it can be served on a network (`--address`).
- `ViewSpectral` and `ViewParam`: contrast and brightness sliders (RGB composite and colour range of the
  single bands or parameters); `ViewSpectral`: bands of the RGB composite (presets: true colour, false
  colour, red edge, SWIR, or any band for each channel) and gamma. The widgets are shown in the viewer,
  or placed elsewhere with `display_controls()` and `rgb_controls()` (`visu(controls=False)`), as in the
  sidebar of `grstbx-viewer`. `title=` option to name the viewer after the sensor (e.g.
  `'## PRISMA L2A'`; default `'## S2 L2A'` and `'## S2 L2B'`).
- hGRS products (hyperspectral GRS, EnMAP and PRISMA): `open_hgrs_l2a` opens an hGRS L2A NetCDF file as
  a product (full-resolution `Rrs` and `brdfg_full`) and its ancillary data (aerosol, water vapor and
  sunglint on the coarse grid `xc`, `yc`), like the GRS products, so that it can be cropped with
  `crop_l2a` and displayed with the viewers; the SNAP-compliant hGRS products (one `Rrs_<wl>` variable
  per band) are reshaped into `Rrs`. `open_l2a` opens GRS and hGRS products (`is_hgrs`).
- Documentation: tutorial pages on the web dashboard and on the hGRS products, with the PRISMA
  L1-to-L2A notebook (L1 and L2C inputs interpolated onto the L2A grid, composites, retrieved
  parameters, spectra, transect) and a link to the EnMAP tutorial of hGRS.
- Packaging: GitHub Actions workflow publishing to PyPI on `v*` tags (Trusted Publishing) and creating
  the GitHub release.

### Changed

- Documentation: harmonized titles, sections and captions of the tutorial notebooks.
- Packaging: source distribution without tests, notebooks, docs and illustrations.

### Fixed

- `SpatioTemp.clip_raster` clipped a square of side 1.41 `extent_m` instead of `extent_m`; the clipped
  areas of former runs are 2 times larger (`SpatioTemp.wktbox` has had the same correction since
  v2.2.0: it returned a box twice the requested `width` and `height` before).
- `utm_projection` returns the plate carrée projection for longitude-latitude grids (e.g. EPSG 4326 of
  the hGRS PRISMA products), which `plot_rgb` drew as web Mercator coordinates.
- The drop-down menus of `ViewSpectral` and `ViewParam` (colormap picker) were clipped by the widget
  box: they are now drawn above the map.

## 2.3.2

Matchups between satellite and in situ data (`grstbx.matchup`): `get_matchups` pairs each in situ sample
with the closest image within a maximum time lag, `matchup_metrics` computes the agreement statistics
(regression, rmse, bias, mape, median symmetric accuracy and signed symmetric percentage bias) and
`plot_matchup` draws the scatter plot with these statistics. They replace the functions defined in the
L2B validation tutorial.

## 2.3.1

`ViewSpectral`: live full-resolution spectrum of the pixel under the mouse (*Live spectrum* checkbox),
plotted with the spectra of the drawn points; the pixels are read by blocks aligned on the Zarr chunks,
with all the bands, and the last blocks are kept in memory (`Multiscale.pixel`). `ViewParam`: same
colormaps as `ViewSpectral` (`RRS_COLORMAPS`, previews, reverse toggle) and `cmap=` option; the former
list `COLORMAPS` is removed. `ViewParam`: time series of the parameter at the drawn points and live time
series of the pixel under the mouse (`Multiscale.timeseries`). Both viewers: `aoi=` and `poi=` options to
draw initial polygons and points (GeoDataFrame, shapely geometry, WKT or (lon, lat)); the points keep the
same colour as their spectra and time series; plots are placed beneath the map. Default basemap:
OpenStreetMap, which needs no API key (the Stadia Maps tiles return error 401 outside `localhost`, e.g.
on Read the Docs). New tutorial: GRS L2B datacube (Berre lagoon).

## [2.3.0] - 2026-10-09

Multiscale interactive viewers: `ViewSpectral` and `ViewParam` read only the pixels visible on the
screen, at the screen resolution, from the pyramids of the Zarr products (or from coarser levels computed
on demand, `Multiscale`); only the visible window is reprojected to web Mercator. They open Zarr stores
directly (path or list of paths). `ViewSpectral` adds a true-colour composite and the full-resolution
spectra of the drawn points. Free basemaps: CARTO, OpenStreetMap, OpenTopoMap, Esri and the Stamen styles
of Stadia Maps (`BASEMAPS`). Drawn geometries are returned in the right CRS when the map is not
reprojected. `basemap=` sets the initial basemap. `ViewSpectral` colormaps: sequential, perceptually
uniform maps named after the water feature they enhance (`RRS_COLORMAPS`, colorcet and cmocean), with
previews, a reverse toggle and `cmap=`; fix of the crash when switching between the RGB composite and a
single band. Faster datacubes (`L2grs`): images opened with the chunks of the files, flag statistics and
subsets of all the images computed in a single dask call (one task per image), ancillary files skipped,
`scheduler` option (single thread by default for netCDF, whose HDF5 reads are serialized); about 4x
faster to build and 5x faster to read.

## [2.2.0] - 2026-10-09

Crop L2A products to an area of interest and export the subsets as GRS products (NetCDF or Zarr) or
GeoTIFF (`grstbx.subset`); the ancillary group of Zarr products is opened with the image. Map helpers
`utm_projection` (fixes the UTM zone / hemisphere detection) and `plot_rgb` (true-colour composite,
decimated for large images, AOI outline). Packaging: dependencies with lower bounds, unused ones removed
(`docopt`, `pandas-bokeh`), `netCDF4` added, Jupyter moved to the `notebook` extra; `environment.yml` and
`requirements.txt`.

## [2.1.1] - 2026-10-08

Open Zarr v3 multiscale (pyramid) images, groups `'0'`, `'1'`, `'2'`, ...

## 2.1.0

Code optimization and packaging with `pyproject.toml`.

## 2.0.4

Code optimization and documentation; lazy loading of the `visual` module.

## [2.0.3] - 2026-04-08

Tool option for masking / bitmask flagging.

## 2.0.2

Small changes for the visualization devices.

## 2.0.1

Fix for GDAL projection for accepted dtype, fix for dashboard visualization.

## 2.0.0

Transition to GRS v2.

## 1.0.5

Revisit datacube and raster objects for multi-tile access.

## [1.0.4] - 2023-01-27

Tools for L2B handling.

## [1.0.3] - 2023-01-02

Fix for reprojection in any system, especially useful for reprojection in pseudo-Mercator (EPSG:3857) for
visualization with web mapping tools (e.g. OpenStreetMap, Google Maps).

[Unreleased]: https://github.com/Tristanovsk/grstbx/compare/v2.9.1...HEAD
[2.9.1]: https://github.com/Tristanovsk/grstbx/compare/v2.9.0...v2.9.1
[2.9.0]: https://github.com/Tristanovsk/grstbx/compare/v2.8.0...v2.9.0
[2.8.0]: https://github.com/Tristanovsk/grstbx/compare/v2.7.0...v2.8.0
[2.7.0]: https://github.com/Tristanovsk/grstbx/compare/v2.6.0...v2.7.0
[2.6.0]: https://github.com/Tristanovsk/grstbx/compare/v2.5.0...v2.6.0
[2.5.0]: https://github.com/Tristanovsk/grstbx/compare/v2.4.0...v2.5.0
[2.4.0]: https://github.com/Tristanovsk/grstbx/compare/v2.3.0...v2.4.0
[2.3.0]: https://github.com/Tristanovsk/grstbx/tree/v2.3.0
[2.2.0]: https://github.com/Tristanovsk/grstbx/tree/v2.2.0
[2.1.1]: https://github.com/Tristanovsk/grstbx/tree/v2.1.1
[2.0.3]: https://github.com/Tristanovsk/grstbx/tree/v2.0.3
[1.0.4]: https://github.com/Tristanovsk/grstbx/tree/v1.0.4
[1.0.3]: https://github.com/Tristanovsk/grstbx/tree/v1.0.3
