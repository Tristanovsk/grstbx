.. _api:

API reference
=============

The main classes and functions are importable from the package itself:

.. code-block:: python

   import grstbx

   select = grstbx.SelectFiles('/datalake/watcal')
   dc = grstbx.L2grs(files)
   masking_ = grstbx.Masking(dc.datacube)
   subset, subset_anc = grstbx.crop_l2a(product, aoi, ancillary)
   viewer = grstbx.visual.ViewSpectral(dc.datacube.Rrs)

File selection
--------------

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   grstbx.datalake.SelectFiles

Loading images and datacubes
----------------------------

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   grstbx.driver.L2grs

.. autosummary::
   :toctree: generated
   :nosignatures:

   grstbx.driver.open_zarr_image
   grstbx.driver.open_zarr_ancillary
   grstbx.driver.zarr_levels
   grstbx.driver.is_zarr
   grstbx.driver.open_hgrs_l2a
   grstbx.driver.is_hgrs
   grstbx.driver.to_float32

Cropping and export
-------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   grstbx.subset.open_l2a
   grstbx.subset.aoi_from_box
   grstbx.subset.crop_l2a
   grstbx.subset.export_l2a
   grstbx.subset.export_rrs_geotiff
   grstbx.subset.subset_path
   grstbx.subset.crop_and_export

Download of Sentinel-2 images
-----------------------------

Search of the Sentinel-2 images in the catalogue of the Copernicus Data Space Ecosystem, by tile or by
area, and download from its S3 interface into the tree of the batches,
``<odir>/<tile>/YYYY/MM/DD/<image>.SAFE`` (see the download tutorial). The download needs s3fs and the S3
keys of a CDSE account.

.. code-block:: python

   from grstbx import download

   images = download.search(['31TFJ'], '2024-07-01', '2024-08-31', max_cloud_cover=20)
   summary = download.download(images, '/data/L1C')

.. autosummary::
   :toctree: generated
   :nosignatures:

   grstbx.download.search
   grstbx.download.keep_one_copy
   grstbx.download.download
   grstbx.download.on_disk
   grstbx.download.level1_dir
   grstbx.download.s3cmd_commands
   grstbx.download.cdse_storage_options

Quicklooks and catalogues of sites
----------------------------------

RGB and red-edge (ReGB) composites at 10 m of Sentinel-2 Level-1C windows read in place (local or CDSE),
true-colour images of the GRS Rrs, and catalogues of sites (see :doc:`tutorials/quicklooks`).

.. code-block:: python

   from grstbx import quicklook as ql

   win = ql.read_l1c_window(safe, lon, lat, size=5000, composite='regb')
   ql.catalogue([ql.QuickLook('site', win)], 'catalogue.jpg')

.. autosummary::
   :toctree: generated
   :nosignatures:

   grstbx.quicklook.read_l1c_window
   grstbx.quicklook.read_l1c_windows
   grstbx.quicklook.read_rrs_window
   grstbx.quicklook.band_paths
   grstbx.quicklook.stretch_toa
   grstbx.quicklook.stretch_rrs
   grstbx.quicklook.plot_quicklook
   grstbx.quicklook.scale_bar
   grstbx.quicklook.catalogue
   grstbx.quicklook.QuickLook

Batch processing
----------------

Batch processing, image by image, from Level-1 images to GRS L2A products and GRSl2bgen L2B products,
with a profile of the resources of each step (see the batch processing tutorials). ``grs`` and
``GRSl2bgen`` are imported only to process the images. The inputs and outputs can be in local folders or
in buckets (``s3://`` URLs, through fsspec), each image being processed in a local work folder.

.. code-block:: python

   from grstbx import batch

   images = batch.list_images('/data/L1C', ['31TEJ']).loc['2025-08-01':'2025-08-04']
   run = batch.Batch('/data/L2A', '/data/L2B', cams_file_template='/data/cams/cams_{date:%Y-%m}.nc')
   plan = run.plan_level1(images)
   summary = run.run(plan)

   # in a bucket: the same, with URLs and a local work folder
   run = batch.Batch('s3://bucket/L2A', 's3://bucket/L2B', work_dir='/scratch/grstbx', l2a_stac=True,
                     cams_file_template='/data/cams/cams_{date:%Y-%m}.nc')

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   grstbx.batch.Batch
   grstbx.batch.Profiler

.. autosummary::
   :toctree: generated
   :nosignatures:

   grstbx.batch.list_images
   grstbx.batch.list_l2a_products
   grstbx.batch.select_versions
   grstbx.batch.cloud_cover
   grstbx.batch.l2a_name
   grstbx.batch.l2b_name
   grstbx.batch.image_name
   grstbx.batch.product_name
   grstbx.batch.item_path
   grstbx.batch.dem_path
   grstbx.batch.l2a_format
   grstbx.batch.l2a_complete
   grstbx.batch.zarr_complete
   grstbx.batch.netcdf_complete
   grstbx.batch.l2b_complete
   grstbx.batch.no_water_marker
   grstbx.batch.l2b_to_zarr
   grstbx.batch.remove_output
   grstbx.batch.write_l2a_item
   grstbx.batch.is_url
   grstbx.batch.exists
   grstbx.batch.download
   grstbx.batch.upload
   grstbx.batch.run_grs
   grstbx.batch.run_grsl2bgen
   grstbx.batch.grs_version
   grstbx.batch.read_profile
   grstbx.batch.read_profiles
   grstbx.batch.plot_memory

STAC catalogue
--------------

Static STAC catalogue of the products, to publish them in an S3 bucket (see the tutorial on buckets), built
from local folders of products or from the STAC Items of the products in a bucket. Read by
:func:`grstbx.app.search_items`.

.. autosummary::
   :toctree: generated
   :nosignatures:

   grstbx.stac.build_catalog
   grstbx.stac.product_item
   grstbx.stac.bucket_items

The local bucket of the tutorial is served by the ``grstbx-s3-bucket`` command (``rclone serve s3``):

.. autosummary::
   :toctree: generated
   :nosignatures:

   grstbx.bucket.main
   grstbx.bucket.script_path

Matchups
--------

Pairing of satellite and in situ data, agreement statistics and scatter plots (see the L2B
validation tutorial).

.. autosummary::
   :toctree: generated
   :nosignatures:

   grstbx.matchup.get_matchups
   grstbx.matchup.matchup_metrics
   grstbx.matchup.plot_matchup

Validation with AERONET-OC and HYPERNETS
----------------------------------------

GRS on the Sentinel-2 subsets around the AERONET-OC stations (STAC catalogue of the bucket ``aeronet-oc``) or
the HYPERNETS stations, matchup table with the in situ data (AERONET-OC, or HYPERNETS convolved with the
spectral response functions of the bands), quality criteria and statistics (:mod:`grstbx.validation`, command
line ``grstbx-validation``), and dashboard of the matchups (:mod:`grstbx.validation_app`).

.. autosummary::
   :toctree: generated
   :nosignatures:

   grstbx.validation.read_items
   grstbx.validation.process_subsets
   grstbx.validation.run_grs
   grstbx.validation.l2a_path
   grstbx.validation.cams_file
   grstbx.validation.window_mask
   grstbx.validation.extract_window
   grstbx.validation.extract_l2a
   grstbx.validation.read_aeronet_oc
   grstbx.validation.read_hypernets
   grstbx.validation.band_srf
   grstbx.validation.convolve_srf
   grstbx.validation.band_pairs
   grstbx.validation.matchup_table
   grstbx.validation.quality
   grstbx.validation.metrics_table
   grstbx.validation.save_table
   grstbx.validation.read_table
   grstbx.validation.dashboard

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   grstbx.validation_app.MatchupDashboard

Validation of the L2B products with in situ samples
---------------------------------------------------

Matchups of the GRSl2bgen L2B products of whole tiles with the samples of the in situ validation database
(REPHY, MOLIT, SRN, ARCHYD...), quality criteria and statistics by variable and algorithm
(:mod:`grstbx.validation_l2b`, command line ``grstbx-validation-l2b``).

.. autosummary::
   :toctree: generated
   :nosignatures:

   grstbx.validation_l2b.list_products
   grstbx.validation_l2b.open_product
   grstbx.validation_l2b.l2a_path
   grstbx.validation_l2b.tile_bounds
   grstbx.validation_l2b.read_insitu
   grstbx.validation_l2b.stations_on_grid
   grstbx.validation_l2b.extract_l2b
   grstbx.validation_l2b.extract_l2a
   grstbx.validation_l2b.matchup_table
   grstbx.validation_l2b.quality
   grstbx.validation_l2b.long_table
   grstbx.validation_l2b.metrics_table

Statistics within areas
-----------------------

Date by date, for each area (lake, bay...): the shares of the area without data, under clouds and seen
clear, the valid water (share and km²), and the statistics of the parameters (L2B) or Rrs (L2A) of that
water, from the ``flags`` and ``mask`` of the products. The tile cloud cover says little about a small lake;
``nodata == 0`` and ``cloud == 0`` select the dates that see the whole area. Command line:
``grstbx-area-statistics``.

.. code-block:: python

   from grstbx import app, area

   products = app.select_products(app.find_products('/data/satellite/Sentinel-2/L2B_zarr/28PEV'))
   stats = area.area_statistics(products, 'waima.geojson', params=['Chla_OWTblend_Ta2025'])
   full_view = stats[(stats.nodata == 0) & (stats.cloud == 0)]

.. autosummary::
   :toctree: generated
   :nosignatures:

   grstbx.area.area_statistics
   grstbx.area.product_area_statistics
   grstbx.area.read_areas

The share of the valid water in the vegetation-like optical water types of the L2B products
(``classes={'vegetation_like': grstbx.area.VEGETATION_LIKE}``, command option ``--vegetation-share``)
tells the dates when the parameters are those of floating plants rather than of the water; with
``exclude_classes``, the statistics of the parameters leave those pixels out.

Export for static web pages
---------------------------

Files of a lake portal that needs no server: per site, the time series of :func:`~grstbx.area.area_statistics`
with two flags per date, ``full_view`` (the site is seen whole) and ``plants`` (the valid water is mostly
vegetation-like), the table, maps of a parameter in lon/lat on the full-view dates, and a manifest. Command
line: ``grstbx-export-web``.

.. code-block:: bash

   grstbx-export-web /data/satellite/Sentinel-2/L2B_zarr/28PEV --sites lakes.geojson \
       --maps Chla_OWTblend_Ta2025 -o portal/data

.. autosummary::
   :toctree: generated
   :nosignatures:

   grstbx.web.export_web
   grstbx.web.site_series
   grstbx.web.write_map

Masking
-------

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   grstbx.masking.Masking

Interactive visualization
-------------------------

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   grstbx.visual.ViewSpectral
   grstbx.visual.ViewParam
   grstbx.visual.Multiscale
   grstbx.visual.ImageViewer
   grstbx.visual.Utils

.. autosummary::
   :toctree: generated
   :nosignatures:

   grstbx.visual.basemap_tiles
   grstbx.visual.set_stadia_api_key
   grstbx.visual.get_colormap
   grstbx.visual.colorbar_visibility_hook

The basemaps proposed by the viewers (``grstbx.visual.BASEMAPS``) are free XYZ tile services: CARTO
(Positron, Dark Matter, Voyager), OpenStreetMap, OpenTopoMap, Esri (World Imagery, World Topo, Ocean)
and the Stamen / Alidade styles of Stadia Maps. The default, OpenStreetMap, needs no key. Stadia
Maps tiles are free without key only when the notebook runs on ``localhost`` (elsewhere, such as in
a published page, they return error 401); otherwise create a free account and set its API key with
:func:`grstbx.visual.set_stadia_api_key` or the ``STADIA_API_KEY`` environment variable.

The single bands of :class:`~grstbx.visual.ViewSpectral` and the parameters of
:class:`~grstbx.visual.ViewParam` are drawn with sequential, perceptually uniform colormaps
(``grstbx.visual.RRS_COLORMAPS``) named after the water feature they enhance:
rainbow (CET_R1, default), turbid water and sediments (cmocean *turbid*), clear / shallow water
(cmocean *deep*), algae (cmocean *algae*), water masses (cmocean *haline*), Gouldian, viridis,
cividis (colour-blind safe), blues, fire and grey; they can be reversed in the widget and the
initial one is set with ``cmap=`` (label, colorcet, ``'cmo.<name>'`` or matplotlib name). For L2B
parameters better shown with a diverging map, pass it with ``cmap=`` (e.g. ``cmap='CET_D13'``): it is
added to the list.

:class:`~grstbx.visual.ViewSpectral` plots live the full-resolution spectrum of the pixel under the
mouse (*Live spectrum* checkbox), next to the spectra of the drawn points. The block of pixels around
the mouse, aligned on the Zarr chunks, is read once with all the bands and kept in memory
(:meth:`grstbx.visual.Multiscale.pixel`), so that hovering nearby does not read the data again.

Web dashboard
-------------

Dashboard of the ``grstbx-viewer`` command (see the :doc:`tutorials/dashboard` tutorial).

.. autosummary::
   :toctree: generated
   :nosignatures:

   grstbx.app.serve
   grstbx.app.panel
   grstbx.app.create_app
   grstbx.app.open_products
   grstbx.app.find_products
   grstbx.app.select_products
   grstbx.app.product_coverage
   grstbx.app.catalogue
   grstbx.app.product_info
   grstbx.app.item_info
   grstbx.app.is_stac_item
   grstbx.app.search_items
   grstbx.app.SearchMap
   grstbx.app.expand_paths
   grstbx.app.is_product
   grstbx.app.points_values
   grstbx.app.polygons_statistics

Utilities
---------

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   grstbx.utils.SpatioTemp
   grstbx.utils.Data
   grstbx.utils.Irradiance
   grstbx.utils.Plotting
   grstbx.utils.Dem
   grstbx.utils.Reproj

.. autosummary::
   :toctree: generated
   :nosignatures:

   grstbx.utils.utm_projection
   grstbx.utils.plot_rgb

Module overviews
----------------

.. toctree::
   :maxdepth: 1

   api/modules
