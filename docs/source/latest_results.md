# Latest results

The latest results of the GRS processing chain, newest first: one paragraph and one figure each, with a
link to the notebook or the page that has the details, the data and the code.

## Sentinel-2 viewing angles of GRSdriver 2.2 (December 2026)

GRSdriver reads the Sentinel-2 Level-1C products for GRS and computes the per-band viewing angles from the
metadata grid of each detector. Up to version 2.1, it fitted one plane to the viewing zenith and one to the
viewing azimuth. Near nadir, the azimuth spans up to 84° over one detector and is far from linear: the
planes missed the metadata directions by up to 0.49°, and underestimated the change of viewing direction
across the detector boundaries by 5 to 27 % (median per band; up to 42 % at one boundary of B02).
GRSdriver 2.2 fits the planes to the horizontal components of the viewing vector instead, and reproduces
the metadata nodes to 0.0034° at most (0.0017° rms per detector). Near nadir, the viewing zenith of the
products changes by up to 0.23° and the relative azimuth by up to 19°. The change of direction at the
detector boundaries matters for the sunglint: the detector stripes, and the wind retrieved from the
glint gap.

```{figure} latest_results/grsdriver_2.2_boundary_jump.png
:alt: ratio of the fitted to the metadata jump of viewing direction at each detector boundary, per band

Jump of viewing direction across each detector boundary, fitted over metadata, for the 13 bands of a
near-nadir image (T55KDV, 15 November 2016): GRSdriver 2.1 (orange) underestimates it, GRSdriver 2.2 (blue)
reproduces it.
```

Details: tutorial
[Viewing angles of 2.2 against 2.1](https://grsdriver.readthedocs.io/en/latest/tutorials/GRSdriver_S2_viewing_angles.html)
of the GRSdriver documentation.

## Validation of the GRS 3.1.1 L2A products

The remote-sensing reflectance $R_{rs}$ of the GRS 3.1.1 L2A products is validated against the AERONET-OC
stations, on a dataset of Sentinel-2 subsets of 5 km x 5 km around them, and against the HYPERNETS
(WATERHYPERNET) sites. At AAOT alone, the matchups cover 382 Sentinel-2 images of 2015 to 2025.

```{figure} tutorials/aeronet_oc_validation/dashboard_scatter.png
:alt: scatter plots of GRS against AERONET-OC Rrs per band

GRS 3.1.1 against AERONET-OC at AAOT, per band (Level 2.0, default quality criteria); colour: aerosol
model selected by GRS.
```

Details: {doc}`tutorials/aeronet_oc_validation` (dataset, matchups, statistics) and {doc}`tutorials/validation`
(HYPERNETS). The matchups can be explored without installation in the
<a href="validation_dashboard/index.html">validation dashboard</a>.

## Validation of the L2B water-quality products

The GRSl2bgen L2B products (v1.2.0 on GRS 3.1.1) are validated for chlorophyll-a, suspended matter and
turbidity: against the GIPREB samples of a station, and on the whole Sentinel-2 tile 30TWT against the REPHY
and MOLIT networks, with a matchup table made once on the archive and an interactive dashboard.

Details: {doc}`tutorials/validation`.

## Case studies

Time series of GRS L2A and L2B products on three sites: Clear Lake (California), multi-temporal RGB over
shaded relief; the Bagré reservoir (Burkina Faso), Sentinel-2 and in situ suspended-matter matchups; the
Lac de Sainte-Croix (France), L2B water-quality time series.

Details: {doc}`tutorials/case_studies`.
