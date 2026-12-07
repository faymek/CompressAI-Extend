# CompressAI-Extend Model Gallery

A single page with the R-D explorer first, followed by method cards and filters.
Plain HTML, CSS and JavaScript with a self-hosted Plotly basic bundle.
No build step, external fonts or CDN requests are needed at runtime.

## Visual design

The interface uses warm off-white surfaces, dark text and restrained terracotta
actions. Cards place publication and status above the method and paper title,
then emphasize BD-rate and parameters. Green and terracotta metric colors retain
their savings/increase meaning. The gallery and explorer share controls, spacing
and focus styles; mobile layouts keep full titles and the plot above its method list.

The gallery groups 50 configurations into 34 method cards; MLIC and MLIC+
have separate cards. Each card shows the method name, full paper title, publication and year, followed by
Paper and Code links. Cards show Kodak BD-rate against the tracked VTM
reference, using RGB-PSNR and the MSE configurations, alongside parameter
counts for the corresponding curve. Size-dependent parameter counts appear
as a range. BD-rate is computed from aggregate dataset R-D curves during
export, with PCHIP interpolation of
log rate over the curves' overlapping PSNR interval, without extrapolation.
Negative percentages indicate rate savings against VTM. Missing curves and
single-point results display a dash. The reference file, its SHA-256 and
each comparison's PSNR interval are retained in the catalog.
The Kodak / PSNR / VTM context appears once above both card/table layouts; cards retain
the configuration name when it differs from the method name.
Methods with recorded curves also offer an R-D entry.
One badge describes the displayed configuration: Evaluated (accepted recorded
benchmark), Partial (some operating points evaluated), Needs review (diagnostic
or unresolved results), or No weights. Evaluated describes the local benchmark
coverage; it does not assert numerical equivalence with the paper or author
implementation. Grouped variants retain their individual status in the catalog.
Configuration and training-objective choices belong in the R-D explorer;
licenses and evaluation metadata remain in the source catalog and model documentation.

## Browsing and comparison

- Search matches all entered words across method names, paper titles and
  publications, so queries such as `LALIC 2025` work.
- Filter by evaluation status. Sort by publication date, method name, lower
  Kodak BD-rate or fewer parameters. Missing metrics stay last; parameter
  sorting uses the largest count in the displayed configuration's range.
- Cards support browsing; Table puts the same methods and measurements in
  compact rows with a fixed header and a pinned method column.
- Select table rows and open Compare R-D. Selections survive filtering,
  searching, view changes and reloads; chips remove individual methods.
  Clearing the selection keeps the current layout and browsing position.
  Comparisons open on Kodak MSE PSNR actual-coding measurements. Different rate
  definitions are selected separately, preserving the explorer's accounting.
- Copy link shares the current comparison, including dataset, objective,
  metric and chosen curves. If clipboard access is unavailable, a selected
  read-only URL remains available to copy.

Gallery layout, filters, sorting and selections are kept in the URL.
Browser back/forward restores that state. Paper, Code and individual R-D
entries remain available in both layouts.
The header links jump to sections on the same page. Opening a curve or comparison
scrolls to the plot; browser Back restores the previous browsing position. Both
sections stay available, and the keyboard skip link reaches the start of the content.
The comparison tray appears while browsing the model section.

Publication order uses the paper's formal date, independently of checkpoint
folder names; date precision is retained when only a year or month is known.
Dataset and rate changes retain selected methods, including those without
results in the current view, so switching back restores them. Changing the
training objective follows the same named configuration when a unique
counterpart exists. Unavailable results stay empty without selecting other
methods automatically. Method styles remain stable.
Rate accounting follows the chosen model automatically: entropy payload by
default, with full-file measurements kept separate. Mobile plots use
their actual available width, with additional plot settings under Plot options.
Selected curves have a legend beside the plot; long mobile legends scroll
within a bounded area. Mobile cards show full titles.
Mouse hover follows the nearest point across the plotting area and clears on
exit. Touch taps select nearby points; keyboard focus shows the same readout.
The chart toolbar supports drag-to-pan, box zoom, zoom in/out, autoscale,
reset and PNG export. The mouse wheel zooms around the cursor. Exported images
include the method legend and measurement context. Zoom persists when selecting
methods or resizing; changing dataset, objective, metric or rate resets the axes.
Point details appear in a bounded overlay without reserving blank space or
moving the plot. Display names match the gallery, including baseline models.
Escape dismisses the point readout.
The chart has one Tab stop. Left/Right browse operating points, Home/End
reach the first/last point, and Tab leaves the chart.
The Methods search filters the selection list without redrawing the chart or
removing selected curves. All query words match independently, including
publication names and years. Select matches adds only the search results;
Clear all clears the comparison. The search is kept in the URL.
Export data (CSV) downloads the selected methods and operating points with
dataset, objective, coding protocol, rate, PSNR, MS-SSIM and image counts.
The filename includes the dataset, training objective and rate mode. Point
readouts show the method, operating point and current axes; other metrics stay
in the CSV. Axes use regular tick intervals without changing measurements.

## Product references

The browsing flow draws on [OpenModelDB](https://openmodeldb.info/),
[Hugging Face model discovery](https://huggingface.co/docs/hub/main/search),
[MMPretrain's searchable model tables](https://mmpretrain.readthedocs.io/en/latest/modelzoo_statistics.html)
and [Artificial Analysis metric tables](https://artificialanalysis.ai/leaderboards/models).
The comparison selection and status vocabulary are adapted to this catalog's
measured curves and available checkpoints.

## Preview

From the repository root:

```sh
uv run --no-sync python -m http.server 8765 --bind 127.0.0.1 --directory website
```

Open <http://127.0.0.1:8765>. The snapshot includes no images, checkpoints,
per-image records or machine paths. It works under a GitHub Pages subpath.

## Refresh data

Run from the current CompressAI-Extend source checkout:

```sh
uv run --no-sync python website/scripts/export_catalog.py --source .
```

The exporter reads existing model cards, `docs/model-test-coverage.json`, the
local publication manifest and existing result JSONs. It does not run models,
read checkpoint tensors, rehash checkpoints or require datasets. The former
standalone result validator is not used.

The snapshot contains 50 configurations: 41 with published weights and
nine awaiting compatible weights. The 202 unique published checkpoints belong
to 31 method directories. Counts of configurations and papers are distinct.
The page links papers, author code and the
[published weights](https://huggingface.co/faymek/CompressAI-Extend). Code and
weight permission statuses come from the reviewed coverage record.

## Curves

Only results covered by an accepted full-dataset entry are plotted. Export
requires all recorded labels and dataset image counts, with finite aggregate
metrics. The catalog retains partial, pending and diagnostic coverage.
Existing accepted rate differences remain in the data and are marked on
point readouts and exported CSV. A smaller diagnostic result cannot
replace a complete curve.

Curves are preparation-artifact measurements, with the original objective,
coding protocol and aggregation retained. They do not constitute a new
benchmark of the publication-format checkpoints. All 38 accepted configurations are available in the explorer, including
single-point results. The 38 plotted configurations currently cover Kodak, CLIC20-pro-val and Tecnick.
GLIC uses the accepted native-wavelet Kodak evaluation; historical PyWavelets
measurements are not substituted for its other datasets. Recovered result
files retain their original measurements and complete image records.
The MLIC++ updated single-point aggregates come directly from the accepted
three-dataset table in `docs/reproduction-results.md`, at its recorded
precision. Their document and section are retained as the source; missing
image-level records and estimates are not synthesized.

Result SHA-256, config hashes, source revision, coverage hash and publication
manifest hash identify the snapshot inputs. Source HEAD describes the export
checkout, not the historical execution revision of every evaluation.

## Browser checks

With the preview running and an existing Playwright/Chromium QA environment:

```sh
PLAYWRIGHT_MODULE=/path/to/node_modules/playwright \
node website/scripts/check_browser.cjs
```

The checks exercise status filters, numeric sorting, card/table agreement,
persistent multi-selection, compatible comparison routing, link copying and
its fallback, paper-title search, Kodak BD-rate and curve parameter matching,
paper/code links, curve entry,
section navigation, selection preservation, chart legends, continuous point hover,
hover exit, unchanged-point DOM stability, automatic rate accounting,
MS-SSIM axis bounds, reload and browser history, keyboard points, CSV agreement
with source metrics and mobile readability.
Screenshots are written to `/tmp`; Playwright is not a website dependency.

## Deployment

The gallery is hosted at <https://faymek.github.io/CompressAI-Extend/>.

The [Pages workflow](../.github/workflows/pages.yml) publishes only `index.html`,
`style.css`, `app.js`, `rd-chart.js`, `catalog.json` and the self-hosted `vendor/`
assets (including their license). It runs when website files or the
workflow change on the default branch, and also supports manual deployment.
GitHub Pages uses GitHub Actions as its publishing source.

The default `master` branch maintains the source and website together. Pretrained
checkpoints are hosted on Hugging Face. Deployment uses the committed catalog without running models or
installing Python, CUDA or a frontend build environment.
