# CompressAI-Extend Model Gallery

Static method cards, filters and an R-D explorer. Plain HTML, CSS and JavaScript;
no build step, CDN, external fonts or website runtime dependencies.

The gallery groups the 50 configurations into 33 method cards. Each card
shows the method name, full paper title, publication and year, followed by
Paper and Code links. Cards show Kodak BD-rate against the tracked VTM
reference, using RGB-PSNR and the MSE configurations, alongside parameter
counts for the corresponding curve. Size-dependent parameter counts appear
as a range. BD-rate is computed from aggregate dataset R-D curves during
export, with PCHIP interpolation of
log rate over the curves' overlapping PSNR interval, without extrapolation.
Negative percentages indicate rate savings against VTM. Missing curves and
single-point results display a dash. The reference file, its SHA-256 and
each comparison's PSNR interval are retained in the catalog.
Methods with recorded curves also offer an R-D entry.
Configuration and training-objective choices belong in the R-D explorer;
licenses and evaluation metadata remain in the source catalog and model documentation.

The gallery and R-D explorer are separate views. Filters and curve
selections are kept in the URL, so a comparison survives reloads and can be
shared. Browser back/forward restores that state. Cards can be sorted by
publication or method name, and search includes the source paper title.
Publication order uses the paper's formal date, independently of checkpoint
folder names; date precision is retained when only a year or month is known.
Dataset changes preserve compatible selections and method styles.
Rate accounting follows the chosen model automatically: entropy payload by
default, with full-file measurements kept separate. Mobile plots use
their actual available width, with additional plot settings under Plot options.
Selected curves have a legend beside the plot; mobile cards show full titles.
Mouse hover follows the nearest point across the plotting area and clears on
exit. Touch taps select nearby points; keyboard focus shows the same readout.
The Methods search filters the selection list without redrawing the chart or
removing selected curves. Select matches adds only the search results;
Clear all clears the comparison. The search is kept in the URL.
Export data (CSV) downloads the selected methods and operating points with
dataset, objective, coding protocol, rate, PSNR, MS-SSIM and image counts.
The filename includes the dataset, training objective and rate mode. Point
readouts show the method, operating point and current axes; other metrics stay
in the CSV. Axes use regular tick intervals without changing measurements.

## Preview

From the source checkout's UV environment:

```sh
uv run --no-sync python -m http.server 8765 --bind 127.0.0.1 --directory /path/to/showcase/website
```

Open <http://127.0.0.1:8765>. The snapshot includes no images, checkpoints,
per-image records or machine paths. It works under a GitHub Pages subpath.

## Refresh data

Run from the current CompressAI-Extend source checkout:

```sh
uv run --no-sync python /path/to/showcase/website/scripts/export_catalog.py --source .
```

The exporter reads existing model cards, `docs/model-test-coverage.json`, the
local publication manifest and existing result JSONs. It does not run models,
read checkpoint tensors, rehash checkpoints or require datasets. The former
standalone result validator is not used.

The snapshot contains 50 configurations: 41 with selected local weights and
nine awaiting compatible weights. The 202 unique candidate checkpoints belong
to 31 method directories. Counts of configurations and papers are distinct.
The page links papers and author code; Hugging Face upload remains pending. Code and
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
benchmark of the publication-format checkpoints. Some reviewed evaluations
have only document records available; those cards have no plotted curve.
All 38 accepted configurations are available in the explorer, including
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

The checks exercise filters, sorting, paper-title search, Kodak BD-rate and curve parameter matching, paper/code links, curve entry,
view navigation, selection preservation, chart legends, continuous point hover,
hover exit, unchanged-point DOM stability, automatic rate accounting,
MS-SSIM axis bounds, reload and browser history, keyboard points, CSV agreement
with source metrics and mobile readability.
Screenshots are written to `/tmp`; Playwright is not a website dependency.

## Publish later

The website payload is `index.html`, `style.css`, `app.js` and `catalog.json`.
Local preview does not upload weights or publish the site.
