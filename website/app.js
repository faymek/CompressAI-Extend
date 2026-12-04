"use strict";
const $ = (id) => document.getElementById(id);
const palette = ["#007e69", "#3264d4", "#c36923", "#9654b9", "#008496", "#b83a58", "#607d21", "#8b5542", "#48637c", "#8b3a83", "#bd5428", "#326e9e", "#99801e", "#52745a", "#6655a7", "#ab4265", "#6c6460", "#198689", "#4f7839", "#9e622b"];
const names = {"dcvc-uf-intra-mse": "DCVC-UF · Intra", "evc-ll-mse": "EVC-LL", "auxt-tcm-small-mse": "AuxT · TCM-S", "tcm-small": "TCM-S", "tcm-base": "TCM-B", "tcm-large-mse-l05": "TCM-L"};
const galleryControls = ["search", "objective", "evidence", "weights-filter", "license-filter", "sort"];
const curveControls = ["dataset", "curve-objective", "metric", "rate", "method-search"];
let catalog, urlDefaults, codingProtocol = "entropy-payload", rows = [], selected = new Set(), colors = new Map(), patterns = new Map(), lastChartWidth = 0;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"})[c]);
const family = (m) => names[m.id] || m.method || m.family.toUpperCase().replace(/-/g, " ");
const color = (m) => colors.get(m.publicationGroup || m.family);
const pattern = (m) => patterns.get(m.publicationGroup || m.family);
const safeURL = (s) => {try {const u = new URL(s); return ["http:", "https:"].includes(u.protocol) ? u.href : null;} catch {return null;}};
const permission = (m) => m.codeStatus === "permissive-license-verified" ? "permissive" : ["research-noncommercial-grant-runtime-review", "noncommercial-use-redistribution-unspecified"].includes(m.codeStatus) ? "restricted" : "unresolved";

function axisRange(min, max, count) {
  const rough = (max-min)/count, magnitude = 10**Math.floor(Math.log10(rough));
  const step = [1,2,2.5,5,10].map((factor) => factor*magnitude).reduce((a,b) => Math.abs(a-rough) <= Math.abs(b-rough) ? a : b);
  const low = Math.floor(min/step+1e-10)*step, high = Math.ceil(max/step-1e-10)*step;
  return {min:low, max:high, ticks:Array.from({length:Math.round((high-low)/step)+1},(_,i) => low+i*step)};
}

function options(id, values, preferred) {
  const previous = preferred ?? $(id).value;
  $(id).innerHTML = values.map((v) => `<option value="${esc(v)}">${esc(id === "curve-objective" ? v.toUpperCase() : v)}</option>`).join("");
  if (values.includes(previous)) $(id).value = previous;
}
function remember() {
  const url = new URL(location.href);
  for (const id of [...galleryControls, ...curveControls]) {
    const value = $(id).value.trim();
    value ? url.searchParams.set(id, value) : url.searchParams.delete(id);
  }
  url.searchParams.set("compare", [...selected].join(","));
  if (codingProtocol === "entropy-payload") url.searchParams.delete("protocol");
  else url.searchParams.set("protocol",codingProtocol);
  history.replaceState(null, "", url);
}
function showView() {
  const requested = location.hash.slice(1);
  const view = ["models", "benchmark"].includes(requested) ? requested : "models";
  for (const id of ["models", "benchmark"]) $(id).hidden = id !== view;
  document.querySelector("[data-overview]").hidden = view !== "models";
  document.querySelectorAll("[data-view]").forEach((a) => {
    if (a.dataset.view === view) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  window.scrollTo({top:0, behavior:"instant"});
  if (view === "benchmark") requestAnimationFrame(draw);
}
function restoreURL() {
  const params = new URL(location.href).searchParams;
  for (const id of [...galleryControls, ...curveControls]) {
    const value = params.get(id) ?? urlDefaults[id];
    $(id).value = $(id).tagName === "INPUT" || [...$(id).options].some((o) => o.value === value) ? value : urlDefaults[id];
  }
  syncProtocol(params.get("protocol") || "entropy-payload");
  selected = params.has("compare") ? new Set(params.get("compare").split(",").filter(Boolean)) : new Set(eligible().slice(0,4).map((m) => m.id));
  const expanded = Boolean($("weights-filter").value || $("license-filter").value);
  $("advanced-filters").hidden = !expanded;
  $("toggle-filters").setAttribute("aria-expanded", String(expanded));
}
function resetGallery() {
  galleryControls.forEach((id) => $(id).value = id === "sort" ? "newest" : "");
  renderCards(); remember();
}
function renderCards() {
  const q = $("search").value.trim().toLowerCase(), objective = $("objective").value,
    evidence = $("evidence").value, weights = $("weights-filter").value, license = $("license-filter").value;
  const visible = catalog.models.filter((m) =>
    (!q || `${m.name} ${m.paperTitle || ""} ${m.id} ${m.family} ${m.method} ${m.release}`.toLowerCase().includes(q)) &&
    (!objective || m.objective === objective) &&
    (!evidence || (evidence === "verified" ? m.curves.length : !m.curves.length)) &&
    (!weights || (weights === "local" ? m.checkpointCount > 0 : !m.checkpointCount)) &&
    (!license || permission(m) === license));
  if ($("sort").value === "name") visible.sort((a,b) => family(a).localeCompare(family(b)) || a.id.localeCompare(b.id));
  $("result-count").textContent = `${visible.length} ${visible.length === 1 ? "configuration" : "configurations"}`;
  $("no-models").hidden = visible.length > 0;
  const extraCount = [weights, license].filter(Boolean).length;
  $("toggle-filters").textContent = `More filters${extraCount ? ` (${extraCount})` : ""}`;
  $("cards").innerHTML = visible.map((m) => {
    const weightTerms = m.weightStatus === "conditional-bundled-package-license" ? "Conditional package terms" : m.checkpointCount ? "Scope unconfirmed" : "No weights";
    return `<article class="card"><h3 class="family">${esc(family(m))}</h3>
      <p class="paper-title" title="${esc(m.name)}">${esc(m.name)}</p>
      <div class="tags"><span class="tag">${esc(m.objective.toUpperCase())}</span>${m.release ? `<span class="tag">${esc(m.release)}</span>` : ""}${m.parameters ? `<span class="tag">${esc(m.parameters)} params</span>` : ""}</div>
      <div class="card-meta">${m.checkpointCount ? `<span>${m.operatingPointCount} ${m.operatingPointCount === 1 ? "operating point" : "operating points"}</span>${m.checkpointCount !== m.operatingPointCount ? ` · <span>${m.checkpointCount} ${m.checkpointCount === 1 ? "checkpoint" : "checkpoints"}</span>` : ""}` : "No weights"}</div>
      <details class="card-details"><summary>Licenses</summary><p>Code: ${esc(m.license)}<br>Weights: ${esc(weightTerms)}</p></details>
      <div class="card-links">${safeURL(m.paper) ? `<a href="${esc(safeURL(m.paper))}" target="_blank" rel="noopener noreferrer">Paper</a>` : ""}${safeURL(m.implementation) ? `<a href="${esc(safeURL(m.implementation))}" target="_blank" rel="noopener noreferrer">Code</a>` : ""}${safeURL(m.authorWeights) ? `<a href="${esc(safeURL(m.authorWeights))}" target="_blank" rel="noopener noreferrer">Author weights</a>` : ""}${m.curves.length ? `<button data-compare="${esc(m.id)}">View curve</button>` : ""}</div></article>`;
  }).join("");
  $("cards").querySelectorAll("[data-compare]").forEach((button) => button.addEventListener("click", () => {
    const model = catalog.models.find((m) => m.id === button.dataset.compare), curve = model.curves[0];
    $("dataset").value = curve.dataset;
    $("curve-objective").value = model.objective;
    syncProtocol(curve.protocol);
    $("method-search").value = "";
    selected = new Set([model.id]);
    renderExplorer(); remember();
    if (location.hash !== "#benchmark") location.hash = "benchmark";
    else showView();
  }));
}
function matchingCurve(m) {
  if (m.objective !== $("curve-objective").value) return undefined;
  return m.curves.find((c) => c.dataset === $("dataset").value &&
    c.protocol === codingProtocol &&
    ($("rate").value !== "estimated_bpp" || c.points.every((p) => Number.isFinite(p.estimated_bpp))));
}
function syncProtocol(preferred = codingProtocol) {
  const protocols = [...new Set(catalog.models.flatMap((m) => {
    if (m.objective !== $("curve-objective").value) return [];
    return m.curves.filter((c) => c.dataset === $("dataset").value &&
      ($("rate").value !== "estimated_bpp" || c.points.every((p) => Number.isFinite(p.estimated_bpp)))).map((c) => c.protocol);
  }))].sort();
  codingProtocol = protocols.includes(preferred) ? preferred : protocols.includes("entropy-payload") ? "entropy-payload" : protocols[0] || "entropy-payload";
}
function eligible() {return catalog.models.filter((m) => matchingCurve(m));}
function filterMethods() {
  const query = $("method-search").value.trim().toLowerCase();
  const options = [...$("curve-models").querySelectorAll(".curve-option")];
  options.forEach((option) => option.hidden = !option.dataset.search.includes(query));
  const visible = options.filter((option) => !option.hidden).length;
  $("no-methods").hidden = visible > 0 || options.length === 0;
  $("select-all").textContent = query ? "Select matches" : "Select all";
  $("select-all").disabled = visible === 0;
}
function renderExplorer(contextChanged = false) {
  const available = eligible(), hadSelection = selected.size > 0;
  selected = new Set([...selected].filter((id) => available.some((m) => m.id === id)));
  if (contextChanged && hadSelection && selected.size === 0) selected = new Set(available.slice(0,4).map((m) => m.id));
  $("curve-models").innerHTML = available.map((m) => `<label class="curve-option" data-search="${esc(`${family(m)} ${m.id} ${m.name} ${m.paperTitle || ""}`.toLowerCase())}"><input type="checkbox" value="${esc(m.id)}" ${selected.has(m.id) ? "checked" : ""}><svg class="swatch" viewBox="0 0 18 8" aria-hidden="true"><line x1="0" x2="18" y1="4" y2="4" stroke="${color(m)}" stroke-width="3" stroke-dasharray="${pattern(m)}"/></svg><span>${esc(family(m))}</span></label>`).join("") || "<p>No curves for this selection.</p>";
  filterMethods();
  $("curve-models").querySelectorAll("input").forEach((input) => input.addEventListener("change", () => {
    input.checked ? selected.add(input.value) : selected.delete(input.value);
    draw(); remember();
  }));
  draw();
}
function draw() {
  const models = eligible().filter((m) => selected.has(m.id)), metric = $("metric").value, rate = $("rate").value;
  const curves = models.map((m) => ({m, points:matchingCurve(m).points, color:color(m)}));
  $("chart-legend").innerHTML = curves.map(({m, color}) => `<span><svg class="swatch" viewBox="0 0 18 8" aria-hidden="true"><line x1="0" x2="18" y1="4" y2="4" stroke="${color}" stroke-width="3" stroke-dasharray="${pattern(m)}"/></svg>${esc(family(m))}</span>`).join("");
  rows = curves.flatMap((c) => c.points.map((p) => ({...p, method:family(c.m), id:c.m.id})));
  $("selection-count").textContent = `${models.length} selected`;
  $("chart-title").textContent = $("dataset").value;
  $("chart-caption").textContent = rate === "estimated_bpp" ? "Estimated rate" : codingProtocol === "entropy-payload" ? "Entropy payload" : "Full-file rate";
  $("point-detail").textContent = "";
  $("download-csv").disabled = !rows.length;
  $("chart").classList.toggle("is-empty",!rows.length);
  if (!rows.length) {$("chart").textContent = "Select a method"; return;}
  const measuredWidth = $("chart").clientWidth;
  if (!measuredWidth || $("benchmark").hidden) return;
  lastChartWidth = measuredWidth;
  const W = measuredWidth, compact = W < 500, H = compact ? 300 : 400,
    L = 56, R = 18, T = 24, B = 56, tickCount = compact ? 3 : 5;
  const xAxis = axisRange(0,Math.max(...rows.map((p) => p[rate]))*1.04,tickCount);
  let ymin = Math.min(...rows.map((p) => p[metric])), ymax = Math.max(...rows.map((p) => p[metric]));
  const pad = Math.max((ymax - ymin) * .15, metric === "psnr" ? .5 : .002);
  ymin -= pad; ymax += pad;
  if (metric === "ms_ssim") {ymin = Math.max(0,ymin); ymax = Math.min(1,ymax);}
  const yAxis = axisRange(ymin,ymax,tickCount);
  if (metric === "ms_ssim") {
    yAxis.min = Math.max(0,yAxis.min); yAxis.max = Math.min(1,yAxis.max);
    yAxis.ticks = yAxis.ticks.map((v) => Math.max(0,Math.min(1,v)));
  }
  const x = (v) => L + v / xAxis.max * (W-L-R), y = (v) => H-B-(v-yAxis.min)/(yAxis.max-yAxis.min)*(H-T-B);
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc($("dataset").value)} ${metric === "psnr" ? "PSNR" : "MS-SSIM"} rate distortion chart">`;
  yAxis.ticks.forEach((v) => {
    svg += `<path d="M${L} ${y(v)}H${W-R}" stroke="#e2e9ed"/><text data-axis="y" x="${L-10}" y="${y(v)+4}" text-anchor="end" fill="#526773" font-size="12">${v.toFixed(metric === "psnr" ? 1 : 3)}</text>`;
  });
  xAxis.ticks.forEach((v) => {
    svg += `<text data-axis="x" x="${x(v)}" y="${H-B+23}" text-anchor="middle" fill="#526773" font-size="12">${v.toFixed(2)}</text>`;
  });
  svg += `<text x="${(L+W-R)/2}" y="${H-8}" text-anchor="middle" fill="#526773" font-size="12">${rate === "bpp" ? "Actual rate" : "Estimated rate"} (bpp)</text><text transform="translate(14 ${H/2-10}) rotate(-90)" text-anchor="middle" fill="#526773" font-size="12">${metric === "psnr" ? "PSNR (dB)" : "MS-SSIM"}</text>`;
  curves.forEach((c) => {
    const points = [...c.points].sort((a,b) => a[rate]-b[rate]);
    svg += `<polyline data-model="${esc(c.m.id)}" points="${points.map((p) => `${x(p[rate])},${y(p[metric])}`).join(" ")}" fill="none" stroke="${c.color}" stroke-width="2.5" stroke-dasharray="${pattern(c.m)}"/>`;
    points.forEach((p) => {
      const index = rows.findIndex((r) => r.id === c.m.id && r.label === p.label);
      const label = `${family(c.m)}, ${p.operatingPoint || p.label}: ${p[rate].toFixed(6)} bpp, ${p.psnr.toFixed(4)} dB, MS-SSIM ${p.ms_ssim.toFixed(6)}, ${p.images} images${p.rateWarning ? "; accepted estimated/actual rate difference" : ""}`;
      svg += `<g class="plot-point" tabindex="0" role="button" aria-label="${esc(label)}" data-point="${index}" transform="translate(${x(p[rate])} ${y(p[metric])})" style="color:${c.color}"><circle class="point-hit" r="14" fill="transparent"/><circle class="point-dot" r="4" fill="white" stroke="${c.color}" stroke-width="2"/></g>`;
    });
  });
  $("chart").innerHTML = svg+"</svg>";
  const plotted = [...$("chart").querySelectorAll("[data-point]")];
  let activePoint = null;
  const showPoint = (point) => {
    if (point === activePoint) return;
    activePoint?.classList.remove("is-active");
    activePoint = point;
    point?.classList.add("is-active");
    if (point) {
      const row = rows[Number(point.dataset.point)];
      $("point-detail").innerHTML = `<strong>${esc(row.method)} · ${esc(row.operatingPoint || row.label)}</strong> <span>${row[rate].toFixed(4)} bpp · ${metric === "psnr" ? `${row.psnr.toFixed(2)} dB` : `MS-SSIM ${row.ms_ssim.toFixed(6)}`}${row.rateWarning ? " · Rate difference" : ""}</span>`;
    } else $("point-detail").textContent = "";
  };
  plotted.forEach((point) => {
    const show = () => showPoint(point);
    point.addEventListener("focus",show);
    point.addEventListener("keydown",(e) => {if (e.key === "Enter" || e.key === " ") {e.preventDefault(); show();}});
  });
  // Mouse hover follows the nearest point throughout the plot, without gaps
  // between hit circles. Touch taps keep a bounded target for intentional picks.
  const svgElement = $("chart").querySelector("svg");
  const positions = plotted.map((point) => {
    const row = rows[Number(point.dataset.point)];
    return {point, x:x(row[rate]), y:y(row[metric])};
  });
  const nearestPoint = (event) => {
    const bounds = svgElement.getBoundingClientRect();
    const px = (event.clientX-bounds.left)*W/bounds.width, py = (event.clientY-bounds.top)*H/bounds.height;
    if (px<L || px>W-R || py<T || py>H-B) {showPoint(null); return;}
    let nearest = null, distance = event.pointerType === "touch" ? 15*15 : Infinity;
    for (const position of positions) {
      const delta = (position.x-px)**2+(position.y-py)**2;
      if (delta<distance) {nearest=position.point; distance=delta;}
    }
    showPoint(nearest);
  };
  svgElement.addEventListener("pointermove",(event) => {if (event.pointerType !== "touch") nearestPoint(event);});
  svgElement.addEventListener("pointerleave",(event) => {if (event.pointerType !== "touch") showPoint(null);});
  svgElement.addEventListener("click",nearestPoint);
}
function exportCSV() {
  const rate = $("rate").value;
  const header = ["method","operating_point","dataset","objective","protocol","rate_type","bpp","psnr","ms_ssim","images","rate_exception"];
  const csv = [header,...rows.map((p) => [p.method,p.operatingPoint || p.label,$("dataset").value,$("curve-objective").value,codingProtocol,rate === "bpp" ? "actual" : "estimate",p[rate],p.psnr,p.ms_ssim,p.images,p.rateWarning])].map((row) => row.map((v) => '"'+String(v).replace(/"/g,'""')+'"').join(",")).join("\n");
  const url = URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"})), link = document.createElement("a");
  const dataset = $("dataset").value.toLowerCase().replace(/[^a-z0-9-]+/g,"-");
  link.href = url; link.download = `compressai-extend-${dataset}-${$("curve-objective").value}-${rate === "bpp" ? "actual" : "estimated"}.csv`; link.click(); setTimeout(() => URL.revokeObjectURL(url),1000);
}
async function init() {
  try {
    const response = await fetch("catalog.json");
    if (!response.ok) throw new Error("Catalog request failed");
    catalog = await response.json();
    catalog.models.sort((a,b) => b.publicationDate.localeCompare(a.publicationDate) || a.method.localeCompare(b.method));
    const plotted = catalog.models.filter((m) => m.curves.length), curves = plotted.flatMap((m) => m.curves);
    const groups = [...new Set(plotted.map((m) => m.publicationGroup || m.family))];
    colors = new Map(groups.map((group,index) => [group,palette[index % palette.length]]));
    patterns = new Map(groups.map((group,index) => [group,["", "7 3", "2 3", "8 3 2 3"][index % 4]]));
    $("stat-models").textContent = catalog.publication.methodCount;
    $("stat-operating-points").textContent = catalog.publication.operatingPointCount;
    $("stat-datasets").textContent = catalog.publication.checkpointCount;
    $("stat-points").textContent = plotted.length;
    $("objective").innerHTML += [...new Set(catalog.models.map((m) => m.objective))].sort().map((v) => `<option value="${esc(v)}">${esc(v.toUpperCase())}</option>`).join("");
    options("dataset",[...new Set(curves.map((c) => c.dataset))].sort(),"Kodak");
    options("curve-objective",[...new Set(plotted.map((m) => m.objective))].sort(),"mse");
    syncProtocol("entropy-payload");
    urlDefaults = Object.fromEntries([...galleryControls,...curveControls].map((id) => [id,$(id).value]));
    restoreURL();
    galleryControls.forEach((id) => $(id).addEventListener("input",() => {renderCards(); remember();}));
    $("reset").addEventListener("click",resetGallery); $("empty-reset").addEventListener("click",resetGallery);
    $("toggle-filters").addEventListener("click",() => {const hidden = !$("advanced-filters").hidden; $("advanced-filters").hidden = hidden; $("toggle-filters").setAttribute("aria-expanded",String(!hidden));});
    $("toggle-chart-options").addEventListener("click",() => {
      const expanded = document.querySelector(".curve-controls").classList.toggle("show-options");
      $("toggle-chart-options").setAttribute("aria-expanded",String(expanded));
    });
    for (const id of ["dataset","curve-objective","rate"]) $(id).addEventListener("change",() => {syncProtocol(); renderExplorer(true); remember();});
    $("metric").addEventListener("change",() => {draw(); remember();});
    $("method-search").addEventListener("input",() => {filterMethods(); remember();});
    $("select-all").addEventListener("click",() => {$("curve-models").querySelectorAll(".curve-option:not([hidden]) input").forEach((input) => selected.add(input.value)); renderExplorer(); remember();});
    $("clear-curves").addEventListener("click",() => {selected.clear(); renderExplorer(); remember();});
    $("download-csv").addEventListener("click",exportCSV);
    window.addEventListener("hashchange",showView);
    window.addEventListener("popstate",() => {restoreURL(); renderCards(); renderExplorer(); showView();});
    new ResizeObserver(([entry]) => {
      if (!$("benchmark").hidden && entry.contentRect.width && Math.abs(entry.contentRect.width-lastChartWidth) > .5) requestAnimationFrame(draw);
    }).observe($("chart"));
    renderCards(); renderExplorer(); showView();
  } catch (error) {
    $("error").hidden = false;
    $("error").textContent = "Could not load the catalog. Please reload.";
    console.error(error);
  }
}
init();
