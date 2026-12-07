"use strict";
const $ = (id) => document.getElementById(id);
const palette = ["#007e69", "#3264d4", "#c36923", "#9654b9", "#008496", "#b83a58", "#607d21", "#8b5542", "#48637c", "#8b3a83", "#bd5428", "#326e9e", "#99801e", "#52745a", "#6655a7", "#ab4265", "#6c6460", "#198689", "#4f7839", "#9e622b"];
const names = {"elic-chandelier":"ELIC · Chandelier", "mlicpp-2023-old":"MLIC++ · 2023", "mlicpp-2023-old-msssim":"MLIC++ · 2023", "mlicpp-mse-l025":"MLIC++ · Updated", "dcvc-uf-intra-mse": "DCVC-UF · Intra", "evc-ll-mse": "EVC-LL", "auxt-tcm-small-mse": "AuxT · TCM-S", "tcm-small": "TCM-S", "tcm-base": "TCM-B", "tcm-large-mse-l05": "TCM-L"};
const methodNames = {
  "ScaleHyperprior":"Scale Hyperprior", "CHENG2020-ANCHOR-CHECKERBOARD":"Checkerboard",
  "Cheng2020-Attention":"Cheng2020", "JointAutoregressiveHyperprior":"Joint Hyperprior",
  "EfficientPIC":"Efficient-PIC", "DCVC-UF-Intra":"DCVC-UF · Intra"
};
const galleryControls = ["search", "status", "sort"];
const curveControls = ["dataset", "curve-objective", "metric", "rate", "method-search"];
let catalog, methodGroups, urlDefaults, codingProtocol = "entropy-payload", rows = [], selected = new Set(), picked = new Set(), colors = new Map(), patterns = new Map(), lastChartWidth = 0;
let currentView = null;
let dismissPoint = () => {};
let galleryInView = false;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"})[c]);
const family = (m) => names[m.id] || methodNames[m.method] || m.method || m.family.toUpperCase().replace(/-/g, " ");
const methodName = (m) => methodNames[m.method] || m.method;
const color = (m) => colors.get(m.publicationGroup || m.family);
const pattern = (m) => patterns.get(m.id);
const safeURL = (s) => {try {const u = new URL(s); return ["http:", "https:"].includes(u.protocol) ? u.href : null;} catch {return null;}};
const comparisonLink = () => {const url = new URL(location.href); url.hash = "benchmark"; return url.href;};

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
  for (const id of [...galleryControls, ...curveControls, "layout"]) {
    const value = $(id).value.trim();
    value ? url.searchParams.set(id, value) : url.searchParams.delete(id);
  }
  url.searchParams.set("compare", [...selected].join(","));
  if (picked.size) url.searchParams.set("picked", [...picked].join(","));
  else url.searchParams.delete("picked");
  if (codingProtocol === "entropy-payload") url.searchParams.delete("protocol");
  else url.searchParams.set("protocol",codingProtocol);
  history.replaceState(history.state, "", url);
  if (!$("comparison-url").hidden) $("comparison-url").value = comparisonLink();
}
function sectionFromHash() {return location.hash === "#models" ? "models" : "benchmark";}
function markSection(id) {
  document.querySelectorAll("[data-view]").forEach((a) => {
    if (a.dataset.view === id) a.setAttribute("aria-current", "location");
    else a.removeAttribute("aria-current");
  });
}
function showSection(top) {
  $("comparison-url").hidden = true;
  currentView = sectionFromHash();
  markSection(currentView);
  requestAnimationFrame(() => {
    if (Number.isFinite(top)) window.scrollTo({top,behavior:"instant"});
    else $(currentView).scrollIntoView({block:"start",behavior:"instant"});
  });
}
function navigateSection(id, newEntry = false, returnTop = window.scrollY) {
  history.replaceState({...history.state,scrollY:returnTop}, "");
  if (newEntry || location.hash !== "#"+id) history.pushState(null, "", "#"+id);
  showSection();
}
function updateTrayVisibility() {
  const visible = picked.size > 0 && galleryInView;
  $("compare-tray").hidden = !visible;
  document.body.classList.toggle("has-comparison",visible);
}
function restoreURL() {
  const params = new URL(location.href).searchParams;
  for (const id of [...galleryControls, ...curveControls, "layout"]) {
    const value = params.get(id) ?? urlDefaults[id];
    $(id).value = $(id).tagName === "INPUT" || [...$(id).options].some((o) => o.value === value) ? value : urlDefaults[id];
  }
  if (!["cards","table"].includes($("layout").value)) $("layout").value = "cards";
  const choices = methodGroups.map((g) => presentation(g).plotted).filter(Boolean);
  const requested = (params.get("picked") || "").split(",").filter((id) => choices.some((m) => m.id === id));
  const protocol = requested.length ? kodakCurve(catalog.models.find((m) => m.id === requested[0])).protocol : null;
  picked = new Set(requested.filter((id) => kodakCurve(catalog.models.find((m) => m.id === id)).protocol === protocol));
  syncProtocol(params.get("protocol") || "entropy-payload");
  selected = params.has("compare") ? new Set(params.get("compare").split(",").filter(Boolean)) : new Set(eligible().slice(0,4).map((m) => m.id));
}
function resetGallery() {
  galleryControls.forEach((id) => $(id).value = id === "sort" ? "newest" : "");
  renderCards(); remember();
}
function focusGalleryLayout() {
  document.querySelector(`[data-layout="${$("layout").value}"]`).focus({preventScroll:true});
}
function presentation(group) {
  const scored = group.models.find((m) => m.bdRate);
  const m = scored || group.models.find((m) => m.objective === "mse") || group.models[0];
  const plotted = scored || group.models.find((m) => m.objective === "mse" && m.curves.length) || group.models.find((m) => m.curves.length);
  return {m, plotted, parameterModels:scored ? [m] : group.models};
}
function parameterValues(models) {
  return models.flatMap((m) => typeof m.parameters === "number" ? [m.parameters] : Object.values(m.parameters || {})).filter(Number.isFinite);
}
function galleryGroups() {
  const terms = $("search").value.trim().toLowerCase().split(/\s+/).filter(Boolean), status = $("status").value;
  const groups = methodGroups.filter((group) => {
    const text = `${group.models.map((m) => `${methodName(m)} ${m.paperTitle} ${m.release}`).join(" ")} ${family(presentation(group).m)}`.toLowerCase();
    return terms.every((term) => text.includes(term)) && (!status || evaluationStatus(presentation(group).m)[0] === status);
  });
  const mode = $("sort").value;
  if (mode !== "newest") groups.sort((a,b) => {
    const pa = presentation(a), pb = presentation(b);
    const byName = methodName(pa.m).localeCompare(methodName(pb.m));
    if (mode === "name") return byName;
    const av = mode === "bd-rate" ? pa.m.bdRate?.percent : Math.max(...parameterValues(pa.parameterModels));
    const bv = mode === "bd-rate" ? pb.m.bdRate?.percent : Math.max(...parameterValues(pb.parameterModels));
    if (!Number.isFinite(av)) return Number.isFinite(bv) ? 1 : byName;
    if (!Number.isFinite(bv)) return -1;
    return av-bv || byName;
  });
  return groups;
}
function parameterText(models) {
  const values = parameterValues(models);
  if (!values.length) return "";
  const min = Math.min(...values)/1e6, max = Math.max(...values)/1e6;
  return min === max ? min.toFixed(2) : `${min.toFixed(2)}–${max.toFixed(2)}`;
}
function evaluationStatus(model) {
  if (["complete", "complete-with-rate-exceptions", "actual-only"].includes(model.coverageStatus) && model.curves.length) return ["evaluated", "Evaluated"];
  if (model.coverageStatus === "partial-card") return ["partial", "Partial"];
  if (!model.checkpointCount) return ["weights", "No weights"];
  return ["review", "Needs review"];
}
function resourceLinks(m, plotted) {
  return `<div class="card-links">${safeURL(m.paper) ? `<a href="${esc(safeURL(m.paper))}" aria-label="${esc(methodName(m))} paper" target="_blank" rel="noopener noreferrer">Paper</a>` : ""}${safeURL(m.implementation) ? `<a href="${esc(safeURL(m.implementation))}" aria-label="${esc(methodName(m))} code" target="_blank" rel="noopener noreferrer">Code</a>` : ""}${plotted ? `<button aria-label="${esc(methodName(m))} R-D curve" data-compare="${esc(plotted.id)}">R-D curve</button>` : ""}</div>`;
}
function cardMarkup(group) {
  const {m, plotted, parameterModels} = presentation(group);
  const parameters = parameterText(parameterModels);
  const [status, statusLabel] = evaluationStatus(m);
  const value = m.bdRate?.percent;
  const variant = family(m) !== methodName(m) ? family(m) : "";
  return `<article class="card" data-method="${esc(group.key)}" data-model="${esc(m.id)}">
    <div class="card-heading"><div class="card-meta"><span class="publication">${esc(m.release)}</span><span class="status-badge status-${status}">${statusLabel}</span></div><h3 class="family">${esc(methodName(m))}</h3></div>
    <p class="paper-title">${esc(m.paperTitle)}</p>
    <div class="card-performance">
      ${variant ? `<p class="measurement-variant">${esc(variant)}</p>` : ""}
      <dl class="card-metrics">
        <div><dt>BD-rate</dt><dd class="bd-rate ${Number.isFinite(value) ? value < 0 ? "savings" : "increase" : "unavailable"}">${Number.isFinite(value) ? `${value > 0 ? "+" : ""}${value.toFixed(2)}<span>%</span>` : "—"}</dd></div>
        ${parameters ? `<div class="parameter-metric"><dt>Parameters</dt><dd class="${parameters.includes("–") ? "parameter-range" : ""}">${esc(parameters)}<span>M</span></dd></div>` : ""}
      </dl>
    </div>
    ${resourceLinks(m, plotted)}
  </article>`;
}
function tableMarkup(group) {
  const {m, plotted, parameterModels} = presentation(group), [status, label] = evaluationStatus(m);
  const value = m.bdRate?.percent, parameters = parameterText(parameterModels);
  const name = family(m) === m.method ? methodName(m) : family(m);
  return `<tr data-method="${esc(group.key)}" data-model="${esc(m.id)}">
    <td>${plotted ? `<label class="table-choice"><input type="checkbox" data-pick="${esc(plotted.id)}" aria-label="Compare ${esc(name)}" /></label>` : "—"}</td>
    <th scope="row">${esc(name)}</th><td>${esc(m.release)}</td><td><span class="status-badge status-${status}">${label}</span></td>
    <td><span class="bd-rate ${Number.isFinite(value) ? value < 0 ? "savings" : "increase" : "unavailable"}">${Number.isFinite(value) ? `${value > 0 ? "+" : ""}${value.toFixed(2)}%` : "—"}</span></td>
    <td>${parameters ? `${esc(parameters)}M` : "—"}</td><td>${resourceLinks(m,plotted)}</td></tr>`;
}
function renderCards() {
  const visible = galleryGroups(), layout = $("layout").value;
  $("result-count").textContent = `${visible.length} ${visible.length === 1 ? "method" : "methods"}`;
  $("measurement-context").hidden = !visible.length;
  $("no-models").hidden = visible.length > 0;
  $("cards").hidden = layout !== "cards" || !visible.length;
  $("model-table-wrap").hidden = layout !== "table" || !visible.length;
  document.querySelectorAll("[data-layout]").forEach((button) => button.setAttribute("aria-pressed",String(button.dataset.layout === layout)));
  $("cards").innerHTML = visible.map(cardMarkup).join("");
  $("model-rows").innerHTML = visible.map(tableMarkup).join("");
  updateComparison();
}
function kodakCurve(model) {return model?.curves.find((c) => c.dataset === "Kodak");}
function updateComparison() {
  const models = [...picked].map((id) => catalog.models.find((m) => m.id === id));
  const protocol = models.length ? kodakCurve(models[0]).protocol : null;
  $("model-rows").querySelectorAll("[data-pick]").forEach((input) => {
    const model = catalog.models.find((m) => m.id === input.dataset.pick);
    input.checked = picked.has(model.id);
    input.disabled = Boolean(protocol && kodakCurve(model).protocol !== protocol);
    input.closest("label").title = input.disabled ? "Compare different rate definitions separately." : "";
    input.closest("tr").classList.toggle("is-picked",input.checked);
  });
  $("compare-count").textContent = `${models.length} selected`;
  $("compare-picks").innerHTML = models.map((m) => `<button data-remove-pick="${esc(m.id)}" aria-label="Remove ${esc(family(m))} from comparison">${esc(family(m))}<span aria-hidden="true">×</span></button>`).join("");
  updateTrayVisibility();
}
function openComparison(models) {
  if (!models.length) return;
  const returnTop = window.scrollY;
  const curve = kodakCurve(models[0]) || models[0].curves[0];
  $("dataset").value = curve.dataset;
  $("curve-objective").value = models[0].objective;
  $("rate").value = "bpp";
  $("metric").value = "psnr";
  syncProtocol(curve.protocol);
  $("method-search").value = "";
  selected = new Set(models.map((m) => m.id));
  renderExplorer();
  navigateSection("benchmark",true,returnTop);
  remember();
  requestAnimationFrame(() => $("explorer-heading").focus({preventScroll:true}));
}
function openCurve(model) {openComparison([model]);}
async function copyLink() {
  remember();
  const url = comparisonLink();
  try {
    await navigator.clipboard.writeText(url);
    $("comparison-url").hidden = true;
    $("copy-link").textContent = "Copied";
    setTimeout(() => $("copy-link").textContent = "Copy link",1800);
  } catch {
    $("copy-link").textContent = "Copy link";
    $("comparison-url").hidden = false;
    $("comparison-url").value = url;
    $("comparison-url").focus(); $("comparison-url").select();
  }
}
function matchingCurve(m, protocol = codingProtocol) {
  if (m.objective !== $("curve-objective").value) return undefined;
  return m.curves.find((c) => c.dataset === $("dataset").value &&
    (protocol === null || c.protocol === protocol) &&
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
  const terms = $("method-search").value.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const options = [...$("curve-models").querySelectorAll(".curve-option")];
  options.forEach((option) => option.hidden = !terms.every((term) => option.dataset.search.includes(term)));
  const visible = options.filter((option) => !option.hidden).length;
  $("no-methods").hidden = visible > 0 || options.length === 0;
  $("select-all").textContent = terms.length ? "Select matches" : "Select all";
  $("select-all").disabled = visible === 0;
}
function renderExplorer(contextChanged = false) {
  selected = new Set([...selected].flatMap((id) => {
    const previous = catalog.models.find((m) => m.id === id && m.curves.length);
    if (!previous) return [];
    if (!contextChanged || previous.objective === $("curve-objective").value) return [id];
    const counterparts = catalog.models.filter((m) => m.curves.length && m.objective === $("curve-objective").value &&
      m.publicationGroup === previous.publicationGroup && family(m) === family(previous));
    return [counterparts.length === 1 ? counterparts[0].id : id];
  }));
  let available = eligible();
  if (contextChanged && !available.some((m) => selected.has(m.id))) {
    const remaining = catalog.models.find((m) => selected.has(m.id) && matchingCurve(m,null));
    if (remaining) {syncProtocol(matchingCurve(remaining,null).protocol); available = eligible();}
  }
  $("curve-models").innerHTML = available.map((m) => `<label class="curve-option" data-search="${esc(`${family(m)} ${m.id} ${m.name} ${m.release} ${m.paperTitle || ""}`.toLowerCase())}"><input type="checkbox" value="${esc(m.id)}" ${selected.has(m.id) ? "checked" : ""}><svg class="swatch" viewBox="0 0 18 8" aria-hidden="true"><line x1="0" x2="18" y1="4" y2="4" stroke="${color(m)}" stroke-width="3" stroke-dasharray="${pattern(m)}"/></svg><span>${esc(family(m))}</span></label>`).join("") || "<p>No curves for this selection.</p>";
  filterMethods();
  $("curve-models").querySelectorAll("input").forEach((input) => input.addEventListener("change", () => {
    input.checked ? selected.add(input.value) : selected.delete(input.value);
    draw(); remember();
  }));
  draw();
}
function draw() {
  dismissPoint = () => {};
  const models = eligible().filter((m) => selected.has(m.id)), metric = $("metric").value, rate = $("rate").value;
  const curves = models.map((m) => ({m, points:matchingCurve(m).points, color:color(m)}));
  $("chart-legend").innerHTML = curves.map(({m, color}) => `<span><svg class="swatch" viewBox="0 0 18 8" aria-hidden="true"><line x1="0" x2="18" y1="4" y2="4" stroke="${color}" stroke-width="3" stroke-dasharray="${pattern(m)}"/></svg>${esc(family(m))}</span>`).join("");
  rows = curves.flatMap((c) => c.points.map((p) => ({...p, method:family(c.m), id:c.m.id})));
  $("selection-count").textContent = models.length === selected.size ? `${models.length} selected` : `${models.length} of ${selected.size} shown`;
  $("chart-title").textContent = $("dataset").value;
  $("chart-caption").textContent = rate === "estimated_bpp" ? "Estimated rate" : codingProtocol === "entropy-payload" ? "Entropy payload" : "Full-file rate";
  $("point-detail").textContent = "";
  $("download-csv").disabled = !rows.length;
  $("chart").classList.toggle("is-empty",!rows.length);
  if (!rows.length) {$("chart").textContent = selected.size ? "No results for the selected methods in this view." : "Select a method"; return;}
  const measuredWidth = $("chart").clientWidth;
  if (!measuredWidth) return;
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
      svg += `<g class="plot-point" tabindex="-1" role="button" aria-label="${esc(label)}" data-point="${index}" transform="translate(${x(p[rate])} ${y(p[metric])})" style="color:${c.color}"><circle class="point-hit" r="14" fill="transparent"/><circle class="point-dot" r="4" fill="white" stroke="${c.color}" stroke-width="2"/></g>`;
    });
  });
  $("chart").innerHTML = svg+"</svg>";
  const plotted = [...$("chart").querySelectorAll("[data-point]")];
  let activePoint = null, tabStop = plotted[0];
  tabStop?.setAttribute("tabindex","0");
  const showPoint = (point) => {
    if (point === activePoint) return;
    activePoint?.classList.remove("is-active");
    activePoint = point;
    point?.classList.add("is-active");
    if (point) {
      const row = rows[Number(point.dataset.point)];
      $("point-detail").innerHTML = `<strong>${esc(row.method)} · ${esc(row.operatingPoint || row.label)}</strong> <span>${row[rate].toFixed(4)} bpp · ${metric === "psnr" ? `${row.psnr.toFixed(2)} dB` : `MS-SSIM ${row.ms_ssim.toFixed(6)}`}${row.rateWarning ? " · Rate difference" : ""}</span>`;
      const panel = $("point-detail").offsetParent.getBoundingClientRect(), target = point.getBoundingClientRect();
      const detail = $("point-detail").getBoundingClientRect();
      const px = target.x + target.width/2 - panel.x, py = target.y + target.height/2 - panel.y;
      const left = Math.max(12,Math.min(px + 16,panel.width - detail.width - 12));
      const above = py - detail.height - 16;
      const top = Math.max(12,Math.min(above >= 12 ? above : py + 16,panel.height - detail.height - 12));
      $("point-detail").style.left = `${left}px`;
      $("point-detail").style.top = `${top}px`;
    } else $("point-detail").textContent = "";
  };
  dismissPoint = () => showPoint(null);
  plotted.forEach((point) => {
    const show = () => {
      if (tabStop !== point) {
        tabStop?.setAttribute("tabindex","-1");
        point.setAttribute("tabindex","0");
        tabStop = point;
      }
      showPoint(point);
    };
    point.addEventListener("focus",show);
    point.addEventListener("blur",() => {if (activePoint === point) showPoint(null);});
    point.addEventListener("keydown",(e) => {
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      const index = plotted.indexOf(point);
      const target = e.key === "Home" ? plotted[0] : e.key === "End" ? plotted.at(-1) :
        e.key === "ArrowLeft" ? plotted[Math.max(0,index-1)] : e.key === "ArrowRight" ? plotted[Math.min(plotted.length-1,index+1)] : null;
      if (target) {e.preventDefault(); target.focus(); showPoint(target);}
      else if (e.key === "Enter" || e.key === " ") {e.preventDefault(); show();}
    });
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
    patterns = new Map(plotted.map((m) => {
      const group = m.publicationGroup || m.family, index = groups.indexOf(group);
      const siblings = plotted.filter((n) => (n.publicationGroup || n.family) === group && n.objective === m.objective);
      const style = Math.floor(index/palette.length) + 2*siblings.indexOf(m);
      return [m.id,["", "7 3", "2 3", "8 3 2 3"][style % 4]];
    }));
    const grouped = new Map();
    catalog.models.forEach((m) => {if (!grouped.has(m.method)) grouped.set(m.method,[]); grouped.get(m.method).push(m);});
    methodGroups = [...grouped].map(([key,models]) => ({key,models}));
    document.querySelector(".skip-link").addEventListener("click",(event) => {
      event.preventDefault();
      $("main").focus({preventScroll:true});
      window.scrollTo({top:0,behavior:"instant"});
    });
    document.querySelectorAll("[data-view], .brand").forEach((link) => link.addEventListener("click",(event) => {
      if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      navigateSection(link.hash.slice(1));
    }));
    new IntersectionObserver(([entry]) => {
      galleryInView = entry.isIntersecting;
      markSection(galleryInView ? "models" : "benchmark");
      updateTrayVisibility();
    },{rootMargin:"-150px 0px -100px 0px"}).observe($("models"));
    $("models").addEventListener("click",(event) => {
      const button = event.target.closest("[data-compare]");
      if (button) openCurve(catalog.models.find((m) => m.id === button.dataset.compare));
    });
    options("dataset",[...new Set(curves.map((c) => c.dataset))].sort(),"Kodak");
    options("curve-objective",[...new Set(plotted.map((m) => m.objective))].sort(),"mse");
    syncProtocol("entropy-payload");
    urlDefaults = Object.fromEntries([...galleryControls,...curveControls,"layout"].map((id) => [id,$(id).value]));
    restoreURL();
    galleryControls.forEach((id) => $(id).addEventListener("input",() => {renderCards(); remember();}));
    document.querySelectorAll("[data-layout]").forEach((button) => button.addEventListener("click",() => {$("layout").value = button.dataset.layout; renderCards(); remember();}));
    $("model-rows").addEventListener("change",(event) => {
      const input = event.target.closest("[data-pick]");
      if (!input || input.disabled) return;
      input.checked ? picked.add(input.dataset.pick) : picked.delete(input.dataset.pick);
      updateComparison(); remember();
    });
    $("compare-picks").addEventListener("click",(event) => {
      const button = event.target.closest("[data-remove-pick]");
      if (!button) return;
      picked.delete(button.dataset.removePick); updateComparison(); remember();
      if (picked.size) $("open-comparison").focus();
      else focusGalleryLayout();
    });
    $("clear-picks").addEventListener("click",() => {picked.clear(); updateComparison(); remember(); focusGalleryLayout();});
    $("open-comparison").addEventListener("click",() => openComparison([...picked].map((id) => catalog.models.find((m) => m.id === id))));
    $("copy-link").addEventListener("click",copyLink);
    $("reset").addEventListener("click",resetGallery); $("empty-reset").addEventListener("click",resetGallery);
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
    document.addEventListener("keydown",(event) => {if (event.key === "Escape") dismissPoint();});
    window.addEventListener("hashchange",() => {if (currentView !== sectionFromHash()) showSection();});
    window.addEventListener("popstate",(event) => {restoreURL(); renderCards(); renderExplorer(); showSection(event.state?.scrollY);});
    new ResizeObserver(([entry]) => {
      if (entry.contentRect.width && Math.abs(entry.contentRect.width-lastChartWidth) > .5) requestAnimationFrame(draw);
    }).observe($("chart"));
    renderCards(); renderExplorer(); showSection(location.hash ? undefined : 0);
  } catch (error) {
    $("error").hidden = false;
    $("error").textContent = "Could not load the catalog. Please reload.";
    console.error(error);
  }
}
init();
