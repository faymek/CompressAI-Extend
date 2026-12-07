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
const family = (m) => names[m.id] || methodNames[methodKey(m)] || methodKey(m) || m.family.toUpperCase().replace(/-/g, " ");
const methodKey = (m) => m.id.startsWith("mlicplus") ? "MLIC+" : m.method;
const methodName = (m) => methodNames[methodKey(m)] || methodKey(m);
const color = (m) => colors.get(m.publicationGroup || m.family);
const pattern = (m) => patterns.get(m.id);
const safeURL = (s) => {try {const u = new URL(s); return ["http:", "https:"].includes(u.protocol) ? u.href : null;} catch {return null;}};
const comparisonLink = () => {const url = new URL(location.href); url.hash = "benchmark"; return url.href;};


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
  $("result-count").textContent = `${visible.length} results`;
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
  if (!rows.length) {RDChart.clear($("chart"),selected.size ? "No results for the selected methods in this view." : "Select a method"); return;}
  const measuredWidth = $("chart").clientWidth;
  if (!measuredWidth) return;
  lastChartWidth = measuredWidth;
  RDChart.render($("chart"),curves.map((c) => ({...c,name:family(c.m),dash:pattern(c.m)})),rows,{
    rate,metric,context:[$("dataset").value,$("curve-objective").value,metric,rate,codingProtocol].join("-"),
    title:[$("dataset").value,$("curve-objective").value.toUpperCase(),metric === "psnr" ? "PSNR" : "MS-SSIM",$("chart-caption").textContent].join(" · ")
  });
  dismissPoint = RDChart.dismiss;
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
    catalog.models.forEach((m) => {const key = methodKey(m); if (!grouped.has(key)) grouped.set(key,[]); grouped.get(key).push(m);});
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
      updateTrayVisibility();
    },{rootMargin:"-150px 0px -100px 0px"}).observe($("models"));
    let navigationFrame = false;
    window.addEventListener("scroll",() => {
      if (navigationFrame) return;
      navigationFrame = true;
      requestAnimationFrame(() => {
        markSection($("models").getBoundingClientRect().top < innerHeight*.45 ? "models" : "benchmark");
        navigationFrame = false;
      });
    },{passive:true});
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
