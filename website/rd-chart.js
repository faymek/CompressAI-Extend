"use strict";
const RDChart = (() => {
  let pending = null, rendering = false, dismiss = () => {};
  async function enqueue(job) {
    pending = job;
    if (rendering) return;
    rendering = true;
    try {
      while (pending) {const next = pending; pending = null; await next();}
    } finally {rendering = false;}
  }
  const escape = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"})[c]);
  function clearPointers(chart) {
    for (const key of ["onpointermove","onpointerleave","onpointerdown","onpointerup","onpointercancel","onclick"]) chart[key] = null;
  }
  function clear(chart, message) {
    dismiss();
    clearPointers(chart);
    if (chart.data) Plotly.purge(chart);
    chart.textContent = message;
    dismiss = () => {};
  }
  async function paint(chart, curves, rows, {rate, metric, context, title}) {
    const width = chart.clientWidth, compact = width < 500;
    if (!width) return;
    dismiss();
    clearPointers(chart);
    if (chart.removeAllListeners) {
      chart.removeAllListeners("plotly_afterplot");
      chart.removeAllListeners("plotly_relayouting");
    }
    if (!chart.data) chart.textContent = "";
    const traces = curves.map(({m, points, color, name, dash}) => {
      const sorted = [...points].sort((a,b) => a[rate]-b[rate]);
      return {type:"scatter",mode:"lines+markers",name,
        x:sorted.map((p) => p[rate]),y:sorted.map((p) => p[metric]),
        customdata:sorted.map((p) => rows.findIndex((r) => r.id === m.id && r.label === p.label)),
        line:{color,width:2.5,dash:dash || "solid"},
        marker:{color:"#fff",size:8,line:{color,width:2}},hoverinfo:"skip"};
    });
    const bounded = metric === "ms_ssim";
    const previous = chart._fullLayout, preserve = previous && chart.dataset.rdContext === context;
    const view = (axis) => preserve && !previous[axis].autorange ? {autorange:false,range:[...previous[axis].range]} : {};
    const filename = "compressai-extend-"+context.replace(/[^a-z0-9]+/gi,"-").toLowerCase();
    const download = {
      name:"Download plot as a PNG",icon:Plotly.Icons.camera,
      click:async (graph) => {
        const copy = document.createElement("div");
        copy.style.cssText = "position:fixed;left:-10000px;top:0;width:1200px";
        document.body.append(copy);
        const legendRows = Math.ceil(curves.length/5);
        try {
          await Plotly.newPlot(copy,structuredClone(graph.data),{
            ...structuredClone(graph.layout),width:1200,height:720+legendRows*28,
            title:{text:title,font:{size:17}},showlegend:true,
            legend:{orientation:"h",x:0,y:-.15},
            margin:{l:80,r:40,t:75,b:80+legendRows*28}
          },{staticPlot:true});
          await Plotly.downloadImage(copy,{format:"png",filename,scale:2});
        } finally {Plotly.purge(copy); copy.remove();}
      }
    };
    const reset = {name:"Reset axes",icon:Plotly.Icons.home,click:(graph) => Plotly.relayout(graph,{
      "xaxis.autorange":true,"yaxis.autorange":true,dragmode:"pan"
    })};
    await Plotly.react(chart,traces,{
      width,height:compact ? 360 : 440,margin:{l:56,r:18,t:48,b:56},
      paper_bgcolor:"#fff",plot_bgcolor:"#fff",
      font:{family:"Inter, ui-sans-serif, system-ui, sans-serif",size:12,color:"#6b6e66"},
      showlegend:false,dragmode:preserve ? previous.dragmode : "pan",uirevision:context,
      xaxis:{title:{text:(rate === "bpp" ? "Actual rate" : "Estimated rate")+" (bpp)",standoff:14},
        rangemode:"tozero",autorange:true,zeroline:false,gridcolor:"#ecece6",nticks:compact ? 4 : 6,...view("xaxis")},
      yaxis:{title:{text:bounded ? "MS-SSIM" : "PSNR (dB)",standoff:12},autorange:true,
        ...(bounded ? {minallowed:0,maxallowed:1,autorangeoptions:{clipmin:0,clipmax:1}} : {}),
        zeroline:false,gridcolor:"#ecece6",nticks:compact ? 5 : 6,...view("yaxis")},
      modebar:{bgcolor:"#fff",color:"#6b6e66",activecolor:"#ad4425"}
    },{
      displayModeBar:true,displaylogo:false,scrollZoom:true,doubleClick:"autosize",
      modeBarButtons:[["pan2d","zoom2d"],["zoomIn2d","zoomOut2d","autoScale2d",reset],[download]],
      showTips:false
    });
    chart.dataset.rdContext = context;
    const detail = document.getElementById("point-detail");
    let remembered = 0;
    function bind() {
      detail.textContent = "";
      const plotted = [];
      chart.querySelectorAll(".scatterlayer .trace").forEach((trace, index) => {
        const curve = curves[index];
        const line = trace.querySelector(".js-line");
        if (line) {
          line.dataset.model = curve.m.id;
          line.setAttribute("stroke",curve.color);
          line.setAttribute("stroke-dasharray",curve.dash);
        }
        trace.querySelectorAll(".point").forEach((point, i) => {
          const rowIndex = traces[index].customdata[i], row = rows[rowIndex];
          point.classList.add("plot-point");
          point.classList.remove("is-active");
          point.dataset.point = rowIndex;
          point.style.color = curve.color;
          point.setAttribute("role","button");
          point.setAttribute("aria-label",`${row.method}, ${row.operatingPoint || row.label}: ${row[rate].toFixed(6)} bpp, ${row.psnr.toFixed(4)} dB, MS-SSIM ${row.ms_ssim.toFixed(6)}, ${row.images} images${row.rateWarning ? "; accepted estimated/actual rate difference" : ""}`);
          point.setAttribute("tabindex",rowIndex === remembered ? "0" : "-1");
          plotted.push(point);
        });
      });
      const svg = chart.querySelector("svg.main-svg");
      svg?.classList.add("rd-plot");
      svg?.setAttribute("viewBox",`0 0 ${chart._fullLayout.width} ${chart._fullLayout.height}`);
      chart.querySelectorAll(".xtick text").forEach((e) => e.dataset.axis = "x");
      chart.querySelectorAll(".ytick text").forEach((e) => e.dataset.axis = "y");
      if (!plotted.some((p) => p.tabIndex === 0)) plotted[0]?.setAttribute("tabindex","0");
      let active = null;
      const show = (point) => {
        if (active === point) return;
        active?.classList.remove("is-active");
        active = point;
        point?.classList.add("is-active");
        if (!point) {detail.textContent = ""; return;}
        const row = rows[Number(point.dataset.point)];
        detail.innerHTML = `<strong>${escape(row.method)} · ${escape(row.operatingPoint || row.label)}</strong> <span>${row[rate].toFixed(4)} bpp · ${metric === "psnr" ? `${row.psnr.toFixed(2)} dB` : `MS-SSIM ${row.ms_ssim.toFixed(6)}`}${row.rateWarning ? " · Rate difference" : ""}</span>`;
        const panel = detail.offsetParent.getBoundingClientRect(), target = point.getBoundingClientRect(), box = detail.getBoundingClientRect();
        const x = target.x+target.width/2-panel.x, y = target.y+target.height/2-panel.y;
        detail.style.left = Math.max(12,Math.min(x+16,panel.width-box.width-12))+"px";
        const above = y-box.height-16;
        detail.style.top = Math.max(12,Math.min(above >= 12 ? above : y+16,panel.height-box.height-12))+"px";
      };
      dismiss = () => show(null);
      plotted.forEach((point, index) => {
        point.onfocus = () => {
          plotted.forEach((p) => p.setAttribute("tabindex",p === point ? "0" : "-1"));
          remembered = Number(point.dataset.point);
          show(point);
        };
        point.onblur = () => {if (active === point) show(null);};
        point.onkeydown = (e) => {
          if (e.altKey || e.ctrlKey || e.metaKey) return;
          const target = e.key === "Home" ? plotted[0] : e.key === "End" ? plotted.at(-1) :
            e.key === "ArrowLeft" ? plotted[Math.max(0,index-1)] : e.key === "ArrowRight" ? plotted[Math.min(plotted.length-1,index+1)] : null;
          if (target) {e.preventDefault(); target.focus({preventScroll:true}); show(target);}
          else if (e.key === "Enter" || e.key === " ") {e.preventDefault(); show(point);}
        };
      });
      const nearest = (event) => {
        if (event.buttons) {show(null); return;}
        const bounds = chart.getBoundingClientRect(), layout = chart._fullLayout, area = layout._size;
        const x = event.clientX-bounds.left-area.l, y = event.clientY-bounds.top-area.t;
        if (x<0 || x>area.w || y<0 || y>area.h) {show(null); return;}
        let found = null, distance = event.pointerType === "touch" ? 225 : Infinity;
        plotted.forEach((point) => {
          const row = rows[Number(point.dataset.point)], px = layout.xaxis.l2p(row[rate]), py = layout.yaxis.l2p(row[metric]);
          if (px<0 || px>area.w || py<0 || py>area.h) return;
          const delta = (px-x)**2+(py-y)**2;
          if (delta<distance) {found=point; distance=delta;}
        });
        show(found);
      };
      chart.onpointermove = (event) => {if (event.pointerType !== "touch") nearest(event);};
      chart.onpointerleave = (event) => {if (event.pointerType !== "touch") show(null);};
      let touchStart = null;
      chart.onpointerdown = (event) => {
        touchStart = event.pointerType === "touch" ? {x:event.clientX,y:event.clientY} : null;
        show(null);
      };
      chart.onpointerup = (event) => {
        if (touchStart && Math.hypot(event.clientX-touchStart.x,event.clientY-touchStart.y)<6) nearest(event);
        touchStart = null;
      };
      chart.onpointercancel = () => {touchStart = null;};
      chart.onclick = (event) => {if (event.clientX || event.clientY) nearest(event);};
    }
    chart.removeAllListeners("plotly_afterplot");
    chart.removeAllListeners("plotly_relayouting");
    chart.on("plotly_afterplot",bind);
    chart.on("plotly_relayouting",() => dismiss());
    bind();
  }
  return {render:(...args) => enqueue(() => paint(...args)),clear:(...args) => enqueue(() => clear(...args)),dismiss:() => dismiss()};
})();
