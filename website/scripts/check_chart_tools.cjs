const assert = require("node:assert/strict");
const fs = require("node:fs/promises");

module.exports = async function checkChartTools({browser, baseURL, output, errors}) {
  const page = await browser.newPage({viewport:{width:1440,height:1000}});
  page.on("pageerror",(error) => errors.push(error.message));
  await page.goto(baseURL+"?compare=tinylic-mse#benchmark");
  await page.waitForSelector(".plot-point");
  const tool = (name) => page.locator(`.modebar-btn[data-title="${name}"]`);
  const range = () => page.locator("#chart").evaluate((g) => [...g._fullLayout.xaxis.range]);
  const span = (r) => r[1]-r[0];
  const waitSpan = (width, smaller) => page.waitForFunction(({width, smaller}) => {
    const r = document.querySelector("#chart")._fullLayout.xaxis.range;
    return smaller ? r[1]-r[0]<width : r[1]-r[0]>width;
  },{width,smaller});
  const original = await range();
  await tool("Zoom in").click();
  await waitSpan(span(original)*.8,true);
  const zoomed = await range();
  await tool("Zoom out").click();
  await waitSpan(span(zoomed)*1.2,false);
  const area = await page.locator("#chart").evaluate((g) => {
    const r = g.getBoundingClientRect(), s = g._fullLayout._size;
    return {x:r.x+s.l,y:r.y+s.t,w:s.w,h:s.h};
  });
  const beforeWheel = await range();
  await page.mouse.move(area.x+area.w*.5,area.y+area.h*.5);
  await page.mouse.wheel(0,-300);
  await waitSpan(span(beforeWheel)*.95,true);
  const wheel = await range();
  await tool("Pan").click();
  const beforePan = await range();
  await page.mouse.move(area.x+area.w*.5,area.y+area.h*.5);
  await page.mouse.down();
  await page.mouse.move(area.x+area.w*.65,area.y+area.h*.55,{steps:12});
  await page.mouse.up();
  await page.waitForFunction((x) => Math.abs(document.querySelector("#chart")._fullLayout.xaxis.range[0]-x)>.01,beforePan[0]);
  const panned = await range();
  assert.ok(Math.abs(span(panned)-span(beforePan))<1e-6,"Panning preserves scale");
  await tool("Zoom").click();
  const beforeBox = await range();
  await page.mouse.move(area.x+area.w*.2,area.y+area.h*.2);
  await page.mouse.down();
  await page.mouse.move(area.x+area.w*.75,area.y+area.h*.8,{steps:12});
  await page.mouse.up();
  await waitSpan(span(beforeBox)*.7,true);
  const box = await range();
  await page.locator('#curve-models input[value="glic-mse"]').check();
  await page.waitForSelector('.js-line[data-model="glic-mse"]');
  assert.deepEqual(await range(),box,"Adding a curve preserves the inspected range");
  await tool("Reset axes").click();
  await waitSpan(span(box)*1.3,false);
  const reset = await range();
  await tool("Zoom in").click();
  await tool("Autoscale").click();
  await waitSpan(span(reset)*.95,false);
  await page.evaluate(() => {
    const download = Plotly.downloadImage;
    Plotly.downloadImage = function(g, options) {
      window.exportSnapshot = {names:g.data.map((x) => x.name),title:g.layout.title.text,legend:g.layout.showlegend};
      return download(g,options);
    };
  });
  const pending = page.waitForEvent("download");
  await tool("Download plot as a PNG").click();
  const download = await pending, bytes = await fs.readFile(await download.path());
  assert.equal(bytes.subarray(0,8).toString("hex"),"89504e470d0a1a0a");
  const exported = await page.evaluate(() => window.exportSnapshot);
  assert.deepEqual(exported,{names:["GLIC","TinyLIC"],title:"Kodak · MSE · PSNR · Entropy payload",legend:true});
  await tool("Zoom in").click();
  const inspected = await range();
  const widths = [];
  for (const width of [320,360,390,768,1024,1440]) {
    await page.setViewportSize({width,height:1000});
    await page.waitForFunction(() => {const g = document.querySelector("#chart"); return g._fullLayout.width===g.clientWidth;});
    assert.deepEqual(await range(),inspected,"Resize preserves the current scale");
    const layout = await page.evaluate(() => {
      const g = document.querySelector("#chart").getBoundingClientRect(), t = document.querySelector(".modebar").getBoundingClientRect();
      return {width:innerWidth,overflow:document.documentElement.scrollWidth>innerWidth,
        toolbarInside:t.left>=g.left && t.right<=g.right+1,
        metricsOverflow:[...document.querySelectorAll(".card dd")].some((e) => e.scrollWidth>e.clientWidth+1)};
    });
    assert.equal(layout.overflow,false);
    assert.equal(layout.toolbarInside,true);
    assert.equal(layout.metricsOverflow,false);
    widths.push(layout);
  }
  await fs.writeFile(output+"/chart-tools.json",JSON.stringify({original,zoomed,wheel,panned,box,reset,exported,widths},null,2));
  await page.locator("#clear-curves").click();
  await page.locator("#chart").hover();
  assert.equal(await page.locator(".plot-point").count(),0);
  await page.close();
};
