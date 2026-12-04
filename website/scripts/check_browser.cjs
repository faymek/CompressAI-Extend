const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const baseURL = process.env.PREVIEW_URL || "http://127.0.0.1:8765/";
const output = process.env.PREVIEW_OUTPUT || "/tmp/caext-gallery-ux";
function parseCSV(text) {
  const rows = []; let row = [], field = "", quoted = false;
  for (let i=0; i<text.length; i++) {
    const c = text[i];
    if (c === '"') { if (quoted && text[i+1] === '"') {field += '"'; i++;} else quoted = !quoted; }
    else if (!quoted && (c === "," || c === "\n")) {row.push(field); field = ""; if (c === "\n") {rows.push(row); row = [];}}
    else field += c;
  }
  row.push(field); rows.push(row); return rows;
}
async function checkProductFlow(browser, data, errors) {
  const page = await browser.newPage({viewport:{width:1440,height:900}});
  page.on('pageerror',e => errors.push(e.message));
  const base = baseURL;
  await page.goto(base);
  await page.waitForSelector('.card');
  await page.locator('#search').fill('  LALIC 2025 ');
  assert.equal(await page.locator('.card').count(),1);
  await page.locator('#search').fill('Chandelier 2022');
  assert.equal(await page.locator('.card').count(),1);
  await page.locator('#reset').click();

  for (const [mode,field] of [['bd-rate','bdRate'],['parameters','parameters']]) {
    await page.selectOption('#sort',mode);
    const ids = await page.locator('.card').evaluateAll(es => es.map(e => e.dataset.model));
    const values = ids.map(id => {
      const m = data.models.find(m => m.id === id);
      if (field === 'bdRate') return m.bdRate?.percent;
      const group = m.bdRate ? [m] : data.models.filter(x => x.method === m.method);
      return Math.max(...group.flatMap(x => typeof x.parameters === 'number' ? [x.parameters] : Object.values(x.parameters)));
    });
    const finite = values.filter(Number.isFinite);
    assert.deepEqual(finite,[...finite].sort((a,b) => a-b));
    if (field === 'bdRate') assert.ok(values.slice(finite.length).every(v => v === undefined));
  }
  await page.selectOption('#sort','bd-rate');
  await page.locator('[data-layout=table]').click();
  assert.ok(await page.locator('#cards').isHidden());
  assert.equal(await page.locator('#model-rows tr').count(),33);
  const allRows = await page.locator('#model-rows tr').evaluateAll(es => es.map(e => e.dataset.model));
  assert.deepEqual(allRows,await page.locator('.card').evaluateAll(es => es.map(e => e.dataset.model)));
  const tableValues = await page.locator('#model-rows tr').evaluateAll(es => es.map(e => [e.dataset.model,e.children[4].textContent,e.children[5].textContent]));
  const cardValues = await page.locator('.card').evaluateAll(es => es.map(e => [e.dataset.model,e.querySelector('.bd-rate').textContent,e.querySelector('.parameter-metric dd').textContent]));
  assert.deepEqual(tableValues,cardValues);

  const chosen = ['lalic-mse','tcm-small','cmic-mse'];
  for (const id of chosen) {
    const box = page.locator(`[data-pick="${id}"]`), node = await box.elementHandle();
    await box.check();
    assert.ok(await node.evaluate(e => e.isConnected));
    assert.ok(await box.evaluate(e => e === document.activeElement));
  }
  assert.equal(await page.locator('#compare-picks button').count(),3);
  assert.ok(await page.locator('[data-pick="qarv-base-mse"]').isDisabled());
  await page.locator('#search').fill('no-such-method');
  assert.equal(await page.locator('#model-rows tr').count(),0);
  assert.equal(await page.locator('#compare-picks button').count(),3);
  await page.locator('#reset').click();
  assert.equal(await page.locator('#layout').inputValue(),'table');
  await page.selectOption('#status','weights');
  assert.equal(await page.locator('#model-rows tr').count(),2);
  assert.equal(await page.locator('#compare-picks button').count(),3);
  await page.locator('#reset').click();
  await page.reload();
  await page.waitForSelector('#model-rows tr');
  assert.deepEqual(await page.locator('[data-pick]:checked').evaluateAll(es => es.map(e => e.dataset.pick).sort()),[...chosen].sort());
  await page.evaluate(() => window.scrollTo(0,0));
  await page.screenshot({path:output+'/table-checked.png'});

  await page.locator('[data-layout=cards]').click();
  assert.ok(await page.locator('#compare-tray').isVisible());
  await page.locator('#open-comparison').click();
  await page.waitForSelector('.plot-point');
  assert.ok(await page.locator('#compare-tray').isHidden());
  assert.deepEqual(await page.locator('#curve-models input:checked').evaluateAll(es => es.map(e => e.value).sort()),[...chosen].sort());
  assert.equal(await page.locator('#rate').inputValue(),'bpp');
  await page.goBack();
  await page.waitForFunction(() => !document.querySelector('#models').hidden);
  assert.equal(await page.locator('#compare-picks button').count(),3);
  assert.equal(await page.locator('#layout').inputValue(),'cards');
  await page.goForward();
  await page.waitForSelector('.plot-point');
  assert.ok(await page.locator('#models').isHidden());
  assert.deepEqual(await page.locator('#curve-models input:checked').evaluateAll(es => es.map(e => e.value).sort()),[...chosen].sort());

  await page.context().grantPermissions(['clipboard-read','clipboard-write'],{origin:new URL(base).origin});
  await page.bringToFront();
  await page.locator('#copy-link').click();
  assert.equal(await page.locator('#copy-link').textContent(),'Copied');
  const copied = await page.evaluate(() => navigator.clipboard.readText());
  const restored = await browser.newPage();
  restored.on('pageerror',e => errors.push(e.message));
  await restored.goto(copied);
  await restored.waitForSelector('.plot-point');
  assert.deepEqual(await restored.locator('#curve-models input:checked').evaluateAll(es => es.map(e => e.value).sort()),[...chosen].sort());
  await restored.close();
  await page.bringToFront();
  await page.evaluate(() => Object.defineProperty(navigator,'clipboard',{configurable:true,value:{writeText:() => Promise.reject(new Error('denied'))}}));
  await page.locator('#copy-link').click();
  assert.ok(await page.locator('#comparison-url').isVisible());
  assert.equal(await page.locator('#comparison-url').inputValue(),page.url());

  await page.locator('nav a[href="#models"]').click();
  await page.locator('[data-layout=table]').click();
  await page.locator('[data-remove-pick="lalic-mse"]').click();
  assert.equal(await page.locator('#compare-picks button').count(),2);
  await page.locator('#clear-picks').click();
  assert.ok(await page.locator('#compare-tray').isHidden());
  assert.ok(await page.locator('[data-pick="qarv-base-mse"]').isEnabled());
  await page.locator('[data-pick="qarv-base-mse"]').check();
  assert.ok(await page.locator('[data-pick="lalic-mse"]').isDisabled());
  await page.locator('#open-comparison').click();
  await page.waitForSelector('.plot-point');
  assert.equal(await page.locator('#chart-caption').textContent(),'Full-file rate');
  await page.selectOption('#rate','estimated_bpp');
  await page.locator('nav a[href="#models"]').click();
  await page.locator('#clear-picks').click();
  await page.locator('#model-rows tr[data-method="ScaleHyperprior"] [data-compare]').click();
  await page.waitForSelector('.plot-point');
  assert.equal(await page.locator('#rate').inputValue(),'bpp');
  assert.deepEqual(await page.locator('#curve-models input:checked').evaluateAll(es => es.map(e => e.value)),['bmshj2018-hyperprior']);

  const widths = [320,375,390,768,1024,1440];
  for (const width of widths) {
    await page.setViewportSize({width,height:900});
    await page.goto(base+'?layout=table&picked=lalic-mse,tcm-small,cmic-mse#models');
    await page.waitForSelector('#model-rows tr');
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.ok(await page.locator('#open-comparison').isVisible());
    await page.locator('[data-layout=cards]').click();
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  }
  await page.setViewportSize({width:390,height:844});
  await page.goto(base+'?layout=table&picked=lalic-mse,tcm-small,cmic-mse#models');
  await page.waitForSelector('#model-rows tr');
  await page.screenshot({path:output+'/mobile-table.png'});
  await page.locator('[data-layout=cards]').click();
  await page.screenshot({path:output+'/mobile-cards.png'});
  assert.deepEqual(errors,[]);
  await fs.writeFile(output+'/product-checks.json',JSON.stringify({checks:'multiword and displayed-alias search, status filtering, numeric sorting/missing-last, equal card/table data, three-model selection and retained checkbox focus, hidden-selection preservation, reload/back/forward, comparison routing, clipboard roundtrip and denied fallback, remove/clear, incompatible rate definitions kept separate, card actual-rate entry after estimated mode',widths,noPageErrors:true},null,2));
  await page.close();
}
(async () => {
  await fs.mkdir(output,{recursive:true});
  const browser = await chromium.launch({headless:true,args:["--no-sandbox"]});
  const page = await browser.newPage({viewport:{width:1440,height:900}}), errors = [];
  page.on("pageerror",e => errors.push(e.message));
  await page.goto(baseURL); await page.waitForSelector(".card");
  const data = await (await page.request.get(new URL("catalog.json",baseURL).href)).json();
  assert.ok(data.models.every(m => m.paper && new URL(m.paper).protocol === "https:"));
  const methodCount = new Set(data.models.map(m => m.method)).size;
  assert.equal(await page.locator(".card").count(),methodCount);
  assert.equal(methodCount,33);
  assert.deepEqual((await page.locator('.card').evaluateAll(cards => cards.map(card => card.dataset.method))).sort(),[...new Set(data.models.map(m => m.method))].sort());
  assert.equal(data.models.length,50);
  const plottedCount = data.models.filter(m => m.curves.length).length;
  assert.equal(plottedCount,38);
  const accepted = data.models.filter(m => ['complete','complete-with-rate-exceptions','actual-only'].includes(m.coverageStatus));
  assert.equal(accepted.length,38);
  assert.deepEqual(accepted.filter(m => !m.curves.length).map(m => m.id),[]);
  const cards = await page.locator('.card').evaluateAll(cards => cards.map(card => ({
    method:card.dataset.method, id:card.dataset.model,
    title:card.querySelector('.paper-title').textContent,
    links:[...card.querySelectorAll('.card-links a')].map(a => ({text:a.textContent,href:a.href})),
    curve:card.querySelector('[data-compare]')?.dataset.compare
  })));
  for (const card of cards) {
    const m = data.models.find(m => m.id === card.id);
    assert.equal(card.title,m.paperTitle); assert.ok(card.title.length>20);
    assert.deepEqual(card.links,[{text:'Paper',href:m.paper},{text:'Code',href:m.implementation}]);
    const plotted = data.models.filter(m => m.method === card.method && m.curves.length);
    assert.equal(Boolean(card.curve),plotted.length>0);
    if (card.curve) assert.ok(plotted.some(m => m.id === card.curve));
  }
  const statuses = await page.locator('.card').evaluateAll(cards => cards.map(card => ({
    id:card.dataset.model,text:card.querySelector('.status-badge').textContent,
    count:card.querySelectorAll('.status-badge').length
  })));
  for (const card of statuses) {
    assert.equal(card.count,1);
    const m = data.models.find(m => m.id === card.id);
    const expected = ['complete','complete-with-rate-exceptions','actual-only'].includes(m.coverageStatus) && m.curves.length ? 'Evaluated' : m.coverageStatus === 'partial-card' ? 'Partial' : !m.checkpointCount ? 'No weights' : 'Needs review';
    assert.equal(card.text,expected);
  }
  assert.equal(statuses.filter(s => s.text === 'Evaluated').length,29);
  assert.equal(statuses.filter(s => s.text === 'Partial').length,1);
  assert.equal(statuses.filter(s => s.text === 'Needs review').length,1);
  assert.equal(statuses.filter(s => s.text === 'No weights').length,2);
  assert.ok((await page.locator('.card[data-method="ELIC"] .measurement-context').textContent()).includes('Chandelier'));
  assert.ok((await page.locator('.card[data-method="TCM"] .measurement-context').textContent()).includes('TCM-S'));
  assert.equal(data.bdRateReference.name,'VTM');
  assert.equal(data.bdRateReference.metric,'RGB-PSNR');
  const performance = await page.locator('.card').evaluateAll(cards => cards.map(card => ({
    method:card.dataset.method,model:card.dataset.model,
    context:card.querySelector('.measurement-context').textContent,
    metrics:[...card.querySelectorAll('.card-metrics>div')].map(d => ({name:d.querySelector('dt').textContent,value:d.querySelector('dd').textContent})),
    parameter:card.querySelector('.parameter-metric dd').textContent
  })));
  assert.equal(await page.locator('.parameter-metric').count(),methodCount);
  assert.equal(data.models.filter(m => m.bdRate).length,28);
  assert.equal(await page.locator('[data-kodak-point]').count(),0);
  for (const card of performance) {
    const models = data.models.filter(m => m.method === card.method);
    const chosen = models.find(m => m.bdRate);
    assert.deepEqual(card.metrics.map(m => m.name),['BD-rate','Parameters']);
    assert.ok(card.context.includes('Kodak') && card.context.includes('PSNR') && card.context.includes('vs VTM'));
    assert.ok(!card.context.includes('λ'));
    if (chosen) {
      assert.equal(card.model,chosen.id);
      const v = chosen.bdRate.percent;
      assert.equal(card.metrics[0].value,(v>0 ? '+' : '')+v.toFixed(2)+'%');
      assert.ok(Number.isFinite(v));
      assert.ok(chosen.bdRate.psnrRange[1]>chosen.bdRate.psnrRange[0]);
    } else assert.equal(card.metrics[0].value,'—');
    const counts = (chosen ? [chosen] : models).flatMap(m => typeof m.parameters === 'number' ? [m.parameters] : Object.values(m.parameters));
    const lo = Math.min(...counts)/1e6, hi = Math.max(...counts)/1e6;
    assert.equal(card.parameter,(lo === hi ? lo.toFixed(2) : `${lo.toFixed(2)}–${hi.toFixed(2)}`)+'M');
  }
  assert.equal(await page.locator('.card select,.card details').count(),0);
  assert.deepEqual(await page.locator('.card .family').evaluateAll(es => es.slice(0,4).map(e => e.textContent)),['DCVC-UF · Intra','GLIC','CMIC','DeepHQ']);
  assert.ok((await page.locator('.card').nth(3).locator('.publication').textContent()).includes('TOMM 2026'));
  assert.ok(data.models.every(m => Number(m.publicationDate.slice(0,4)) === m.publicationYear));
  assert.ok(await page.locator("#benchmark").isHidden());
  assert.equal(await page.locator('#benchmark table').count(),0);
  assert.equal(await page.locator('#protocol').count(),0);
  assert.equal(await page.locator('.curve-controls select').count(),4);
  const desktopCardTop = await page.locator(".card").first().evaluate(e => e.getBoundingClientRect().top);
  assert.ok(desktopCardTop<550,`First desktop card at ${desktopCardTop}px`);
  await page.screenshot({path:output+"/after-desktop.png"});
  await page.selectOption("#sort","name");
  const methodNames = await page.locator(".card .family").allTextContents();
  assert.deepEqual(methodNames,[...methodNames].sort((a,b) => a.localeCompare(b)));
  await page.locator("#search").fill("Linear Complexity Multi-Reference Entropy Modeling for Learned Image Compression");
  assert.equal(await page.locator(".card").count(),1);
  await page.locator("#reset").click();
  assert.equal(await page.locator("#sort").inputValue(),"newest");
  await page.locator("#search").fill("  tinylic  ");
  assert.equal(await page.locator(".card").count(),1);
  await page.locator("#search").fill("no-such-method-987654");
  assert.equal(await page.locator(".card").count(),0);
  assert.ok(await page.locator("#no-models").isVisible());
  await page.locator("#empty-reset").click();
  assert.equal(await page.locator(".card").count(),methodCount);
  for (const [status,count] of [['partial',1],['review',1],['weights',2]]) {
    await page.selectOption('#status',status);
    assert.equal(await page.locator('.card').count(),count);
    assert.equal(await page.locator('.card [data-compare]').count(),0);
  }
  await page.selectOption('#status','evaluated');
  assert.equal(await page.locator('.card').count(),29);
  await page.locator(".card [data-compare]").first().click();
  await page.waitForSelector(".plot-point");
  assert.ok(await page.locator("#models").isHidden());
  assert.equal(await page.locator("#curve-models input:checked").count(),1);
  await page.locator("#clear-curves").click();
  assert.equal(await page.locator(".plot-point").count(),0);
  assert.ok(await page.locator("#download-csv").isDisabled());
  await page.locator('#curve-models input[value="tinylic-mse"]').check();
  assert.equal(await page.locator("#chart-legend").innerText(),"TinyLIC");
  const plotBeforeSearch = await page.locator('#chart svg').elementHandle();
  await page.locator('#method-search').fill('  tInYlIc  ');
  assert.equal(await page.locator('.curve-option:visible').count(),1);
  assert.ok(await plotBeforeSearch.evaluate(e => e.isConnected));
  await page.locator('#method-search').fill('cmic');
  assert.equal(await page.locator('.curve-option:visible').count(),1);
  assert.ok(await page.locator('#curve-models input[value="tinylic-mse"]').isChecked());
  assert.ok(await plotBeforeSearch.evaluate(e => e.isConnected));
  await page.locator('#curve-models input[value="cmic-mse"]').check();
  await page.locator('#method-search').fill('hpcm');
  await page.locator('#select-all').click();
  assert.deepEqual(await page.locator('#curve-models input:checked').evaluateAll(es => es.map(e => e.value).sort()),['cmic-mse','hpcm-base-mse','tinylic-mse']);
  await page.locator('#method-search').fill('no-such-method-987');
  assert.equal(await page.locator('.curve-option:visible').count(),0);
  assert.ok(await page.locator('#no-methods').isVisible());
  assert.ok(await page.locator('#select-all').isDisabled());
  assert.equal(await page.locator('#chart-legend>span').count(),3);
  await page.locator('#clear-curves').click();
  assert.equal(await page.locator('#chart-legend>span').count(),0);
  await page.locator('#method-search').fill('tinylic');
  await page.locator('#select-all').click();
  await page.reload(); await page.waitForSelector('.plot-point');
  assert.equal(await page.locator('#method-search').inputValue(),'tinylic');
  assert.equal(await page.locator('.curve-option:visible').count(),1);
  assert.ok(await page.locator('#curve-models input[value="tinylic-mse"]').isChecked());
  await page.locator('#method-search').fill('');
  assert.equal(await page.locator('.curve-option:visible').count(),data.models.filter(m => m.objective === 'mse' && m.curves.some(c => c.dataset === 'Kodak' && c.protocol === 'entropy-payload')).length);
  const stroke = await page.locator('polyline[data-model="tinylic-mse"]').getAttribute("stroke");
  assert.equal(await page.locator('#chart-legend line').getAttribute("stroke"),stroke);
  const centers = await page.locator('.plot-point').evaluateAll(es => es.map(e => {
    const r = e.getBoundingClientRect();
    return {x:r.x+r.width/2,y:r.y+r.height/2,label:e.getAttribute('aria-label')};
  }));
  const from = centers.at(-2), to = centers.at(-1);
  const moveBetween = async (fraction) => page.mouse.move(from.x+(to.x-from.x)*fraction,from.y+(to.y-from.y)*fraction);
  await page.mouse.click(from.x,from.y);
  await moveBetween(.4);
  assert.equal(await page.locator('.is-active').getAttribute('aria-label'),from.label);
  await moveBetween(.6);
  assert.equal(await page.locator('.is-active').getAttribute('aria-label'),to.label);
  await moveBetween(.4);
  assert.equal(await page.locator('.is-active').getAttribute('aria-label'),from.label);
  await page.evaluate(() => {
    window.pointMutations = 0;
    window.pointObserver = new MutationObserver(records => window.pointMutations += records.length);
    window.pointObserver.observe(document.querySelector('#chart'),{subtree:true,attributes:true});
    window.pointObserver.observe(document.querySelector('#point-detail'),{childList:true});
  });
  await moveBetween(.3); await moveBetween(.2);
  assert.equal(await page.evaluate(() => window.pointMutations),0);
  await page.evaluate(() => window.pointObserver.disconnect());
  assert.equal(await page.locator('#chart svg title').count(),0);
  const plot = await page.locator('#chart svg').boundingBox();
  await page.mouse.move(plot.x+4,plot.y+4);
  assert.equal(await page.locator('.is-active').count(),0);
  await page.mouse.move(to.x,to.y);
  assert.equal(await page.locator('.is-active').count(),1);
  await page.mouse.move(10,180);
  assert.equal(await page.locator('.is-active').count(),0);
  await page.selectOption("#dataset","Tecnick");
  assert.deepEqual(await page.locator("#curve-models input:checked").evaluateAll(es => es.map(e => e.value)),["tinylic-mse"]);
  assert.equal(await page.locator('polyline[data-model="tinylic-mse"]').getAttribute("stroke"),stroke);
  await page.locator(".plot-point").first().focus(); await page.keyboard.press("Enter");
  assert.match(await page.locator("#point-detail").textContent(),/bpp/);
  await page.selectOption("#rate","estimated_bpp");
  assert.match(await page.locator("#chart-caption").textContent(),/Estimated/);
  const pending = page.waitForEvent("download"); await page.locator("#download-csv").click();
  const download = await pending;
  assert.equal(download.suggestedFilename(),"compressai-extend-tecnick-mse-estimated.csv");
  const csv = parseCSV(await fs.readFile(await download.path(),"utf8"));
  assert.equal(csv[0][1],"operating_point"); assert.equal(csv[0].at(-1),"rate_exception");
  const expected = data.models.find(m => m.id === "tinylic-mse").curves.find(c => c.dataset === "Tecnick").points;
  assert.equal(csv.length-1,expected.length); assert.equal(Number(csv[1][6]),expected[0].estimated_bpp);
  assert.equal(Number(csv[1][7]),expected[0].psnr); assert.equal(Number(csv[1][8]),expected[0].ms_ssim);
  for (const [i,point] of expected.entries()) {
    const row = csv[i+1];
    assert.deepEqual(row.slice(0,6),['TinyLIC',point.operatingPoint || point.label,'Tecnick','mse','entropy-payload','estimate']);
    assert.deepEqual(row.slice(6,10).map(Number),[point.estimated_bpp,point.psnr,point.ms_ssim,point.images]);
    assert.equal(row[10],String(point.rateWarning));
  }
  await page.selectOption("#rate","bpp");
  await page.locator('nav a[href="#models"]').click();
  await page.locator('#search').fill('QARV');
  await page.locator('.card [data-compare]').click();
  await page.selectOption('#dataset','Tecnick');
  assert.ok((await page.locator("#chart-legend").textContent()).includes("QARV"));
  assert.equal(await page.locator('#chart-caption').textContent(),'Full-file rate');
  const qarvPending = page.waitForEvent('download'); await page.locator('#download-csv').click();
  const qarvDownload = await qarvPending;
  const qarvCSV = parseCSV(await fs.readFile(await qarvDownload.path(),'utf8'));
  const qarv = data.models.find(m => m.id === 'qarv-base-mse').curves.find(c => c.dataset === 'Tecnick');
  assert.ok(qarvCSV.slice(1).every(row => row[4] === 'file-container'));
  assert.equal(Number(qarvCSV[1][6]),qarv.points[0].bpp);
  await page.reload(); await page.waitForSelector('.plot-point');
  assert.equal(await page.locator('#chart-caption').textContent(),'Full-file rate');
  await page.selectOption("#curve-objective","ms-ssim");
  assert.equal(await page.locator('#chart-caption').textContent(),'Entropy payload');
  assert.ok(!new URL(page.url()).searchParams.has('protocol'));
  assert.equal(await page.locator('#curve-models input[value="qarv-base-mse"]').count(),0);
  assert.ok((await page.locator(".plot-point").count())>0);
  await page.selectOption("#metric","ms_ssim");
  const ticks = await page.locator('[data-axis="y"]').allTextContents();
  assert.ok(ticks.every(t => Number(t)>=0 && Number(t)<=1));
  const selected = await page.locator("#curve-models input:checked").evaluateAll(es => es.map(e => e.value));
  await page.reload(); await page.waitForSelector(".plot-point");
  assert.deepEqual(await page.locator("#curve-models input:checked").evaluateAll(es => es.map(e => e.value)),selected);
  assert.equal(await page.locator("#metric").inputValue(),"ms_ssim");
  assert.equal(await page.locator("#dataset").inputValue(),"Tecnick");
  await page.selectOption("#curve-objective","mse"); await page.selectOption("#metric","psnr");
  await page.selectOption("#dataset","Kodak");
  await page.locator("#select-all").click();
  const strokes = await page.locator("polyline").evaluateAll(es => es.map(e => e.getAttribute("stroke")+":"+e.getAttribute("stroke-dasharray")));
  assert.equal(new Set(strokes).size,strokes.length);
  await page.locator("#clear-curves").click(); await page.reload();
  await page.waitForSelector("#curve-models input");
  assert.equal(await page.locator("#curve-models input:checked").count(),0);
  assert.ok(await page.locator("#download-csv").isDisabled());
  for (const id of ["tinylic-mse","hpcm-base-mse","cmic-mse"]) await page.locator(`#curve-models input[value="${id}"]`).check();
  await page.screenshot({path:output+"/after-rd.png"});
  await page.setViewportSize({width:390,height:844});
  await page.waitForFunction(() => {const s=document.querySelector('#chart svg');return s && Math.abs(s.viewBox.baseVal.width-s.getBoundingClientRect().width)<1;});
  const mobileChart = await page.locator("#chart svg").evaluate(e => ({width:e.getBoundingClientRect().width,viewBox:e.getAttribute("viewBox"),effectiveTickFontSize:12*e.getBoundingClientRect().width/e.viewBox.baseVal.width,pointDiameter:e.querySelector('.plot-point').getBoundingClientRect().width}));
  assert.ok(mobileChart.effectiveTickFontSize>=11.5); assert.ok(mobileChart.pointDiameter>=24);
  const psnrTicks = (await page.locator('[data-axis="y"]').allTextContents()).map(Number);
  assert.ok(psnrTicks.length>=3);
  assert.ok(psnrTicks.every((value) => Math.abs(value/2.5-Math.round(value/2.5))<1e-8));
  await page.locator('#curve-models input[value="deephq-phase3-progressive-mse"]').check();
  const readoutHeights = [];
  for (const point of await page.locator('.plot-point').all()) {
    await point.focus();
    readoutHeights.push(await page.locator('#point-detail').evaluate(e => e.getBoundingClientRect().height));
    assert.ok(!(await page.locator('#point-detail').innerText()).includes('images'));
    assert.ok(!(await page.locator('#point-detail').innerText()).includes('MS-SSIM'));
  }
  assert.ok(Math.max(...readoutHeights)-Math.min(...readoutHeights)<1);
  await page.locator('#curve-models input[value="deephq-phase3-progressive-mse"]').uncheck();
  await page.screenshot({path:output+"/after-mobile-rd.png"});
  await page.locator("#benchmark").screenshot({path:output+"/after-mobile-rd-full.png"});
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth<=innerWidth));
  await page.goto(baseURL); await page.waitForSelector(".card");
  const mobileCardTop = await page.locator(".card").first().evaluate(e => e.getBoundingClientRect().top);
  assert.ok(mobileCardTop<800,`First mobile card at ${mobileCardTop}px`);
  await page.screenshot({path:output+"/after-mobile.png"});
  await page.locator("#search").fill("tinylic");
  const fullTitle = await page.locator(".paper-title").first().evaluate(e => ({display:getComputedStyle(e).display,height:e.clientHeight,contentHeight:e.scrollHeight}));
  assert.equal(fullTitle.display,"block");
  assert.equal(fullTitle.height,fullTitle.contentHeight);
  assert.equal(await page.locator("nav a").count(),2);
  assert.equal(await page.locator("#about").count(),0);
  const touch = await browser.newContext({viewport:{width:390,height:844},isMobile:true,hasTouch:true});
  const mobile = await touch.newPage(); mobile.on("pageerror",e => errors.push(e.message));
  await mobile.goto(baseURL+"?curve-objective=mse&dataset=Kodak&compare=tinylic-mse#benchmark");
  await mobile.waitForSelector(".plot-point");
  assert.ok(await mobile.locator("#metric").isHidden());
  await mobile.locator("#toggle-chart-options").tap();
  assert.ok(await mobile.locator("#metric").isVisible());
  await mobile.locator("#toggle-chart-options").tap();
  await mobile.locator('#method-search').fill('TinyLIC');
  assert.equal(await mobile.locator('.curve-option:visible').count(),1);
  assert.equal(await mobile.locator('#chart-legend').innerText(),'TinyLIC');
  await mobile.locator('#method-search').fill('');
  const dot = mobile.locator(".plot-point").first(); await dot.scrollIntoViewIfNeeded();
  const expectedPoint = await dot.getAttribute("aria-label");
  const center = await dot.evaluate(e => {const r=e.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2};});
  await mobile.touchscreen.tap(center.x,center.y);
  assert.equal(await mobile.locator('.is-active').getAttribute('aria-label'),expectedPoint);
  assert.ok((await mobile.locator('#point-detail strong').textContent()).includes('TinyLIC'));
  assert.ok((await mobile.locator('#point-detail span').textContent()).includes('bpp'));
  await touch.close();
  const historyPage = await browser.newPage();
  historyPage.on("pageerror",e => errors.push(e.message));
  await historyPage.goto(baseURL); await historyPage.waitForSelector(".card");
  await historyPage.locator('nav a[href="#benchmark"]').click();
  await historyPage.locator('nav a[href="#models"]').click();
  await historyPage.locator("#search").fill("TinyLIC");
  await historyPage.selectOption("#sort","name");
  await historyPage.locator('nav a[href="#benchmark"]').click();
  await historyPage.selectOption("#dataset","Tecnick");
  await historyPage.selectOption("#metric","ms_ssim");
  await historyPage.goBack();
  await historyPage.waitForFunction(() => !document.querySelector('#models').hidden);
  assert.equal(await historyPage.locator("#dataset").inputValue(),"Kodak");
  assert.equal(await historyPage.locator("#search").inputValue(),"TinyLIC");
  assert.equal(await historyPage.locator("#sort").inputValue(),"name");
  await historyPage.goBack();
  await historyPage.waitForFunction(() => !document.querySelector('#benchmark').hidden);
  assert.equal(await historyPage.locator("#dataset").inputValue(),"Kodak");
  assert.equal(await historyPage.locator("#metric").inputValue(),"psnr");
  await historyPage.goForward(); await historyPage.waitForFunction(() => !document.querySelector('#models').hidden);
  await historyPage.goForward(); await historyPage.waitForFunction(() => !document.querySelector('#benchmark').hidden);
  assert.equal(await historyPage.locator("#dataset").inputValue(),"Tecnick");
  assert.equal(await historyPage.locator("#metric").inputValue(),"ms_ssim");
  await historyPage.close();
  await checkProductFlow(browser,data,errors);
  assert.deepEqual(errors,[]);
  assert.ok(!JSON.stringify(data).includes("/home/")); assert.ok(!JSON.stringify(data).includes("/data/cluster/"));
  console.log(JSON.stringify({methods:33,configurations:50,plottedConfigurations:plottedCount,desktopCardTop,mobileCardTop,mobileChart,mobileReadoutHeightRange:[Math.min(...readoutHeights),Math.max(...readoutHeights)],checks:"product workflow (status filter, numeric sort, table, persistent multi-selection, compatible comparison, share/copy fallback, six widths), one evidence-derived status per displayed configuration, Kodak BD-rate vs VTM and matching curve parameter counts, unavailable scores, paper/code references and plotted-only curve entry, filters, Methods search without plot redraw, filtered selection preservation/select matches/clear all/empty state/reload/mobile, method sorting, canonical paper-title search, selected-curve legend, continuous nearest-point hover after click, single highlight, unchanged-point DOM stability, hover exit, stable compact readouts, regular ticks, tab navigation, selection/color preservation, no protocol control, automatic payload/full-file separation including reload and CSV, bounded MS-SSIM axis, reload/back/forward restoration including empty selection, named CSV export and numeric agreement, keyboard points, full mobile titles/readability/targets/overflow, no page errors: passed"},null,2));
  await browser.close();
})().catch(e => {console.error(e); process.exit(1);});
