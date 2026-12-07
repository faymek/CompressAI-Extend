const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const baseURL = process.env.PREVIEW_URL || "http://127.0.0.1:8765/";
const methodKey = (m) => m.id.startsWith("mlicplus") ? "MLIC+" : m.method;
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
async function checkChartKeyboard(browser, errors) {
  const page = await browser.newPage({viewport:{width:1440,height:900}});
  page.on('pageerror',e => errors.push(e.message));
  await page.goto(baseURL+'?compare=tinylic-mse#benchmark');
  await page.waitForSelector('.plot-point');
  await page.locator('footer').evaluate(e => e.tabIndex = 0);
  const points = await page.locator('.plot-point').all();
  const focusedIndex = () => page.locator('.plot-point:focus').getAttribute('data-point');
  const first = await points[0].getAttribute('data-point'), last = await points.at(-1).getAttribute('data-point');
  assert.equal(await page.locator('.plot-point[tabindex="0"]').count(),1);
  await page.locator('#curve-models input').last().focus();
  await page.keyboard.press('Tab');
  assert.equal(await focusedIndex(),first);
  await page.keyboard.press('ArrowRight');
  assert.equal(await focusedIndex(),await points[1].getAttribute('data-point'));
  await page.keyboard.press('ArrowLeft');
  assert.equal(await focusedIndex(),first);
  await page.keyboard.press('End');
  assert.equal(await focusedIndex(),last);
  await page.keyboard.press('ArrowRight');
  assert.equal(await focusedIndex(),last);
  await page.keyboard.press('Home');
  assert.equal(await focusedIndex(),first);
  await page.keyboard.press('Escape');
  assert.ok(await page.locator('#point-detail').isHidden());
  await page.keyboard.press('ArrowLeft');
  assert.ok(await page.locator('#point-detail').isVisible());
  assert.equal(await focusedIndex(),first);
  await page.keyboard.press('Tab');
  assert.ok(await page.locator('.modebar-btn[data-title=Pan]').evaluate(e => e === document.activeElement));
  await page.keyboard.press('Shift+Tab');
  assert.equal(await focusedIndex(),first);
  assert.equal(await page.locator('.plot-point[tabindex="0"]').count(),1);
  await page.locator('#select-all').click();
  const allPoints = await page.locator('.plot-point').count();
  assert.ok(allPoints>100);
  assert.equal(await page.locator('.plot-point[tabindex="0"]').count(),1);
  await page.locator('.plot-point').first().focus();
  await page.keyboard.press('End');
  assert.equal(await focusedIndex(),await page.locator('.plot-point').last().getAttribute('data-point'));
  await page.keyboard.press('Tab');
  assert.ok(await page.locator('.modebar-btn[data-title=Pan]').evaluate(e => e === document.activeElement));
  await page.locator('#clear-curves').click();
  assert.equal(await page.locator('.plot-point[tabindex="0"]').count(),0);
  await fs.writeFile(output+'/chart-keyboard-checks.json',JSON.stringify({allPoints,tabStops:1,checks:'Tab enters plot from method list, Left/Right inspect adjacent points, Home/End and boundary keys, Escape and reopening at boundary, Tab exits to next focus target, Shift+Tab returns to remembered point, one stop after full redraw/select-all and none when empty',noPageErrors:true},null,2));
  await page.close();
}
async function checkControlDetails(browser, errors) {
  const page = await browser.newPage({viewport:{width:1440,height:900}});
  page.on('pageerror',e => errors.push(e.message));
  await page.goto(baseURL+'?compare=tinylic-mse#benchmark');
  await page.waitForSelector('.plot-point');
  const plot = await page.locator('#chart svg.rd-plot').elementHandle();
  for (const [query,names] of [['  Scale   Hyperprior  ',['Scale Hyperprior']],['LALIC CVPR 2025',['LALIC']],['2025 LALIC',['LALIC']],['TCM small',['AuxT · TCM-S','TCM-S']]]) {
    await page.locator('#method-search').fill(query);
    assert.deepEqual(await page.locator('.curve-option:visible>span').allTextContents(),names);
    assert.ok(await plot.evaluate(e => e.isConnected),'Search must keep the plot intact');
  }
  await page.locator('#method-search').fill('LALIC CVPR 2025');
  await page.locator('#select-all').click();
  assert.deepEqual(await page.locator('#curve-models input:checked').evaluateAll(es => es.map(e => e.value).sort()),['lalic-mse','tinylic-mse']);
  await page.locator('#method-search').fill('');
  const point = page.locator('.plot-point').last();
  await point.focus();
  assert.ok(await page.locator('#point-detail').isVisible());
  await page.keyboard.press('Escape');
  assert.ok(await page.locator('#point-detail').isHidden());
  assert.equal(await page.locator('.plot-point.is-active').count(),0);
  await page.keyboard.press('Enter');
  assert.ok(await page.locator('#point-detail').isVisible());
  await page.locator('#method-search').focus();
  const bounds = await point.boundingBox();
  await page.mouse.move(bounds.x+bounds.width/2,bounds.y+bounds.height/2);
  assert.ok(await page.locator('#point-detail').isVisible());
  await page.keyboard.press('Escape');
  assert.ok(await page.locator('#point-detail').isHidden());
  await page.locator('#clear-curves').click();
  await page.keyboard.press('Escape');
  const scrollChecks = [];
  for (const width of [1440,390]) {
    await page.setViewportSize({width,height:900});
    for (const action of ['#clear-picks','[data-remove-pick="lalic-mse"]']) {
      await page.goto(baseURL+'?layout=cards&picked=lalic-mse#models');
      await page.waitForSelector('#compare-tray');
      await page.locator('.card[data-method="TCM"]').scrollIntoViewIfNeeded();
      const before = await page.evaluate(() => scrollY);
      assert.ok(before>1000);
      await page.locator(action).click();
      const after = await page.evaluate(() => scrollY);
      assert.ok(Math.abs(before-after)<1,'Closing comparison tray must keep browsing position');
      assert.ok(await page.locator('#compare-tray').isHidden());
      assert.ok(await page.locator('[data-layout=cards]').evaluate(e => e === document.activeElement));
      assert.ok(!new URL(page.url()).searchParams.has('picked'));
      scrollChecks.push({width,action,before,after});
    }
    await page.goto(baseURL+'?layout=table&picked=lalic-mse#models');
    await page.waitForSelector('#compare-tray');
    await page.locator('#clear-picks').click();
    assert.ok(await page.locator('[data-layout=table]').evaluate(e => e === document.activeElement));
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth<=innerWidth));
  }
  await fs.writeFile(output+'/control-details-checks.json',JSON.stringify({checks:'multiword/whitespace/publication search without plot replacement, select matches retains prior curves, Escape closes hover and keyboard readouts, Enter reopens point details, Escape after empty plot is safe, clearing/removing last pick keeps layout, URL and browsing position',scrollChecks,noPageErrors:true},null,2));
  await page.close();
}
async function checkSelectionContext(browser, data, errors) {
  const page = await browser.newPage();
  page.on('pageerror',e => errors.push(e.message));
  const checked = () => page.locator('#curve-models input:checked').evaluateAll(es => es.map(e => e.value).sort());
  const load = async (compare) => {
    const model = data.models.find(m => m.id === compare.split(',')[0]);
    await page.goto(baseURL+'?compare='+compare+'&protocol='+model.curves[0].protocol+'#benchmark');
    await page.waitForSelector('.plot-point');
  };
  const pairs = data.models.filter(m => m.objective === 'ms-ssim' && m.curves.length);
  for (const model of pairs) {
    const id = model.id.replace('-msssim','');
    const mse = data.models.find(m => m.id === id) || data.models.find(m => m.objective === 'mse' && m.family === model.family && m.method === model.method);
    await load(mse.id);
    await page.selectOption('#curve-objective','ms-ssim');
    assert.deepEqual(await checked(),[model.id]);
    await page.selectOption('#curve-objective','mse');
    assert.deepEqual(await checked(),[mse.id]);
  }
  await load('glic-mse');
  await page.selectOption('#dataset','Tecnick');
  assert.deepEqual(await checked(),[]);
  assert.equal(await page.locator('#selection-count').innerText(),'0 of 1 shown');
  assert.match(await page.locator('#chart').innerText(),/No results/);
  assert.ok(await page.locator('#download-csv').isDisabled());
  assert.equal(new URL(page.url()).searchParams.get('compare'),'glic-mse');
  await page.reload(); await page.waitForSelector('#curve-models input');
  await page.selectOption('#dataset','Kodak');
  assert.deepEqual(await checked(),['glic-mse']);
  await load('glic-mse,lalic-mse');
  await page.selectOption('#dataset','Tecnick');
  assert.deepEqual(await checked(),['lalic-mse']);
  assert.equal(await page.locator('#selection-count').innerText(),'1 of 2 shown');
  await page.selectOption('#dataset','Kodak');
  assert.deepEqual(await checked(),['glic-mse','lalic-mse']);
  for (const id of ['bmshj2018-hyperprior','mlicpp-mse-l025']) {
    await load(id);
    await page.selectOption('#rate','estimated_bpp');
    assert.deepEqual(await checked(),[]);
    await page.reload(); await page.waitForSelector('#curve-models input');
    await page.selectOption('#rate','bpp');
    assert.deepEqual(await checked(),[id]);
  }
  await load('mlicpp-mse-l025');
  await page.selectOption('#curve-objective','ms-ssim');
  assert.deepEqual(await checked(),[],'Updated MLIC++ must not become the 2023 configuration');
  await page.selectOption('#curve-objective','mse');
  assert.deepEqual(await checked(),['mlicpp-mse-l025']);
  await load('qarv-base-mse');
  await page.selectOption('#curve-objective','ms-ssim');
  assert.deepEqual(await checked(),[]);
  await page.selectOption('#curve-objective','mse');
  assert.deepEqual(await checked(),['qarv-base-mse']);
  assert.equal(await page.locator('#chart-caption').innerText(),'Full-file rate');
  await page.selectOption('#curve-objective','ms-ssim');
  await page.locator('#clear-curves').click();
  await page.selectOption('#curve-objective','mse');
  assert.deepEqual(await checked(),[]);
  for (const view of ['benchmark','models']) {
    await page.locator(`nav [data-view="${view}"]`).click();
    const before = await page.evaluate(() => ({url:location.href,length:history.length}));
    await page.locator('.skip-link').focus();
    await page.keyboard.press('Enter');
    assert.deepEqual(await page.evaluate(() => ({url:location.href,length:history.length})),before);
    assert.ok(await page.locator('#'+view).isVisible());
    assert.ok(await page.locator('#main').evaluate(e => e === document.activeElement));
    await page.keyboard.press('Tab');
    assert.ok(await page.locator('#copy-link').evaluate(e => e === document.activeElement));
  }
  for (const width of [1440,390]) {
    await page.setViewportSize({width,height:900});
    await page.goto(baseURL+'#models'); await page.waitForSelector('.card');
    const entry = page.locator('.card[data-method="TCM"] [data-compare]');
    await entry.scrollIntoViewIfNeeded();
    await entry.evaluate(e => e.addEventListener('click',() => {window.galleryEntryY = scrollY;},{once:true,capture:true}));
    await entry.click(); await page.waitForSelector('.plot-point');
    const galleryY = await page.evaluate(() => window.galleryEntryY);
    assert.ok(galleryY>1000);
    await page.waitForFunction(() => Math.abs(document.querySelector('#benchmark').getBoundingClientRect().top-112)<2 || scrollY === 0);
    await page.goBack();
    await page.waitForFunction(y => !document.querySelector('#models').hidden && Math.abs(scrollY-y)<2,galleryY);
    await page.goForward(); await page.waitForSelector('.plot-point');
    await page.locator('nav [data-view=models]').click();
    await page.waitForFunction(() => Math.abs(document.querySelector('#models').getBoundingClientRect().top-(innerWidth<=850 ? 160 : 112))<2);
  }
  await fs.writeFile(output+'/selection-context-checks.json',JSON.stringify({objectivePairs:pairs.length,checks:'unique same-configuration objective counterparts and return, missing dataset/estimate retained through reload, mixed availability, no updated/old variant substitution, QARV rate accounting on return, clear removes hidden selection, keyboard skip retains route/history and reaches active controls, desktop/mobile gallery scroll restored via history, section navigation lands below the fixed header',noPageErrors:true},null,2));
  await page.close();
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
      const group = m.bdRate ? [m] : data.models.filter(x => methodKey(x) === methodKey(m));
      return Math.max(...group.flatMap(x => typeof x.parameters === 'number' ? [x.parameters] : Object.values(x.parameters)));
    });
    const finite = values.filter(Number.isFinite);
    assert.deepEqual(finite,[...finite].sort((a,b) => a-b));
    if (field === 'bdRate') assert.ok(values.slice(finite.length).every(v => v === undefined));
  }
  await page.selectOption('#sort','bd-rate');
  await page.locator('[data-layout=table]').click();
  assert.ok(await page.locator('#cards').isHidden());
  assert.equal(await page.locator('#model-rows tr').count(),34);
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
  assert.equal(await page.locator('#model-rows tr').count(),3);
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
  assert.ok(await page.locator('#models').isVisible());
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
  await page.selectOption('#metric','ms_ssim');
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
  await page.selectOption('#metric','ms_ssim');
  await page.locator('nav a[href="#models"]').click();
  await page.locator('#clear-picks').click();
  await page.locator('#model-rows tr[data-method="ScaleHyperprior"] [data-compare]').click();
  await page.waitForSelector('.plot-point');
  assert.equal(await page.locator('#rate').inputValue(),'bpp');
  assert.equal(await page.locator('#metric').inputValue(),'psnr');
  assert.ok(await page.locator('#explorer-heading').evaluate(e => e === document.activeElement));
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
  await fs.writeFile(output+'/product-checks.json',JSON.stringify({checks:'multiword and displayed-alias search, status filtering, numeric sorting/missing-last, equal card/table data, three-model selection and retained checkbox focus, hidden-selection preservation, reload/back/forward, comparison routing, clipboard roundtrip and denied fallback, remove/clear, incompatible rate definitions kept separate, card actual-rate/PSNR entry after estimated/MS-SSIM mode and heading focus, fallback URL stays current',widths,noPageErrors:true},null,2));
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
  const methodCount = new Set(data.models.map(methodKey)).size;
  assert.equal(await page.locator(".card").count(),methodCount);
  assert.equal(methodCount,34);
  assert.deepEqual((await page.locator('.card').evaluateAll(cards => cards.map(card => card.dataset.method))).sort(),[...new Set(data.models.map(methodKey))].sort());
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
    const plotted = data.models.filter(m => methodKey(m) === card.method && m.curves.length);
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
  assert.equal(statuses.filter(s => s.text === 'No weights').length,3);
  assert.ok((await page.locator('.card[data-method="ELIC"] .measurement-variant').textContent()).includes('Chandelier'));
  assert.ok((await page.locator('.card[data-method="TCM"] .measurement-variant').textContent()).includes('TCM-S'));
  assert.equal(await page.locator('#measurement-context').innerText(),'Kodak · PSNR · vs VTM');
  assert.equal(await page.locator('.card .measurement-context').count(),0);
  assert.equal(data.bdRateReference.name,'VTM');
  assert.equal(data.bdRateReference.metric,'RGB-PSNR');
  const performance = await page.locator('.card').evaluateAll(cards => cards.map(card => ({
    method:card.dataset.method,model:card.dataset.model,
    context:card.querySelector('.measurement-variant')?.textContent || '',
    metrics:[...card.querySelectorAll('.card-metrics>div')].map(d => ({name:d.querySelector('dt').textContent,value:d.querySelector('dd').textContent})),
    parameter:card.querySelector('.parameter-metric dd').textContent
  })));
  assert.equal(await page.locator('.parameter-metric').count(),methodCount);
  assert.equal(data.models.filter(m => m.bdRate).length,28);
  assert.equal(await page.locator('[data-kodak-point]').count(),0);
  for (const card of performance) {
    const models = data.models.filter(m => methodKey(m) === card.method);
    const chosen = models.find(m => m.bdRate);
    assert.deepEqual(card.metrics.map(m => m.name),['BD-rate','Parameters']);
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
  assert.ok(await page.locator("#benchmark").isVisible());
  assert.ok(await page.locator("#benchmark").evaluate(e => Boolean(e.compareDocumentPosition(document.querySelector("#models")) & Node.DOCUMENT_POSITION_FOLLOWING)));
  assert.equal(await page.locator('#benchmark table').count(),0);
  assert.equal(await page.locator('#protocol').count(),0);
  assert.equal(await page.locator('.curve-controls select').count(),4);
  const desktopCardTop = await page.locator(".card").first().evaluate(e => e.getBoundingClientRect().top);
  assert.ok(desktopCardTop>await page.locator("#benchmark").evaluate(e => e.getBoundingClientRect().bottom),"Cards follow the R-D explorer");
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
  for (const [status,count] of [['partial',1],['review',1],['weights',3]]) {
    await page.selectOption('#status',status);
    assert.equal(await page.locator('.card').count(),count);
    assert.equal(await page.locator('.card [data-compare]').count(),0);
  }
  await page.selectOption('#status','evaluated');
  assert.equal(await page.locator('.card').count(),29);
  await page.locator(".card [data-compare]").first().click();
  await page.waitForSelector(".plot-point");
  assert.ok(await page.locator("#models").isVisible());
  assert.equal(await page.locator("#curve-models input:checked").count(),1);
  await page.locator("#clear-curves").click();
  assert.equal(await page.locator(".plot-point").count(),0);
  assert.ok(await page.locator("#download-csv").isDisabled());
  await page.locator('#curve-models input[value="tinylic-mse"]').check();
  assert.equal(await page.locator("#chart-legend").innerText(),"TinyLIC");
  const plotBeforeSearch = await page.locator('#chart svg.rd-plot').elementHandle();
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
  const visibleMethodNames = await page.locator('.curve-option>span').allTextContents();
  assert.ok(visibleMethodNames.includes('Scale Hyperprior'));
  assert.ok(visibleMethodNames.includes('Joint Hyperprior'));
  assert.ok(visibleMethodNames.includes('Cheng2020'));
  const stroke = await page.locator('.js-line[data-model="tinylic-mse"]').getAttribute("stroke");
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
  assert.equal(await page.locator('#chart svg.rd-plot title').count(),0);
  const plot = await page.locator('#chart svg.rd-plot').boundingBox();
  await page.mouse.move(plot.x+4,plot.y+4);
  assert.equal(await page.locator('.is-active').count(),0);
  await page.mouse.move(to.x,to.y);
  assert.equal(await page.locator('.is-active').count(),1);
  await page.mouse.move(10,180);
  assert.equal(await page.locator('.is-active').count(),0);
  await page.selectOption("#dataset","Tecnick");
  assert.deepEqual(await page.locator("#curve-models input:checked").evaluateAll(es => es.map(e => e.value)),["tinylic-mse"]);
  assert.equal(await page.locator('.js-line[data-model="tinylic-mse"]').getAttribute("stroke"),stroke);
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
  assert.equal(await page.locator('.plot-point').count(),0);
  await page.locator('#curve-models input[value="tinylic-msssim"]').check();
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
  const strokes = await page.locator(".js-line[data-model]").evaluateAll(es => es.map(e => e.getAttribute("stroke")+":"+e.getAttribute("stroke-dasharray")));
  assert.equal(new Set(strokes).size,strokes.length);
  await page.locator("#clear-curves").click(); await page.reload();
  await page.waitForSelector("#curve-models input");
  assert.equal(await page.locator("#curve-models input:checked").count(),0);
  assert.ok(await page.locator("#download-csv").isDisabled());
  for (const id of ["tinylic-mse","hpcm-base-mse","cmic-mse"]) await page.locator(`#curve-models input[value="${id}"]`).check();
  await page.screenshot({path:output+"/after-rd.png"});
  await page.setViewportSize({width:390,height:844});
  await page.waitForFunction(() => {const s=document.querySelector('#chart svg.rd-plot');return s && Math.abs(s.viewBox.baseVal.width-s.getBoundingClientRect().width)<1;});
  const mobileChart = await page.locator("#chart svg.rd-plot").evaluate(e => ({width:e.getBoundingClientRect().width,viewBox:e.getAttribute("viewBox"),effectiveTickFontSize:12*e.getBoundingClientRect().width/e.viewBox.baseVal.width,pointDiameter:e.querySelector('.plot-point').getBoundingClientRect().width}));
  assert.ok(mobileChart.effectiveTickFontSize>=11.5); assert.ok(mobileChart.pointDiameter>=8);
  const psnrTicks = (await page.locator('[data-axis="y"]').allTextContents()).map(Number);
  assert.ok(psnrTicks.length>=3);
  assert.ok(psnrTicks.every(Number.isFinite));
  assert.ok(psnrTicks.slice(2).every((value,i) => Math.abs((value-psnrTicks[i+1])-(psnrTicks[1]-psnrTicks[0]))<1e-8));
  await page.locator('#curve-models input[value="deephq-phase3-progressive-mse"]').check();
  const readoutHeights = [];
  const panelBeforeHover = await page.locator('.chart-panel').boundingBox();
  assert.ok(await page.locator('#point-detail').isHidden());
  for (const point of await page.locator('.plot-point').all()) {
    await point.focus();
    readoutHeights.push(await page.locator('#point-detail').evaluate(e => e.getBoundingClientRect().height));
    assert.ok(!(await page.locator('#point-detail').innerText()).includes('images'));
    assert.ok(!(await page.locator('#point-detail').innerText()).includes('MS-SSIM'));
    const panel = await page.locator('.chart-panel').boundingBox(), detail = await page.locator('#point-detail').boundingBox();
    assert.ok(Math.abs(panel.height-panelBeforeHover.height)<1,'Point readout must not move the chart');
    assert.ok(detail.x>=panel.x && detail.x+detail.width<=panel.x+panel.width+1,'Readout stays inside plot panel');
    assert.ok(detail.y>=panel.y && detail.y+detail.height<=panel.y+panel.height+1,'Readout stays inside plot panel');
  }
  await page.locator('#method-search').focus();
  assert.ok(await page.locator('#point-detail').isHidden());
  await page.locator('#curve-models input[value="deephq-phase3-progressive-mse"]').uncheck();
  await page.screenshot({path:output+"/after-mobile-rd.png"});
  await page.locator("#benchmark").screenshot({path:output+"/after-mobile-rd-full.png"});
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth<=innerWidth));
  await page.goto(baseURL); await page.waitForSelector(".card");
  const mobileCardTop = await page.locator(".card").first().evaluate(e => e.getBoundingClientRect().top);
  assert.ok(mobileCardTop>await page.locator("#benchmark").evaluate(e => e.getBoundingClientRect().bottom),"Mobile cards follow the R-D explorer");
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
  await mobile.locator('#select-all').click();
  const mobileLegend = await mobile.locator('#chart-legend').evaluate(e => ({height:e.clientHeight,content:e.scrollHeight,count:e.children.length}));
  assert.ok(mobileLegend.count>20);
  assert.ok(mobileLegend.height<=96 && mobileLegend.content>mobileLegend.height,'Many selected methods must not push the mobile plot down');
  await mobile.evaluate(() => scrollTo(0,0));
  await mobile.screenshot({path:output+'/mobile-all-curves.png',fullPage:true});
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
  await historyPage.waitForFunction(() => location.hash === '#models');
  assert.equal(await historyPage.locator("#dataset").inputValue(),"Kodak");
  assert.equal(await historyPage.locator("#search").inputValue(),"TinyLIC");
  assert.equal(await historyPage.locator("#sort").inputValue(),"name");
  await historyPage.goBack();
  await historyPage.waitForFunction(() => location.hash === '#benchmark');
  assert.equal(await historyPage.locator("#dataset").inputValue(),"Kodak");
  assert.equal(await historyPage.locator("#metric").inputValue(),"psnr");
  await historyPage.goForward(); await historyPage.waitForFunction(() => location.hash === '#models');
  await historyPage.goForward(); await historyPage.waitForFunction(() => location.hash === '#benchmark');
  assert.equal(await historyPage.locator("#dataset").inputValue(),"Tecnick");
  assert.equal(await historyPage.locator("#metric").inputValue(),"ms_ssim");
  await historyPage.close();
  await checkProductFlow(browser,data,errors);
  await checkSelectionContext(browser,data,errors);
  await checkControlDetails(browser,errors);
  await checkChartKeyboard(browser,errors);
  await require("./check_chart_tools.cjs")({browser,baseURL,output,errors});
  assert.deepEqual(errors,[]);
  assert.ok(!JSON.stringify(data).includes("/home/")); assert.ok(!JSON.stringify(data).includes("/data/cluster/"));
  console.log(JSON.stringify({methods:34,configurations:50,plottedConfigurations:plottedCount,desktopCardTop,mobileCardTop,mobileChart,mobileReadoutHeightRange:[Math.min(...readoutHeights),Math.max(...readoutHeights)],checks:"product workflow (status filter, numeric sort, table, persistent multi-selection, compatible comparison, share/copy fallback, six widths), one evidence-derived status per displayed configuration, Kodak BD-rate vs VTM and matching curve parameter counts, unavailable scores, paper/code references and plotted-only curve entry, filters, Methods search without plot redraw, filtered selection preservation/select matches/clear all/empty state/reload/mobile, method sorting, canonical paper-title search, selected-curve legend, continuous nearest-point hover after click, single highlight, unchanged-point DOM stability, hover exit, bounded point overlays without plot movement or reserved space, bounded mobile legend, regular ticks, tab navigation, selection/color preservation, no protocol control, automatic payload/full-file separation including reload and CSV, bounded MS-SSIM axis, reload/back/forward restoration including empty selection, named CSV export and numeric agreement, keyboard points, full mobile titles/readability/targets/overflow, pan, wheel/box/button zoom, reset/autoscale, zoom preservation, labeled PNG export, no page errors: passed"},null,2));
  await browser.close();
})().catch(e => {console.error(e); process.exit(1);});
