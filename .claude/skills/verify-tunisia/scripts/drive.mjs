// verify-tunisia journeys. Run through `control.sh drive <journey>`, not directly.
// Env: WEB (frontend URL), API (API URL), OUT (evidence dir).
// Each journey writes <step>.png, <step>.aria.txt, network.json and result.json to OUT
// and exits 1 on the first failed assertion (the failure is in result.json too).
import { chromium } from 'playwright';
import { writeFileSync } from 'node:fs';

const { WEB, OUT } = process.env;
const journey = process.argv[2];
const log = { journey, web: WEB, steps: [], network: [] };
const save = () => {
  writeFileSync(`${OUT}/network.json`, JSON.stringify(log.network, null, 2));
  writeFileSync(`${OUT}/result.json`, JSON.stringify({ ...log, network: undefined }, null, 2));
};
const check = (ok, what, detail) => {
  log.steps.push({ ok: !!ok, what, detail });
  console.log(`${ok ? 'PASS' : 'FAIL'} ${what}${detail === undefined ? '' : ' ' + JSON.stringify(detail)}`);
  if (!ok) throw new Error(what);
};

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
// Record every /predict call: what the page sent and what the API answered.
page.on('response', async (res) => {
  if (!res.url().includes('/api/v1/')) return;
  const req = res.request();
  let body = null;
  try { body = await res.json(); } catch { /* not JSON */ }
  log.network.push({ method: req.method(), url: res.url(), status: res.status(), request: req.postDataJSON?.() ?? null, response: body });
});
const shot = async (name) => {
  await page.screenshot({ path: `${OUT}/${name}.png`, fullPage: true });
  writeFileSync(`${OUT}/${name}.aria.txt`, await page.locator('body').ariaSnapshot());
};
const form = () => page.locator('.prediction-form');
const result = () => page.getByRole('region', { name: 'Estimated price' });

async function open() {
  await page.goto(WEB);
  await page.getByRole('heading', { name: 'Tunisia House Price Predictor' }).waitFor();
  // The select is filled from /metadata; wait for a real option, not just the placeholder.
  await page.locator('#location option').nth(2).waitFor({ state: 'attached' });
}

async function fill({ area = 120, rooms = 3, bathrooms = 2, age = 5 } = {}) {
  await page.getByLabel('Area (m²)', { exact: true }).fill(String(area));
  await page.getByLabel('Rooms', { exact: true }).fill(String(rooms));
  await page.getByLabel('Bathrooms', { exact: true }).fill(String(bathrooms));
  await page.getByLabel('Age (years)', { exact: true }).fill(String(age));
}

// Choose a location the way a user does, by its visible label, then submit and
// return the /predict request and response for that click.
async function predictAt(label) {
  await page.getByLabel('Location', { exact: true }).selectOption({ label });
  const chosen = await page.getByLabel('Location', { exact: true }).inputValue();
  const [res] = await Promise.all([
    page.waitForResponse((r) => r.url().endsWith('/api/v1/predict') && r.request().method() === 'POST'),
    page.getByRole('button', { name: 'Predict Price' }).click(),
  ]);
  await result().waitFor();
  return { chosen, sent: res.request().postDataJSON(), got: await res.json(), shown: await result().innerText() };
}

const journeys = {
  // features/predict-price.md
  async predict() {
    await open();
    await fill();
    const r = await predictAt('Hammamet');
    check(r.sent && r.sent.area === 120 && r.sent.rooms === 3 && r.sent.bathrooms === 2 && r.sent.age === 5,
      'request carries the typed numbers', r.sent);
    check(r.got.predicted_price > 0 && r.got.price_low < r.got.predicted_price && r.got.predicted_price < r.got.price_high,
      'API returns an estimate inside its 90% range', r.got);
    const money = (v) => Math.round(v).toLocaleString('en-US');
    check(r.shown.includes(`${r.got.currency} ${money(r.got.predicted_price)}`), 'card shows the API price and currency', r.shown);
    check(/90% range:/.test(r.shown), 'card shows the 90% range');
    check(r.shown.includes('Area: 120 m²') && r.shown.includes('Location: Hammamet'), 'input summary echoes the inputs');
    await shot('predict-1280');
    // Phone width: since #60 crossing 768px keeps the result card; then predict again at 390px.
    await page.setViewportSize({ width: 390, height: 844 });
    check(await result().isVisible(), 'result card survives the resize to 390px');
    await fill();
    const phone = await predictAt('Hammamet');
    check(phone.got.predicted_price === r.got.predicted_price, 'same inputs at 390px give the same estimate');
    await result().scrollIntoViewIfNeeded();
    await shot('predict-390');
  },

  // features/location.md: the chosen location must reach the API and move the price.
  async location() {
    await open();
    await fill();
    const prices = {};
    for (const label of ['La Marsa', 'Djerba', 'Cité El Wafa']) {
      const r = await predictAt(label);
      log.steps.push({ label, sent: r.sent, location_used: r.got.location_used, matched: r.got.location_matched, price: r.got.predicted_price });
      check(r.chosen === label, `select value is "${label}"`, r.chosen);
      check(r.sent?.location === label, `request payload location is "${label}"`, r.sent?.location);
      check(r.got.location_used === label && r.got.location_matched === true,
        `API used "${label}" (not other)`, { location_used: r.got.location_used, location_matched: r.got.location_matched });
      check(r.shown.includes(`Location: ${label}`), `card says Location: ${label}`);
      prices[label] = r.got.predicted_price;
      await shot(`location-${label.replace(/\W+/g, '-').toLowerCase()}`);
    }
    const other = await predictAt('Other area');
    check(other.sent?.location === 'other' && other.got.location_matched === false, '"Other area" sends other, matched false', other.got);
    check(await page.locator('#location-note').isVisible(), 'unknown-area note shows next to Location');
    prices.other = other.got.predicted_price;
    await shot('location-other');
    check(new Set(Object.values(prices).map((p) => p.toFixed(2))).size === 4,
      'each location gives a different price (none collapsed to other)', prices);
  },

  // features/input-validation.md
  async validation() {
    await open();
    await fill({ area: 10 }); // below the trained min from /metadata
    await page.getByLabel('Location', { exact: true }).selectOption({ label: 'Hammamet' });
    const before = log.network.filter((n) => n.url.endsWith('/predict')).length;
    await page.getByRole('button', { name: 'Predict Price' }).click();
    await page.waitForTimeout(500); // proving a request did NOT happen needs a short window
    const area = page.getByLabel('Area (m²)', { exact: true });
    const msg = await area.evaluate((el) => el.validationMessage);
    check(log.network.filter((n) => n.url.endsWith('/predict')).length === before, 'no /predict request for area 10');
    check(msg.length > 0 && (await area.getAttribute('min')) === '51', 'area input carries the trained min (51)', msg);
    const areaAlert = await page.getByRole('alert').allInnerTexts();
    check(areaAlert.some((t) => t.includes('Area must be between')), 'form shows its own area message', areaAlert);
    await shot('validation-area');
    await fill();
    await page.getByLabel('Location', { exact: true }).selectOption({ label: 'Select a location...' });
    await page.getByRole('button', { name: 'Predict Price' }).click();
    await page.waitForTimeout(500);
    const locMsg = await page.getByLabel('Location', { exact: true }).evaluate((el) => el.validationMessage);
    check(locMsg.length > 0 && log.network.filter((n) => n.url.endsWith('/predict')).length === before,
      'empty location blocks submit, no request', locMsg);
    const locAlert = await page.getByRole('alert').allInnerTexts();
    check(locAlert.some((t) => t.includes('Please select a location.')), 'form shows its own location message', locAlert);
    await shot('validation-location');
  },

  // features/model-story.md
  async story() {
    await open();
    for (const [tab, heading] of [['Frontend', 'Frontend Architecture'], ['Backend', 'Backend Architecture'],
      ['Deployment', 'Deployment Pipeline'], ['Machine Learning', 'Machine Learning Pipeline']]) {
      await page.getByRole('tab', { name: tab }).click();
      check(await page.getByRole('heading', { name: heading }).isVisible(), `tab ${tab} shows "${heading}"`);
    }
    const meta = log.network.find((n) => n.url.endsWith('/metadata'))?.response;
    const q = meta?.quality?.overall;
    check(q, '/metadata sends quality figures', meta?.quality ?? null);
    const section = page.locator('section', { has: page.getByRole('heading', { name: '4. How Good Is It' }) });
    const text = await section.innerText();
    check(text.includes(`${q.median_abs_pct_error.toFixed(1)}%`) && text.includes(`${Math.round(q.share_within_20_pct * 100)}%`),
      'How Good Is It shows the API figures', text.slice(-400));
    await section.scrollIntoViewIfNeeded();
    await shot('story-quality');
  },
};

let code = 0;
try {
  if (!journeys[journey]) throw new Error(`unknown journey "${journey}"; one of: ${Object.keys(journeys).join(', ')}`);
  await journeys[journey]();
  log.ok = true;
} catch (e) {
  log.ok = false;
  log.error = String(e?.message ?? e);
  console.log(`FAIL ${log.error}`);
  await shot('failure').catch(() => {});
  code = 1;
} finally {
  save();
  await browser.close();
}
process.exit(code);
