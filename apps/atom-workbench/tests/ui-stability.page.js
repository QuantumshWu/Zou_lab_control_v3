// Evaluated in the built Atom Workbench page (dist/index.html) by ui-stability.test.mjs: every interaction a user makes
// on the default scene -- a state picked on the levels chart or in its pickers, a disclosure opened, a page shown and
// shown again, a unit switched, a number with more digits, the population controls, another object picked -- leaves
// what stands around it where it was: the boxes of the window's frame and of the page's controls are compared before
// and after (0.5 px). Returns {passed, checks, failures}.
const wait = (ms = 60) => new Promise(resolve => setTimeout(resolve, ms));
const frames = async () => { for (let i = 0; i < 3; i++) await new Promise(resolve => requestAnimationFrame(() => resolve())); await wait(); };
const visible = node => node.getClientRects().length > 0 && getComputedStyle(node).visibility !== 'hidden';
const FRAME = ['.header', '.header > *', '#status', '.scene-panel', '.main-tabs', '.main-tabs .tab-bar', '.main-tabs .tab', '.inspector-panel'];
const PAGE = ['.tab-page:not([hidden]) .page-title > *', '.tab-page:not([hidden]) .population-toolbar > *', '.tab-page:not([hidden]) .population-data > *',
  '.tab-page:not([hidden]) .chart-surface', '.tab-page:not([hidden]) .state-selection-panel', '.tab-page:not([hidden]) .selection-top > *',
  '.tab-page:not([hidden]) .selection-pair > *', '.tab-page:not([hidden]) .selection-endpoint > *', '.tab-page:not([hidden]) .selection-actions > *',
  '.tab-page:not([hidden]) .pair-grid', '.tab-page:not([hidden]) .pair-form .field-label', '.tab-page:not([hidden]) .pair-form input',
  '.tab-page:not([hidden]) .pair-form select', '.tab-page:not([hidden]) .mark-editor > *'];
const INSPECTOR = ['.inspector-panel .field-label', '.inspector-panel .field-control', '.inspector-panel .field-control > *', '.inspector-panel .section-title'];
const pick = selectors => selectors.flatMap(selector => [...document.querySelectorAll(selector)].filter(visible).map(node => ({ selector, node })));
const box = node => { const r = node.getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; };
const failures = [], checks = [];
/** `act` changes something; every watched element that existed before must keep its box. */
async function check(name, selectors, act) {
  checks.push(name);
  await frames();
  const before = pick(selectors).map(item => ({ ...item, box: box(item.node) }));
  try { await act(); } catch (error) { failures.push(`${name}: the action failed: ${error}`); return; }
  await frames();
  for (const item of before) {
    if (!item.node.isConnected || !visible(item.node)) continue;
    const after = box(item.node);
    const moved = item.box.findIndex((value, k) => Math.abs(value - after[k]) > 0.5);
    if (moved >= 0) {
      const what = `${item.node.tagName.toLowerCase()}${item.node.id ? '#' + item.node.id : ''}.${[...item.node.classList].join('.')} "${(item.node.textContent ?? '').trim().slice(0, 30)}"`;
      failures.push(`${name}: ${item.selector} ${what} ${['left', 'top', 'width', 'height'][moved]} ${item.box[moved].toFixed(1)} -> ${after[moved].toFixed(1)}`);
    }
  }
}
const click = node => { node.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, button: 0, pointerId: 1 })); node.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }));
  node.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, button: 0, pointerId: 1 })); node.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 })); node.dispatchEvent(new MouseEvent('click', { bubbles: true, button: 0 })); };
const tab = words => [...document.querySelectorAll('.main-tabs .tab')].find(node => node.textContent.trim() === words);
const show = words => tab(words).dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }));
const field = words => [...document.querySelectorAll('.inspector-panel .field')].find(node => node.querySelector('.field-label')?.textContent.trim().startsWith(words));
/** A tree combo's pick: its box pressed, then a leaf of its tree let go on (groups opened on the way). */
async function treePick(select, index) {
  select.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 })); await frames();
  const list = document.querySelector('.tree-combo-list:popover-open');
  if (!list) throw Error('no tree opened');
  // Every group opened, those inside an opened one too.
  for (let closed = list.querySelectorAll('.tree-row.heading:not(.open)'), pass = 0; closed.length && pass < 4; closed = list.querySelectorAll('.tree-row.heading:not(.open)'), pass++) {
    for (const heading of closed) heading.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, button: 0 }));
    await frames();
  }
  const leaves = [...document.querySelectorAll('.tree-combo-list:popover-open .tree-row.leaf')];
  const leaf = leaves[index] ?? leaves.at(-1);
  if (!leaf) throw Error('no leaf');
  leaf.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, button: 0 }));
}

show('能级与跃迁'); await frames();
const ALL = [...FRAME, ...PAGE];
// The levels chart: a state clicked takes label 1, another label 2, then a third replaces 2; then the labels cleared.
const nodes = () => [...document.querySelectorAll('.tab-page:not([hidden]) .level-node')];
await check('a state clicked on the chart (label 1)', ALL, async () => click(nodes()[0]));
await check('another state clicked (label 2)', ALL, async () => click(nodes().at(-1)));
await check('a third state clicked (replaces 2)', ALL, async () => click(nodes()[Math.floor(nodes().length / 2)]));
for (const [index, id] of [[0, 'label-first'], [5, 'label-second'], [40, 'label-first']]) {
  await check(`a state picked in the ${id} picker`, ALL, async () => treePick(document.querySelector(`#${id} select`), index));
}
await check('the labels swapped', ALL, async () => click(document.querySelector('#label-swap, .selection-pair button')));
await check('the labels cleared', ALL, async () => click([...document.querySelectorAll('.tab-page:not([hidden]) button')].find(node => node.textContent.trim() === '清除')));
// A disclosure opened under the chart: nothing above it moves.
await check('a disclosure opened', ALL, async () => { const summary = document.querySelector('.tab-page:not([hidden]) .details-card summary'); if (summary) click(summary); });
// 跃迁矩元 (a fluent TableView): a row picked picks its pair, the table and everything else standing still.
const transitionRows = () => [...document.querySelectorAll('.tab-page:not([hidden]) .transition-table .table-row:not(.head)')];
if (!transitionRows().length) failures.push('跃迁矩元: no rows');
for (const at of [0, 2]) await check(`a transition picked (${at})`, [...ALL, '.tab-page:not([hidden]) .transition-table', '.tab-page:not([hidden]) .transition-table .table-row.head > *'], async () => click((transitionRows()[at] ?? transitionRows().at(-1)).firstElementChild));
if (!document.querySelector('#label-first select')?.value) failures.push('a transition picked: its pair not labelled');
// The two-state panel (ui-design.md §1.8): a light selected and none, f_ref and each unit changed, the pair swapped --
// nothing moves; its rows always there; its two forms' columns aligned (each label's left edge, each value box's and
// unit picker's left and right edges the same down a form).
const pairRow = name => document.querySelector(`#selection-readout [data-field="${name}"]`);
const PAIR_ROWS = ['pair-frequency', 'pair-base', 'pair-shift', 'pair-dipole', 'pair-rabi', 'pair-population'];
const pairRowsThere = when => { const missing = PAIR_ROWS.filter(name => !pairRow(name)); if (missing.length) failures.push(`${when}: the panel has no ${missing.join(', ')}`); };
pairRowsThere('a pair labelled');
// The panel in sight, as for a hand that picks in it (a box partly below the page's edge scrolls it when focused).
document.querySelector('#selection-readout').scrollIntoView({ block: 'nearest' }); await frames();
const laserObject = () => document.querySelector('.scene-object .object-select[data-object-kind="laser"]');
await check('a light selected (Ω/2π read on it)', ALL, async () => click(laserObject()));
if (!/^[≈\d+−-]/.test(pairRow('pair-rabi')?.querySelector('input')?.value ?? '')) failures.push(`a light selected: Ω/2π reads "${pairRow('pair-rabi')?.querySelector('input')?.value}"`);
await check('another object selected (no light: Ω/2π a dash)', ALL, async () => click(document.querySelector('.scene-object .object-select[data-object-kind="field"]')));
if (!pairRow('pair-rabi')?.querySelector('input')?.title) failures.push('no light selected: Ω/2π says no reason');
await check('a light selected again', ALL, async () => click(laserObject()));
for (const [what, select, index] of [['f_ref absolute', () => pairRow('pair-base')?.querySelector('select'), 0], ['f_ref a laser', () => pairRow('pair-base')?.querySelector('select'), 1000],
  ['f₁₂ − f_ref in kHz', () => pairRow('pair-shift')?.querySelector('select.unit-picker'), 1], ['f₁₂ in mK', () => pairRow('pair-frequency')?.querySelector('select.unit-picker'), 1000],
  ['|d₁₂| in C·m', () => pairRow('pair-dipole')?.querySelector('select.unit-picker'), 1], ['Ω/2π in kHz', () => pairRow('pair-rabi')?.querySelector('select.unit-picker'), 0],
  ['f_ref the default again', () => pairRow('pair-base')?.querySelector('select'), -1]]) {
  await check(`the pair panel: ${what}`, ALL, async () => {
    const node = select(); if (!node) throw Error('no box');
    if (index < 0) { node.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 })); await frames(); document.querySelector('.tree-combo-list:popover-open .tree-row:not(.heading):not(.leaf)')?.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, button: 0 })); }
    else await treePick(node, index);
  });
}
await check('the pair swapped (panel)', ALL, async () => click(document.querySelector('#label-swap button, #label-swap')));
pairRowsThere('the panel used');
document.querySelectorAll(':popover-open').forEach(node => node.hidePopover());
for (const [k, side] of [...document.querySelectorAll('#selection-readout .pair-form')].entries()) {
  const edges = (selector, key) => [...side.querySelectorAll(selector)].filter(visible).map(node => node.getBoundingClientRect()[key]);
  const same = (values, what) => { if (values.length > 1 && Math.max(...values) - Math.min(...values) > 0.5) failures.push(`the pair panel's ${k ? 'right' : 'left'} form: ${what} not aligned (${values.map(v => v.toFixed(1)).join(', ')})`); };
  same(edges('.field-label', 'left'), 'labels');
  for (const key of ['left', 'right']) { same(edges('.spin', key), `value boxes' ${key} edges`); same(edges('select.unit-picker', key), `unit pickers' ${key} edges`); }
}
{ // The pair row and the actions stand at the forms' outer edges.
  const box = selector => document.querySelector(`#selection-readout ${selector}`)?.getBoundingClientRect();
  const grid = box('.pair-grid'), forms = [...document.querySelectorAll('#selection-readout .pair-form')].map(node => node.getBoundingClientRect());
  if (grid && forms.length === 2 && (Math.abs(forms[0].left - grid.left) > 0.5 || Math.abs(forms[1].right - grid.right) > 0.5)) failures.push('the pair panel: its forms do not reach its edges');
  for (const selector of ['.selection-top', '.selection-actions']) { const row = box(selector); if (grid && row && (Math.abs(row.left - grid.left) > 0.5 || Math.abs(row.right - grid.right) > 0.5)) failures.push(`the pair panel: ${selector} not on the forms' edges`); }
}
{ // What is drawn starts at one left edge down the panel (the user's, 2026-12-12: "nu_12 那几个字母左边缘感觉不对齐"):
  // the ❶ badge's disc, each left-form label's first letter as its glyph is inked (an italic f's ink starts right of its
  // box: the canvas's measure of that glyph in that font), and the details card below -- ink, not boxes.
  const canvas = document.createElement('canvas').getContext('2d');
  const inkLeft = node => {
    const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT); let text;
    while ((text = walker.nextNode()) && !text.data.trim());
    if (!text) return NaN;
    const at = text.data.search(/\S/), range = document.createRange(); range.setStart(text, at); range.setEnd(text, at + 1);
    const style = getComputedStyle(text.parentElement);
    canvas.font = `${style.fontStyle} ${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
    return range.getBoundingClientRect().left - canvas.measureText(text.data[at]).actualBoundingBoxLeft;
  };
  const panel = document.querySelector('#selection-readout'), left = panel?.querySelector('.pair-form');
  const lefts = [['❶', panel?.querySelector('.selection-index circle')?.getBoundingClientRect().left],
    ...[...(left?.querySelectorAll('.field-label') ?? [])].filter(visible).map(node => [node.textContent.trim(), inkLeft(node)]),
    ['详情卡', document.querySelector('.tab-page:not([hidden]) .details-card')?.getBoundingClientRect().left]]
    .filter(([, x]) => Number.isFinite(x));
  const xs = lefts.map(([, x]) => x);
  // Within 1.5 px: an italic letter's slant takes its ink a pixel left of its box (measured 2026-12-12: f 250, ❶ and the card 251).
  if (Math.max(...xs) - Math.min(...xs) > 1.5) failures.push(`the pair panel: its left edges differ (${lefts.map(([what, x]) => `${what} ${x.toFixed(1)}`).join(', ')})`);
}
// The population controls.
// The levels page shows the atom at rest only: its toolbar names it and has no mode chooser and no time slider.
{
  const toolbar = document.querySelector('.tab-page:not([hidden]) .population-toolbar');
  if (toolbar?.querySelector('select, input[type=range]')) failures.push('the levels toolbar has a mode chooser or a slider');
  if (toolbar?.querySelector('#population-kind')?.textContent.trim() !== '静止原子 p̄') failures.push('the levels toolbar does not say 静止原子 p̄');
}
// A result arriving and its accuracy warning coming, changing, waiting dimmed for the next answer and going: no solver
// here, so the toolbar is set as populationToolbar sets it (the warning's words, its outdated class, the totals' values).
{
  const TOOLBAR = [...FRAME, '.tab-page:not([hidden]) .population-toolbar > *', '.tab-page:not([hidden]) .population-data > *', '.tab-page:not([hidden]) .chart-surface'];
  const warning = document.querySelector('#population-accuracy'), words = warning?.querySelector('.population-accuracy-words');
  if (!words) failures.push('the levels toolbar has no accuracy warning in its place');
  else {
    const totals = () => [...document.querySelectorAll('.tab-page:not([hidden]) .population-data .slot')];
    await check('a result arriving (the totals filled)', TOOLBAR, async () => totals().forEach((node, i) => { node.textContent = ['0.03%', '99.97%', '100.00%'][i] ?? '1%'; }));
    for (const [what, text] of [['comes', '⚠ 误差 5.2%'], ['grows', '⚠ 误差 100%'], ['is unread', '⚠ 误差未读出'], ['reads two digits', '⚠ 误差 12%']])
      await check(`the accuracy warning ${what}`, TOOLBAR, async () => { words.textContent = text; });
    await check('the accuracy warning waits dimmed for the next answer', TOOLBAR, async () => warning.classList.add('outdated'));
    { const probe = document.createElement('span'); probe.style.color = 'var(--disabled-ink)'; document.body.append(probe);
      if (getComputedStyle(words).color !== getComputedStyle(probe).color) failures.push('the waiting accuracy warning is not in the pending (disabled) ink');
      probe.remove(); }
    // An answer without populations to colour by (布居未定义): its own words, none -- the outdated mark and the last words go.
    await check('an answer without populations clears the waiting warning', TOOLBAR, async () => { warning.classList.remove('outdated'); words.textContent = ''; });
    if (warning.classList.contains('outdated') || words.textContent) failures.push('an answer without populations: the warning still waits or speaks');
    await check('the accuracy warning comes again', TOOLBAR, async () => { words.textContent = '⚠ 误差 5.2%'; });
    await check('the accuracy warning goes', TOOLBAR, async () => { words.textContent = ''; });
    if (!(warning.getBoundingClientRect().width > 0)) failures.push('the accuracy warning keeps no place when empty');
    await check('the totals emptied', TOOLBAR, async () => totals().forEach(node => { node.textContent = '—'; }));
  }
}
await check('the time segmented', ALL, async () => { const segment = [...document.querySelectorAll('.tab-page:not([hidden]) .population-toolbar .segmented button')].at(-1); if (segment) click(segment); });
// A reference laser (参考激光) added through 参考's ＋ menu is drawn in the levels chart as a laser is, dashed; a click on
// its arrow selects it.
{
  document.querySelector('#add-reference').click(); await frames();
  const item = [...document.querySelectorAll('.menu-item')].find(node => node.textContent.trim() === '参考激光');
  if (!item) failures.push('参考 ＋: no 参考激光 item'); else { item.click(); await frames(); }
  const arrow = document.querySelector('#levels-chart .reference-laser-marker line[stroke-dasharray]');
  if (!arrow) failures.push('a reference laser: no dashed arrow in the levels chart');
  else {
    click(document.querySelector('#levels-chart .levels-svg')); await frames();
    if (document.querySelector('#levels-chart .reference-laser-marker.active')) failures.push('a reference laser: still selected after a click on empty space');
    click(document.querySelector('#levels-chart .reference-laser-marker')); await frames();
    if (!document.querySelector('#levels-chart .reference-laser-marker.active')) failures.push('a reference laser: its arrow clicked does not select it');
  }
}
// The groups' eyes (激光, 光镊, 参考): each hides its group's marks in the levels chart (and the 3D view) and moves nothing --
// not in the scene list, not in the chart. A reference level first, so that 参考 hides its column too.
{
  document.querySelector('#add-reference').click(); await frames();
  [...document.querySelectorAll('.menu-item')].find(node => node.textContent.trim() === '参考能级')?.click(); await frames();
  click(document.querySelector('#levels-chart .levels-svg')); await frames();
  const SCENE = [...FRAME, '.scene-panel .title-row > *', '.scene-panel .scene-object', '.scene-panel .scene-object > *', '.tab-page:not([hidden]) .chart-surface'];
  const marks = group => [...document.querySelectorAll('#levels-chart .laser-energy-marker')].filter(node => group === 'reference' ? node.classList.contains('reference-laser-marker') : !node.classList.contains('reference-laser-marker'));
  for (const group of ['laser', 'tweezer', 'reference']) {
    const eye = document.querySelector(`#${group}-eye`);
    if (!eye) { failures.push(`no eye for ${group}`); continue; }
    const before = marks(group).length;
    // The chart is drawn anew: what stays keeps its place by its own name (the states' lines, the other arrows' names).
    const places = () => ({ view: document.querySelector('#levels-chart .levels-svg')?.getAttribute('viewBox'),
      states: Object.fromEntries([...document.querySelectorAll('#levels-chart .level-node[data-state] .state-energy')].map(node => [node.closest('[data-state]').dataset.state, `${node.getAttribute('x1')},${node.getAttribute('y1')}`])),
      names: Object.fromEntries([...document.querySelectorAll('#levels-chart .laser-energy-marker')].map(node => [node.dataset.laserId, node.querySelector('text')?.getAttribute('y')])) });
    const placed = places();
    await check(`the ${group} eye: hidden`, SCENE, async () => click(eye));
    const now = places();
    if (now.view !== placed.view) failures.push(`the ${group} eye: the chart's size ${placed.view} -> ${now.view}`);
    for (const [key, at] of [...Object.entries(now.states), ...Object.entries(now.names)]) { const was = placed.states[key] ?? placed.names[key]; if (was !== at) failures.push(`the ${group} eye: ${key} moved ${was} -> ${at}`); }
    if (eye.getAttribute('aria-pressed') !== 'true') failures.push(`the ${group} eye does not say hidden`);
    if (group === 'reference') {
      if (marks('reference').length) failures.push('参考 hidden: a reference laser arrow drawn');
      if (document.querySelector('#levels-chart .reference-node') || [...document.querySelectorAll('#levels-chart text')].some(node => node.textContent === '参考能级')) failures.push('参考 hidden: the reference levels drawn');
    } else if (group === 'laser' && (!before || marks('laser').length >= before)) failures.push(`激光 hidden: the lasers' arrows ${before} -> ${marks('laser').length}`);
    await check(`the ${group} eye: shown again`, SCENE, async () => click(eye));
    if (group === 'reference' && !document.querySelector('#levels-chart .reference-node')) failures.push('参考 shown again: no reference level');
  }
}
// 布居演化's controls: the curves' disclosure opened, a curve ticked, the chart's quantity and its scale switched.
const DYNAMICS = [...FRAME, '.tab-page:not([hidden]) .dynamics-controls', '.tab-page:not([hidden]) .dynamics-controls > *', '.tab-page:not([hidden]) .page-title > *'];
show('布居演化'); await frames();
// Opening it gives it room under it: what stands beside and above it stays.
await check('the curves disclosure opened', [...FRAME, '.tab-page:not([hidden]) .page-title > *'], async () => click(document.querySelector('.tab-page:not([hidden]) .monitor-controls > summary')));
await check('a curve ticked', DYNAMICS, async () => click(document.querySelector('.tab-page:not([hidden]) .monitor-controls .check')));
for (const index of [1, 0]) await check(`the chart quantity ${index}`, DYNAMICS, async () => click(document.querySelectorAll('.tab-page:not([hidden]) .page-title .segmented button')[index]));
// 方向与偏振's legend: a beam picked shows its angles and shares in fixed slots.
show('方向与偏振'); await frames();
for (const index of [1, 0]) await check(`a beam picked in the legend (${index})`, [...FRAME, '.tab-page:not([hidden]) .space-legend', '.tab-page:not([hidden]) .atom-space3d'],
  async () => click(document.querySelectorAll('.tab-page:not([hidden]) .space-legend button')[index]));
// 方向与偏振 shown again and again: its 3D view is drawn in the task that shows the page, so the first frame painted is
// the finished picture (no pixel undrawn, nothing black) and nothing on the page moves from that frame on.
const SPACE = ['.tab-page:not([hidden]) .page-title > *', '.tab-page:not([hidden]) .atom-space3d', '.tab-page:not([hidden]) .space-legend',
  '.tab-page:not([hidden]) .space-legend > *'];
/** The 3D view's two canvases as they stand before the browser paints: the shares of their pixels undrawn, black and inked. */
const picture = () => {
  const view = document.querySelector('.space-page .atom-space3d');
  if (!view) return { mounted: false };
  const [depth, overlay] = view.querySelectorAll('canvas');
  const scratch = document.createElement('canvas'); scratch.width = depth.width; scratch.height = depth.height;
  const ink = scratch.getContext('2d', { willReadFrequently: true }); ink.drawImage(depth, 0, 0); ink.drawImage(overlay, 0, 0, depth.width, depth.height);
  const data = ink.getImageData(0, 0, scratch.width, scratch.height).data, n = data.length / 4; let blank = 0, black = 0, marks = 0;
  for (let i = 0; i < data.length; i += 4) {
    if (data[i + 3] < 255) blank++; else if (data[i] < 40 && data[i + 1] < 40 && data[i + 2] < 40) black++; else if (data[i] < 250 || data[i + 1] < 250 || data[i + 2] < 250) marks++;
  }
  return { blank: blank / n, black: black / n, marks: marks / n, sized: depth.width === Math.round(view.clientWidth) && depth.height === Math.round(view.clientHeight) && overlay.width === depth.width && overlay.height === depth.height };
};
let lastSpace;
for (let visit = 1; visit <= 3; visit++) {
  const name = `the 方向与偏振 page shown (${visit}): its first frame`;
  checks.push(name);
  show('能级与跃迁'); await frames();
  show('方向与偏振'); await Promise.resolve();  // the app's microtask ran: the page is as its first frame paints it
  const first = pick(SPACE).map(item => ({ ...item, box: box(item.node) })), seen = picture();
  if (seen.mounted === false || seen.blank > 0 || seen.black > 0.005 || seen.marks < 0.02 || !seen.sized) failures.push(`${name}: not the finished picture ${JSON.stringify(seen)}`);
  await frames();
  for (const item of [...first, ...(lastSpace ?? [])]) {
    if (!item.node.isConnected || !visible(item.node)) { failures.push(`${name}: ${item.selector} gone`); continue; }
    const after = box(item.node), moved = item.box.findIndex((value, k) => Math.abs(value - after[k]) > 0.5);
    if (moved >= 0) failures.push(`${name}: ${item.selector} ${['left', 'top', 'width', 'height'][moved]} ${item.box[moved].toFixed(1)} -> ${after[moved].toFixed(1)}`);
  }
  lastSpace = pick(SPACE).map(item => ({ ...item, box: box(item.node) }));
}
// With the field animation on, the 3D view draws nothing while its page is hidden, and draws again when it shows.
checks.push('the 3D view idle while hidden, its field animation on');
{
  let draws = 0; const clear = CanvasRenderingContext2D.prototype.clearRect;
  CanvasRenderingContext2D.prototype.clearRect = function (...args) { if (this.canvas.classList.contains('space-canvas')) draws++; return clear.apply(this, args); };
  const animation = document.querySelector('.space-page .row-switch');
  animation.click(); await wait(300);
  show('能级与跃迁'); await frames(); draws = 0; await wait(1000);
  if (draws) failures.push(`the 3D view drew ${draws} frames in 1 s while hidden`);
  show('方向与偏振'); await wait(300);
  if (draws < 3) failures.push(`the field animation did not resume on show (${draws} frames in 0.3 s)`);
  animation.click(); await frames();
  CanvasRenderingContext2D.prototype.clearRect = clear;
}
// 激光 hidden: the lasers leave the 3D view's legend (and its picture); the tweezer stays.
{
  const legendLasers = () => [...document.querySelectorAll('.tab-page:not([hidden]) .space-legend [data-laser-id]')].map(node => node.textContent.trim());
  const before = legendLasers();
  await check('the laser eye: hidden on the 3D page', [...FRAME, '.tab-page:not([hidden]) .atom-space3d', '.scene-panel .title-row > *'], async () => click(document.querySelector('#laser-eye')));
  const after = legendLasers();
  if (!(after.length === 1 && before.length > 1)) failures.push(`激光 hidden: the 3D legend lists ${before.length} -> ${after.length} beams (${after.join(', ')})`);
  click(document.querySelector('#laser-eye')); await frames();
  if (legendLasers().length !== before.length) failures.push('激光 shown again: the 3D legend did not come back');
}
// A group hidden on 方向与偏振 is redrawn at once; one hidden while the page is away is honoured on the first frame after
// the switch (fewer inked pixels than with every beam, none undrawn).
checks.push('a group hidden on the 3D page redraws it at once; hidden away, on its first frame');
{
  let draws = 0; const clear = CanvasRenderingContext2D.prototype.clearRect;
  CanvasRenderingContext2D.prototype.clearRect = function (...args) { if (this.canvas.classList.contains('space-canvas')) draws++; return clear.apply(this, args); };
  await frames(); draws = 0;
  click(document.querySelector('#tweezer-eye')); await frames();
  if (!draws) failures.push('the tweezer eye on the 3D page: no redraw');
  click(document.querySelector('#tweezer-eye')); await frames();
  CanvasRenderingContext2D.prototype.clearRect = clear;
  // Both pictures as the first frame paints them (the view's canvases are read before the browser paints).
  show('能级与跃迁'); await frames();
  show('方向与偏振'); await Promise.resolve();
  const all = picture();
  await frames(); show('能级与跃迁'); await frames();
  click(document.querySelector('#laser-eye')); await frames();
  show('方向与偏振'); await Promise.resolve();
  const hidden = picture();
  if (hidden.blank > 0 || !(hidden.marks < all.marks)) failures.push(`激光 hidden away: the 3D view's first frame ${JSON.stringify(hidden)} against ${JSON.stringify(all)}`);
  await frames(); click(document.querySelector('#laser-eye')); await frames();
}
show('能级与跃迁'); await frames();
// The status line: a solve's course and the model-scope mark come and go on it, its height and the workspace staying.
if (!document.querySelector('#status #solve-progress') || !document.querySelector('#status #model-scope') || document.querySelector('.status-band, .model-scope:not(#model-scope)'))
  failures.push('the course and the scope mark are not on the status line (or a band under it is back)');
// A long course stands where the app puts one (#solve-progress, after the status words; the app hides its own again
// whenever it redraws, so a copy of its markup stands in).
const longCourse = document.createElement('div');
longCourse.className = 'course-strip';
longCourse.innerHTML = `<ol class="course">${Array.from({ length: 12 }, (_, i) => `<li class="course-node" data-state="${i ? 'pending' : 'current'}"><span class="course-dot"></span><span class="course-label">第 ${i + 1} 步 求解运动方程</span><span class="course-detail">细节</span></li>`).join('<li class="course-link"></li>')}</ol><span class="course-words">00:12</span>`;
for (const [what, toggle] of [['a long course shown on the status line', () => { document.querySelector('#solve-progress').after(longCourse); }],
  ['the course gone', () => {
    // Still shown here: one line inside the status line, cut where it is short.
    const line = document.querySelector('#status').getBoundingClientRect(), own = longCourse.getBoundingClientRect();
    if (!own.width || own.top < line.top - 0.5 || own.bottom > line.bottom + 0.5 || longCourse.scrollWidth <= longCourse.clientWidth)
      failures.push(`the long course is not one cut line inside the status line (${own.top.toFixed(1)}..${own.bottom.toFixed(1)} in ${line.top.toFixed(1)}..${line.bottom.toFixed(1)}, ${longCourse.scrollWidth}/${longCourse.clientWidth})`);
    longCourse.remove(); }],
  ['the scope mark shown', () => { const mark = document.querySelector('#model-scope'); mark.style.visibility = ''; mark.inert = false; }],
  ['the scope mark gone', () => { const mark = document.querySelector('#model-scope'); mark.style.visibility = 'hidden'; mark.inert = true; }]])
  await check(what, FRAME, async () => toggle());
// Pages shown and shown again: the frame stands still.
for (const words of ['布居演化', '方向与偏振', '能级与跃迁']) await check(`the ${words} page shown`, FRAME, async () => show(words));
// The inspector (the first laser): a unit switched, a number with more digits, each row and the frame standing still.
await check('the power unit switched', [...FRAME, ...INSPECTOR], async () => {
  const unit = field('功率')?.querySelector('select.unit-picker');
  if (!unit) throw Error('no power unit');
  unit.value = [...unit.options].map(option => option.value).find(value => value !== unit.value && value !== '');
  unit.dispatchEvent(new Event('change', { bubbles: true }));
});
await check('a power with more digits', [...FRAME, ...INSPECTOR], async () => {
  const input = field('功率')?.querySelector('input');
  input.focus(); input.value = '3.141592653'; input.dispatchEvent(new Event('input', { bubbles: true })); input.dispatchEvent(new Event('change', { bubbles: true })); input.blur();
});
// Another object picked in the scene: the frame stands still (the inspector's content is the new object's).
await check('another object picked', FRAME, async () => click(document.querySelectorAll('.scene-object .object-select')[1]));
// The laser's frequency base switched to absolute, a transition and another laser: the same rows, none added or
// removed (the computed f stays a row of its own), and the frame standing still.
const rows = () => [...document.querySelectorAll('.inspector-panel .field')].filter(node => visible(node.querySelector('.field-control') ?? node)).map(node => node.dataset.field ?? node.querySelector('.field-label')?.textContent.trim());
const baseSelect = () => document.querySelector('.inspector-panel [data-field="frequency-base"] select');
// A laser in the inspector: the first object with a frequency base.
for (const object of document.querySelectorAll('.scene-object .object-select')) { if (baseSelect()) break; click(object); await frames(); }
const rowsBefore = rows().join(' | ');
if (!rows().includes('frequency')) failures.push(`the laser inspector: no computed f row (${rowsBefore})`);
/** The first leaf under the group whose heading starts with `heading` (its groups opened on the way, one a pass). */
async function treePickUnder(select, heading) {
  select.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 })); await frames();
  const list = document.querySelector('.tree-combo-list:popover-open');
  if (!list) throw Error('no tree opened');
  const rows = () => [...list.querySelectorAll('.tree-row')];
  for (let pass = 0; pass < 8; pass++) {
    const start = rows().findIndex(row => row.classList.contains('heading') && row.textContent.trim().startsWith(heading));
    if (start < 0) throw Error(`no group ${heading}`);
    const next = rows().slice(start).find((row, k) => k && (row.classList.contains('leaf') || !row.classList.contains('open')));
    if (!rows()[start].classList.contains('open')) rows()[start].dispatchEvent(new PointerEvent('pointerup', { bubbles: true, button: 0 }));
    else if (next?.classList.contains('leaf')) { next.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, button: 0 })); return; }
    else if (next) next.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, button: 0 }));
    await frames();
  }
  throw Error(`no leaf under ${heading}`);
}
for (const [kind, heading] of [['absolute', '绝对'], ['transition', '零场'], ['laser', '激光']]) {
  await check(`the frequency base switched (${kind})`, FRAME, async () => treePickUnder(baseSelect(), heading));
  await frames();
  if (!(baseSelect()?.value ?? '').startsWith(kind)) failures.push(`the frequency base switched (${kind}): the base is ${baseSelect()?.value}`);
  const now = rows().join(' | ');
  if (now !== rowsBefore) failures.push(`the frequency base switched (${kind}): rows ${rowsBefore} -> ${now}`);
}
// The tweezer's inspector: under its beam's rows three greyed trap frequencies and 阱深, in that order, each a number
// computed by the page (no solver here) with what it is in its tip, the depth's unit picker live (mK first, then μK);
// its power and its waist edited and the depth's unit switched, nothing in the inspector moves.
await check('the tweezer picked', FRAME, async () => click(document.querySelector('.scene-object .object-select[data-object-kind="tweezer"]')));
const TRAP_ROWS = ['阱频 x', '阱频 y', '阱频 z', '阱深'];
function trapRowsRead(when) {
  const rows = TRAP_ROWS.map(words => field(words));
  if (rows.some(row => !row)) { failures.push(`${when}: the trap rows are not ${TRAP_ROWS.join(', ')} (${rows.map(row => !!row)})`); return; }
  if (rows.some((row, k) => k && !(rows[k - 1].compareDocumentPosition(row) & Node.DOCUMENT_POSITION_FOLLOWING) || row.parentElement !== rows[0].parentElement))
    failures.push(`${when}: the trap rows are not in order in one section`);
  for (const [k, row] of rows.entries()) {
    const input = row.querySelector('input');
    if (!input?.disabled) failures.push(`${when}: ${TRAP_ROWS[k]} is not greyed`);
    if (!/^≈ \d/.test(input?.value ?? '')) failures.push(`${when}: ${TRAP_ROWS[k]} reads "${input?.value}", not a number`);
    if (!input?.title) failures.push(`${when}: ${TRAP_ROWS[k]} has no tip`);
  }
  const unit = rows[3].querySelector('select.unit-picker');
  if (!unit || unit.disabled || [...unit.options].map(option => option.value).filter(Boolean).join(',') !== 'mK,μK') failures.push(`${when}: 阱深's unit picker is not live with mK, μK`);
}
trapRowsRead('the tweezer picked');
if (field('阱深')?.querySelector('select.unit-picker')?.value !== 'mK') failures.push('阱深 is not shown in mK first');
const depthShown = () => field('阱深')?.querySelector('input')?.value;
for (const [words, digits] of [['功率', '7.2512345'], ['束腰', '1.2345678']]) {
  const before = depthShown();
  await check(`the tweezer ${words} with more digits`, [...FRAME, ...INSPECTOR], async () => {
    const input = field(words)?.querySelector('input');
    input.focus(); input.value = digits; input.dispatchEvent(new Event('input', { bubbles: true })); input.dispatchEvent(new Event('change', { bubbles: true })); input.blur();
  });
  if (depthShown() === before) failures.push(`阱深 did not follow the tweezer's ${words} (${before})`);
  trapRowsRead(`the tweezer ${words} edited`);
}
for (const [index, unitName] of [[1, 'μK'], [0, 'mK']]) {
  await check(`the trap depth unit switched to ${unitName}`, [...FRAME, ...INSPECTOR], async () => treePick(field('阱深')?.querySelector('select.unit-picker'), index));
  if (field('阱深')?.querySelector('select.unit-picker')?.value !== unitName) failures.push(`阱深's unit did not switch to ${unitName}`);
}
trapRowsRead('the depth unit switched');
// A name edited where it stands (fluent's inline name), in the header and in the inspector's heading: the edit takes the
// name's place and the name comes back, nothing around it moving.
const HEADER = ['.header', '.header > *', '.header .identity > *', '.inspector-heading > *'];
for (const [what, host] of [['the scene name', () => document.querySelector('#scene-name')], ['the inspector name', () => document.querySelector('.inspector-heading .inline-name')]]) {
  await check(`${what} edited`, [...FRAME, ...HEADER], async () => { const text = host()?.querySelector('.inline-name-text'); if (!text) throw Error('no name'); click(text); });
  if (!host()?.querySelector('.inline-name-edit:not([hidden])')) failures.push(`${what}: no edit box opened`);
  await check(`${what} edit left with Escape`, [...FRAME, ...HEADER], async () => host().querySelector('.inline-name-edit').dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true })));
}
// A scene row switched off and on, and a row removed (the last field, added for this): the other rows and the frame stand.
const ROWS = ['.scene-panel .item-row', '.scene-panel .item-row > *', '.scene-panel .object-heading'];
const firstLaserSwitch = () => document.querySelector('#laser-list .item-row .switch');
await check('a scene row switched off', [...FRAME, ...ROWS], async () => click(firstLaserSwitch()));
await check('a scene row switched on again', [...FRAME, ...ROWS], async () => click(firstLaserSwitch()));
click(document.querySelector('#add-field')); await frames();
{
  const fieldRows = () => document.querySelectorAll('#field-list .item-row');
  const count = fieldRows().length;
  // The rows above it stand (those under it close up, as a list does).
  await check('a scene row removed', [...FRAME, '#field-list .item-row:not(:last-child)', '#field-list .item-row:not(:last-child) > *'], async () => { click([...fieldRows()].at(-1).querySelector('button.destructive')); await frames();
    const yes = [...document.querySelectorAll('dialog[open] button')].find(node => /删除|确定/.test(node.textContent)); if (yes) click(yes); });
  await frames(); if (fieldRows().length !== count - 1) failures.push(`a scene row removed: ${count} rows -> ${fieldRows().length}`);
}
// 详情 and 跃迁矩元 (fluent's .details-card) opened and closed: what stands above them stays.
for (const summary of document.querySelectorAll('.tab-page:not([hidden]) .details-card > details > summary')) {
  const name = summary.textContent.trim().slice(0, 8);
  await check(`the details card ${name} toggled`, ALL, async () => click(summary));
  await check(`the details card ${name} toggled back`, ALL, async () => click(summary));
}
// The initial state's weights (fluent's grid of fields, in a dialog): a weight typed, its share and the total come in
// their places, nothing in the dialog moves; numbers stand left in their boxes as every number box's.
{
  const kind = document.querySelector('.initial-kind');
  await treePickOrChoose(kind, '自定义');
  const edit = [...document.querySelectorAll('.state-selector button')].find(node => node.textContent.trim() === '编辑权重…');
  if (!edit) failures.push('the initial state: no 编辑权重…');
  else {
    click(edit); await frames();
    const dialog = document.querySelector('dialog[open]'), inputs = [...(dialog?.querySelectorAll('.field-grid input') ?? [])];
    if (!inputs.length) failures.push('the weights: no grid of fields');
    else {
      if (inputs.some(input => getComputedStyle(input).textAlign !== 'start' && getComputedStyle(input).textAlign !== 'left')) failures.push('the weights: a number box not left-aligned');
      const DIALOG = ['dialog[open]', 'dialog[open] .field-grid > *', 'dialog[open] .field-grid input', 'dialog[open] .dialog-actions > *'];
      for (const [k, value] of [[0, '2'], [3, '1'], [0, '']]) await check(`a weight typed (${k}: "${value}")`, DIALOG, async () => {
        const input = inputs[k]; input.focus(); input.value = value; input.dispatchEvent(new Event('input', { bubbles: true })); });
      const cancel = [...dialog.querySelectorAll('button')].find(node => node.textContent.trim() === '取消'); if (cancel) click(cancel); await frames();
    }
  }
}
/** A fluent ComboBox's choice picked by its words, as the hand picks it (the box pressed, then its row). */
async function treePickOrChoose(select, words) {
  select.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 })); await frames();
  const row = [...document.querySelectorAll(':popover-open .select-row')].find(node => node.textContent.trim() === words);
  if (!row) { failures.push(`no choice ${words}`); return; }
  for (const type of ['pointerdown', 'mousedown', 'pointerup', 'mouseup', 'click']) row.dispatchEvent(new (type.startsWith('pointer') ? PointerEvent : MouseEvent)(type, { bubbles: true, button: 0 }));
  await frames();
}
// What looks right (desktop/ui/tests/visual_invariants.js, loaded before this page's checks): on every page, its
// disclosures open, no texts overlap, every control's text and every editor centred, words side by side on one baseline.
for (const words of ['能级与跃迁', '布居演化', '方向与偏振']) {
  checks.push(`the ${words} page looks right`);
  show(words); await frames();
  document.querySelectorAll('details').forEach(node => { node.open = true; }); await frames();
  failures.push(...window.visualInvariants.check().map(failure => `${words}: ${failure}`));
}
// Its menus and popups opened in turn (示例…), looked at with the page: nothing outside its padding, no scroll bar
// that is not a scroll area's.
for (const words of ['示例…']) {
  checks.push(`${words} looks right`);
  const opener = [...document.querySelectorAll('button')].find(node => node.textContent.trim() === words);
  if (!opener) { failures.push(`no ${words}`); continue; }
  opener.click(); await frames();
  if (!document.querySelector(':popover-open, dialog[open]')) failures.push(`${words} did not open`);
  failures.push(...window.visualInvariants.check().map(failure => `${words}: ${failure}`));
  document.querySelectorAll(':popover-open').forEach(node => node.hidePopover()); await frames();
}
// The shared library's own promises, which this page's dialogs and forms are made of: a dialog keeps the width it
// opened with whatever it holds; a read-only field never widens it; a path field always offers Browse…. Its entry is
// not a plot card's Setting (this page has no solver here, so no card): Save figure is put together from the shared
// Dialog and SaveFigure as plot-panels.ts `save` puts it together, with a transport that answers nothing.
{
  checks.push('Save figure keeps its edges while it is used; its Directory and a path field offer Browse…');
  const shared = new URL('js/desktop/ui/src/', location.href).href;
  const { Dialog } = await import(shared + 'fluent/dialog.js');
  const { Field, form } = await import(shared + 'fluent/form.js');
  const { SaveFigure } = await import(shared + 'views/save_figure.js');
  const transport = { choosePath: async () => null, request: async () => null, note() {}, connected: true };
  const dialog = new Dialog('Save figure'), rows = new SaveFigure(transport, 'populations');
  // A folder long enough that the file's path is longer than the dialog is wide: a dialog sized by its text would
  // move with every name.
  rows.update('C:\\Zou_lab_control_v3\\atom_workbench_files\\2026_12_14\\pgc_detuning_scan', 'populations', true);
  dialog.content.append(rows.rows); dialog.actions.append(rows.command.root); dialog.addAction('Close', 'close');
  const closed = dialog.open(); await frames();
  const button = words => [...dialog.root.querySelectorAll('button')].find(node => node.textContent.trim() === words);
  const autoName = () => [...dialog.root.querySelectorAll('button')].find(node => node.textContent.includes('Auto-name'));
  const edges = () => { const r = dialog.root.getBoundingClientRect(); return [r.left, r.width]; };
  const opened = edges();
  const step = async (name, act) => {
    await act(); await frames();
    const now = edges();
    ['left', 'width'].forEach((edge, k) => { if (Math.abs(now[k] - opened[k]) > 0.5) failures.push(`Save figure, ${name}: its ${edge} ${opened[k].toFixed(1)} -> ${now[k].toFixed(1)}`); });
    const directory = [...dialog.root.querySelectorAll('.field-label')].find(node => node.textContent.trim().startsWith('Directory'));
    const offered = directory && [...directory.nextElementSibling.querySelectorAll('button')].some(node => node.textContent.trim() === 'Browse…' && visible(node));
    if (!offered) failures.push(`Save figure, ${name}: no Browse… on its Directory`);
  };
  await step('opened', async () => {});
  await step('Auto-name off', async () => click(autoName()));
  if (autoName()?.getAttribute('aria-checked') !== 'false') failures.push('Save figure: Auto-name did not turn off');
  const name = dialog.root.querySelector('input[placeholder="File name"]');
  for (const typed of ['p', 'pop', 'populations_scan_2']) await step(`"${typed}" typed`, async () => {
    name.focus(); name.value = typed; name.dispatchEvent(new Event('input', { bubbles: true })); });
  name.blur();
  for (const format of ['PDF', 'SVG', 'PNG']) {
    await step(`format ${format}`, async () => click(button(format)));
    const file = dialog.root.querySelector('.readout-edit'), suffix = `.${format.toLowerCase()}`;
    if (!(file?.title || file?.textContent || '').endsWith(suffix)) failures.push(`Save figure: format ${format} not taken`);
  }
  await step('Auto-name on again', async () => click(autoName()));
  if (autoName()?.getAttribute('aria-checked') !== 'true') failures.push('Save figure: Auto-name did not turn on');
  click(button('Close')); await closed; await frames();
  if (dialog.root.isConnected && dialog.root.open) { failures.push('Save figure: Close left it open'); dialog.root.close(); }
  dialog.root.remove();
  // A path field whose owner gives no Browse… of its own: it offers the page's.
  const grid = form(), path = new Field('stability', { name: 'folder', label: 'Folder', kind: 'path', value: '' }, { commit: () => 0 });
  grid.append(path.root); document.body.append(grid); await frames();
  if (![...grid.querySelectorAll('button')].some(node => node.textContent.trim() === 'Browse…' && visible(node))) failures.push('a path field without its owner\'s Browse…: none offered');
  grid.remove(); await frames();
}
return { passed: failures.length === 0, checks, failures };
