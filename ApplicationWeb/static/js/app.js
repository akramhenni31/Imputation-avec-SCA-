const SPLITS = [0.2, 0.3, 0.4, 0.5];
const CASES = ['A : déséquilibré', 'B : SMOTE'];
const CLFS = ['KNN', 'SVM', 'MLP', 'RF'];
const OPTS = ['SCA', 'AOA', 'Hybride AOA–SCA', 'Hybride SCA–GA', 'PSO', 'GWO', 'GA'];
const MCOL = { 'Moyenne': '#7f8c8d', 'Médiane': '#f39c12', 'SCA': '#2ecc71' };

const $ = s => document.querySelector(s);
const pct = x => 100 * x;
const f1 = x => Number(x).toFixed(1);
const f2 = x => Number(x).toFixed(2);
const sgn = x => (x >= 0 ? '+' : '') + f2(x);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const splitLabel = v => `${Math.round((1 - v) * 100)}/${Math.round(v * 100)}`;
const LAY = o => ({ paper_bgcolor: '#fff', plot_bgcolor: '#fff', margin: { t: 50, l: 60, r: 20, b: 50 }, font: { family: 'system-ui' }, ...o });
const PCFG = { displaylogo: false, responsive: true };
const plot = (id, data, layout) => Plotly.newPlot(id, data, LAY(layout), PCFG);
let uid = 0;
const newId = () => 'pl' + (++uid);
const plotDiv = (h = 420) => { const id = newId(); return [id, `<div class="plot" id="${id}" style="height:${h}px"></div>`]; };

const params = () => ({ epoch: +$('#epoch').value, pop: +$('#pop').value, n_seeds: +$('#n_seeds').value, seed: +$('#seed').value });
const unique = a => [...new Set(a)];

async function api(url, opt = {}) {
  if (opt.body && !(opt.body instanceof FormData)) {
    opt.headers = { 'Content-Type': 'application/json' };
    opt.body = JSON.stringify(opt.body);
  }
  const r = await fetch(url, opt);
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.error || r.statusText);
  return d;
}

function showError(msg) {
  const a = $('#alert');
  a.textContent = msg; a.classList.remove('hidden');
  setTimeout(() => a.classList.add('hidden'), 8000);
}

function setProg(el, frac, msg) {
  el.classList.remove('hidden');
  el.querySelector('div').style.width = (frac * 100) + '%';
  el.querySelector('span').textContent = `${Math.round(frac * 100)} % — ${msg || ''}`;
}

async function launch(btnId, progId, type, payload, render) {
  const btn = $('#' + btnId), pb = $('#' + progId);
  btn.disabled = true; setProg(pb, 0, 'Démarrage…');
  try {
    const { job_id } = await api('/api/jobs', { method: 'POST', body: { type, ...payload } });
    for (; ;) {
      await sleep(700);
      const j = await api('/api/jobs/' + job_id);
      setProg(pb, j.progress, j.message);
      if (j.status === 'done') { render(j.result, payload); pb.scrollIntoView({ behavior: calm ? 'auto' : 'smooth', block: 'start' }); break; }
      if (j.status === 'error') throw new Error(j.error);
    }
  } catch (e) { showError(e.message); }
  finally { btn.disabled = false; setTimeout(() => pb.classList.add('hidden'), 800); }
}

function table(cols, rows) {
  return `<div class="tbl"><table><thead><tr>${cols.map(c => `<th>${c[0]}</th>`).join('')}</tr></thead><tbody>` +
    rows.map(r => `<tr>${cols.map(c => `<td>${c[1](r)}</td>`).join('')}</tr>`).join('') + '</tbody></table></div>';
}
const metric = (l, v, d) => `<div class="metric"><span>${l}</span><b>${v}</b>${d ? `<small class="${d.startsWith('+') ? 'pos' : d.startsWith('-') ? 'neg' : ''}">${d}</small>` : ''}</div>`;

function checks(id, opts, def, fmt = x => x) {
  $('#' + id).innerHTML = opts.map(o => `<label class="chk"><input type="checkbox" value="${o}" ${def.includes(o) ? 'checked' : ''}>${fmt(o)}</label>`).join('');
}
const picked = id => [...document.querySelectorAll(`#${id} input:checked`)].map(i => i.value);
function fillSelect(id, opts, fmt, val) {
  $('#' + id).innerHTML = opts.map(o => `<option value="${o}" ${o === val ? 'selected' : ''}>${fmt(o)}</option>`).join('');
}

function cmPlot(id, cm, title, dec) {
  plot(id, [{
    z: cm, x: ['Prédit 0', 'Prédit 1'], y: ['Réel 0', 'Réel 1'], type: 'heatmap', colorscale: 'Blues',
    showscale: false, text: cm.map(r => r.map(v => v.toFixed(dec))), texttemplate: '%{text}', hoverinfo: 'skip'
  }],
    { title, margin: { l: 70, r: 10, t: 40, b: 30 }, yaxis: { autorange: 'reversed' } });
}

function groupedBars(id, cats, series, title, extra = {}) {
  plot(id, series.map(s => ({
    type: 'bar', name: s.name, x: cats, y: s.y, marker: { color: s.color },
    text: s.text, textposition: s.text ? 'auto' : undefined, error_y: s.err ? { type: 'data', array: s.err, visible: true } : undefined
  })),
    { title, barmode: 'group', ...extra });
}

function csvDownload(rows, name) {
  const keys = Object.keys(rows[0]);
  const csv = [keys.join(','), ...rows.map(r => keys.map(k => JSON.stringify(r[k] ?? '')).join(','))].join('\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
  a.download = name; a.click();
}

/* ------------------------------------------------------------ dataset */
async function loadDataset() {
  try {
    const d = await api('/api/dataset');
    if (!d.loaded) {
      $('#kpis').innerHTML = '';
      showError('Fichier water_potability.csv introuvable : placez-le à côté de app.py ou chargez-le dans la barre latérale.');
      return;
    }
    const k = d.kpis;
    $('#kpis').innerHTML = [['Lignes totales', k.total], ['Lignes complètes', k.complete],
    ['Lignes incomplètes', k.incomplete], ['Valeurs manquantes (NaN)', k.nan]]
      .map(([l, v]) => `<div class="kpi"><span>${l}</span><b data-n="${v}">${v.toLocaleString('fr-FR')}</b></div>`).join('');
    loadSmote();
  } catch (e) { showError(e.message); }
}

$('#upload').addEventListener('change', async e => {
  const f = e.target.files[0]; if (!f) return;
  const fd = new FormData(); fd.append('file', f);
  try { await api('/api/upload', { method: 'POST', body: fd });['r1', 'r2', 'r4', 'r5'].forEach(i => $('#' + i).innerHTML = ''); await loadDataset(); }
  catch (err) { showError(err.message); }
});

/* ------------------------------------------------------------ sidebar */
function updSidebar() {
  const p = params();
  ['epoch', 'pop', 'n_seeds'].forEach(k => $(`#${k}_v`).textContent = p[k]);
  $('#budget').textContent = `Budget de base : ${p.epoch * p.pop} évaluations par run, ${p.epoch * p.pop * p.n_seeds} par configuration.`;
  $('#epoch_warn').classList.toggle('hidden', p.epoch >= 20);
  const n2 = picked('splits2').length * picked('cases2').length;
  $('#cap2').textContent = `${n2} configurations × ${p.n_seeds} seed(s) = ${n2 * p.n_seeds} exécutions du SCA (les runs déjà faits sont réutilisés).`;
  const n4 = picked('clfs4').length * picked('cases4').length;
  $('#cap4').textContent = `${n4} configurations × ${p.n_seeds} seed(s) = ${n4 * p.n_seeds} exécutions. SVM, MLP et RF sont plus lents que le KNN : testez d'abord avec epoch=5.`;
  const n5 = picked('opts5').length * picked('cases5').length;
  $('#cap5').textContent = `${n5} configurations × ${p.n_seeds} seed(s). pop_size effectif : ${Math.max(p.pop, 10)} pour tous les optimiseurs (AOA, PSO, GA, GWO et Hybride SCA–GA exigent au moins 10).`;
}
document.addEventListener('input', updSidebar);
document.addEventListener('change', updSidebar);

$('#tabs').addEventListener('click', e => {
  const btn = e.target.closest('button'); const t = btn && btn.dataset.tab; if (!t) return;
  document.querySelectorAll('.tabs button').forEach(b => b.classList.toggle('active', b === btn));
  document.querySelectorAll('.panel').forEach(p => p.classList.toggle('active', p.id === t));
  window.dispatchEvent(new Event('resize'));
});

/* ------------------------------------------------------------ tab 1 */
function renderAB(res, payload) {
  const r = res.results, names = Object.keys(r), first = r[names[0]];
  let h = `<p class="caption">Découpage ${splitLabel(payload.test_size)} | epoch=${payload.epoch}, pop=${payload.pop}, ${payload.n_seeds} seed(s) | N = ${first.N} NaN imputés | Test : ${first.n_test_propre} lignes propres + ${first.n_test_total - first.n_test_propre} incomplètes</p><div class="cols2">`;
  names.forEach(n => {
    const v = r[n], multi = v.n_seeds > 1;
    const gain = pct(v['F1 SCA'] - Math.max(v['F1 mean'], v['F1 median']));
    const st = gain > 1e-9 ? ['ok', '✅ SCA meilleur que moyenne et médiane'] : gain >= -1e-9 ? ['eq', '➖ SCA égal à la meilleure référence'] : ['ko', '⚠️ SCA moins bon que la meilleure référence'];
    const sd = multi ? ` ± ${f2(pct(v['F1 SCA std']))}` : '';
    const asd = multi ? ` ± ${f1(pct(v['met sca']['acc std']))}` : '';
    h += `<div class="card"><h3>${n}</h3><div class="status ${st[0]}">${st[1]}</div>
      ${metric('F1-score SCA', `${f2(pct(v['F1 SCA']))} %${sd}`, `${sgn(gain)} pts vs meilleure référence`)}
      <div class="mgrid">${metric('F1 moyenne', f2(pct(v['F1 mean'])) + ' %')}${metric('F1 médiane', f2(pct(v['F1 median'])) + ' %')}
      ${metric('ΔF1 vs moyenne', sgn(v['dF1 vs mean']) + ' pts')}${metric('ΔF1 vs médiane', sgn(v['dF1 vs median']) + ' pts')}</div>
      <div class="mgrid three">${metric('Acc. moyenne', f1(pct(v['met mean'].acc)) + ' %')}${metric('Acc. médiane', f1(pct(v['met median'].acc)) + ' %')}${metric('Acc. SCA', f1(pct(v['met sca'].acc)) + ' %' + asd)}</div>
      <div class="mgrid" style="grid-template-columns:1fr">${metric('Temps SCA (total)', v['Temps SCA (s)'] + ' s')}</div></div>`;
  });
  h += '</div><hr><h3>📋 Récapitulatif</h3>';
  const multi = first.n_seeds > 1;
  const cols = [['Cas', n => n], ['F1 moyenne (%)', n => f2(pct(r[n]['F1 mean']))], ['F1 médiane (%)', n => f2(pct(r[n]['F1 median']))], ['F1 SCA (%)', n => f2(pct(r[n]['F1 SCA']))]];
  if (multi) cols.push(['± écart-type (pts)', n => f2(pct(r[n]['F1 SCA std']))]);
  cols.push(['ΔF1 vs moyenne (pts)', n => f2(r[n]['dF1 vs mean'])], ['ΔF1 vs médiane (pts)', n => f2(r[n]['dF1 vs median'])], ['Temps SCA (s)', n => r[n]['Temps SCA (s)']]);
  h += table(cols, names);

  const M = [['Moyenne', 'mean', 'F1 mean'], ['Médiane', 'median', 'F1 median'], ['SCA', 'sca', 'F1 SCA']];
  const mrows = names.flatMap(n => M.map(([lab, k, fk]) => ({ n, lab, m: r[n]['met ' + k], f: r[n][fk] })));
  h += '<hr><h3>🎯 Accuracy, précision, rappel, F1</h3>' + table([['Cas', x => x.n], ['Méthode', x => x.lab], ['Accuracy (%)', x => f2(pct(x.m.acc))],
  ['Précision (%)', x => f2(pct(x.m.prec))], ['Rappel (%)', x => f2(pct(x.m.rec))], ['F1 (%)', x => f2(pct(x.f))]], mrows);
  h += `<p class="caption">Repère : un modèle qui répond toujours la classe majoritaire obtient déjà ${f1(pct(first['acc majoritaire']))} % d'accuracy sur ce Test. L'accuracy seule peut donc tromper, d'où le choix du F1 comme fitness.</p>`;

  h += `<hr><h3>🧮 Matrices de confusion</h3><p class="caption">Lignes = classe réelle, colonnes = classe prédite (1 = potable).${multi ? ' Pour le SCA : moyenne sur les seeds.' : ''}</p>`;
  const todo = [];
  names.forEach(n => {
    h += `<b>${n}</b><div class="cols3">`;
    M.forEach(([lab, k]) => { const id = newId(); h += `<div class="plot" id="${id}" style="height:300px"></div>`; todo.push(() => cmPlot(id, r[n]['met ' + k].cm, lab, k === 'sca' && multi ? 1 : 0)); });
    h += '</div>';
  });
  const [idB, hB] = plotDiv(450), [idC, hC] = plotDiv(480);
  h += '<hr><h3>📊 F1-score par méthode</h3>' + hB + '<hr><h3>📉 Courbes de convergence (avec références)</h3>' + hC;
  h += `<p class="caption">F1 sans NaN (Test réduit, non comparable directement) : ${names.map(n => `${n} = ${f1(pct(r[n]['F1 sans NaN']))} %`).join(' | ')}</p>`;
  $('#r1').innerHTML = h;
  todo.forEach(f => f());
  groupedBars(idB, names, M.map(([lab, , fk]) => ({ name: lab, y: names.map(n => r[n][fk]), color: MCOL[lab], text: names.map(n => (pct(r[n][fk])).toFixed(1) + '%') })),
    'Imputation simple vs SCA', { yaxis: { tickformat: '.0%' } });
  const pal = { A: '#3498db', B: '#9b59b6' }, tr = [];
  names.forEach(n => {
    const v = r[n], xs = v.curve.map((_, i) => i + 1), c = pal[n[0]];
    tr.push({ x: xs, y: v.curve, mode: xs.length <= 30 ? 'lines+markers' : 'lines', name: `SCA — ${n}`, line: { color: c, width: 3 } });
    tr.push({ x: xs, y: xs.map(() => v['F1 mean']), mode: 'lines', name: `Moyenne — ${n}`, line: { color: c, dash: 'dot', width: 2 } });
    tr.push({ x: xs, y: xs.map(() => v['F1 median']), mode: 'lines', name: `Médiane — ${n}`, line: { color: c, dash: 'dash', width: 2 } });
  });
  plot(idC, tr, { title: 'Meilleur F1-score au fil des itérations' + (multi ? ' (moyenne sur les seeds)' : ''), xaxis: { title: 'Itération' }, yaxis: { title: 'F1-score', tickformat: '.1%' }, legend: { orientation: 'h', y: -0.25 } });
  animateCurves(idC, [0, 3].filter(i => i < tr.length));
}
$('#b1').onclick = () => launch('b1', 'p1', 'ab', { ...params(), test_size: +$('#ts1').value }, renderAB);

/* ------------------------------------------------------------ tab 2 */
function renderSplit(res, payload) {
  const d = res.rows, multi = payload.n_seeds > 1;
  const order = unique(d.map(x => splitLabel(x.Test))), cases = unique(d.map(x => x.Cas));
  let h = `<hr><p class="caption">Résultats : epoch=${payload.epoch}, pop=${payload.pop}, ${payload.n_seeds} seed(s)${multi ? ' — les barres d\'erreur montrent ± 1 écart-type.' : '.'}</p>`;
  const ids = [];
  [['dF1 vs mean', 'moyenne'], ['dF1 vs median', 'médiane']].forEach(([col, lab]) => {
    const [id, hh] = plotDiv(420); ids.push([id, col, lab]);
    h += `<h3>ΔF1 (SCA − ${lab}) selon le découpage</h3>` + hh;
  });
  const [idM, hM] = plotDiv(480);
  h += `<hr><div class="field inline"><b>Métrique du graphique</b>
    <label class="chk"><input type="radio" name="met2" value="F1-score" checked>F1-score</label>
    <label class="chk"><input type="radio" name="met2" value="Accuracy">Accuracy</label></div><h3 id="t_m2"></h3>` + hM;
  h += '<hr><h3>📋 Tableau détaillé</h3>' + table([
    ['Découpage', x => splitLabel(x.Test)], ['Cas', x => x.Cas], ['F1 moyenne (%)', x => f2(pct(x['F1 mean']))], ['F1 médiane (%)', x => f2(pct(x['F1 median']))],
    ['F1 SCA (%)', x => f2(pct(x['F1 SCA']))], ...(multi ? [['± écart-type (pts)', x => f2(pct(x['F1 SCA std']))]] : []),
    ['Acc. moyenne (%)', x => f2(pct(x['Acc mean']))], ['Acc. médiane (%)', x => f2(pct(x['Acc median']))], ['Acc. SCA (%)', x => f2(pct(x['Acc SCA']))],
    ['ΔF1 vs moyenne', x => f2(x['dF1 vs mean'])], ['ΔF1 vs médiane', x => f2(x['dF1 vs median'])], ['Temps (s)', x => x['Temps (s)']],
    ['Test propre', x => x['Test propre']], ['Test total', x => x['Test total']]], d);
  h += '<button class="btn secondary" id="dl2">⬇️ Télécharger en CSV</button>';
  $('#r2').innerHTML = h;

  ids.forEach(([id, col, lab]) => {
    plot(id, cases.map(c => {
      const s = d.filter(x => x.Cas === c);
      return {
        x: s.map(x => splitLabel(x.Test)), y: s.map(x => x[col]), mode: 'lines+markers', name: c,
        error_y: multi ? { type: 'data', array: s.map(x => x[col + ' std']), visible: true } : undefined
      };
    }),
      {
        title: `Gain du SCA par rapport à l'imputation par ${lab}`, xaxis: { title: 'Découpage Train/Test', categoryarray: order, categoryorder: 'array' }, yaxis: { title: 'ΔF1 (points)' },
        shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 0, y1: 0, line: { dash: 'dot', color: 'gray' } }]
      });
  });
  const draw = () => {
    const m = document.querySelector('input[name=met2]:checked').value;
    const map = m === 'F1-score' ? [['SCA', 'F1 SCA'], ['Moyenne', 'F1 mean'], ['Médiane', 'F1 median']] : [['SCA', 'Acc SCA'], ['Moyenne', 'Acc mean'], ['Médiane', 'Acc median']];
    $('#t_m2').textContent = `${m} selon le découpage : SCA, moyenne, médiane`;
    plot(idM, map.flatMap(([lab, k]) => cases.map(c => {
      const s = d.filter(x => x.Cas === c);
      return { x: s.map(x => splitLabel(x.Test)), y: s.map(x => x[k]), mode: 'lines+markers', name: `${lab} – ${c}` };
    })),
      { title: `${m} selon la part du jeu de test`, xaxis: { title: 'Découpage Train/Test', categoryarray: order, categoryorder: 'array' }, yaxis: { tickformat: '.1%' } });
  };
  draw();
  document.querySelectorAll('input[name=met2]').forEach(i => i.onchange = draw);
  $('#dl2').onclick = () => csvDownload(d, 'exp_decoupage.csv');
}
$('#b2').onclick = () => launch('b2', 'p2', 'split', { ...params(), splits: picked('splits2').map(Number), cases: picked('cases2') }, renderSplit);

/* ------------------------------------------------------------ tab 3 */
async function loadSmote() {
  try {
    const i = await api('/api/smote?test_size=' + $('#ts3').value);
    const keys = Object.keys(i.before), tb = Object.values(i.before).reduce((a, b) => a + b, 0), ta = Object.values(i.after).reduce((a, b) => a + b, 0);
    const rows = keys.map(k => ({ k, b: i.before[k], pb: 100 * i.before[k] / tb, a: i.after[k], pa: 100 * i.after[k] / ta }));
    const [id, hh] = plotDiv(430);
    $('#r3').innerHTML = `<div class="kpis">${[['Lignes complètes', i.n_clean], ['Train', i.n_train], ['Test (propre)', i.n_test], ['Lignes incomplètes ajoutées au Test', i.n_incomplete]]
      .map(([l, v]) => `<div class="kpi"><span>${l}</span><b>${v}</b></div>`).join('')}</div>` + hh +
      table([['Classe', r => r.k], ['Avant SMOTE', r => r.b], ['% avant', r => f2(r.pb)], ['Après SMOTE', r => r.a], ['% après', r => f2(r.pa)]], rows) +
      `<div class="success">SMOTE a ajouté <b>${ta - tb} exemples synthétiques</b> à la classe minoritaire. Le Test n'est jamais modifié par SMOTE.</div>`;
    groupedBars(id, keys, [{ name: 'Avant SMOTE', y: rows.map(r => r.b), color: '#e74c3c', text: rows.map(r => r.b) }, { name: 'Après SMOTE', y: rows.map(r => r.a), color: '#2ecc71', text: rows.map(r => r.a) }],
      'Exemples par classe dans le Train, avant et après SMOTE', { xaxis: { title: 'Potability' }, yaxis: { title: "Nombre d'exemples" } });
  } catch (e) { showError(e.message); }
}
$('#ts3').onchange = loadSmote;

/* ------------------------------------------------------------ tab 4 */
function renderClf(res, payload) {
  const d = res.rows, multi = payload.n_seeds > 1, cases = unique(d.map(x => x.Cas)), clfs = unique(d.map(x => x.Classifieur));
  let h = `<hr><p class="caption">Découpage ${splitLabel(payload.test_size)} | epoch=${payload.epoch}, pop=${payload.pop}, ${payload.n_seeds} seed(s)${multi ? ' — barres d\'erreur : ± 1 écart-type.' : '.'}</p><h3>📋 Tableau comparatif</h3>`;
  h += table([['Classifieur', x => x.Classifieur], ['Cas', x => x.Cas], ['F1 sans NaN (%)', x => f2(pct(x['F1 sans NaN']))], ['F1 moyenne (%)', x => f2(pct(x['F1 mean']))],
  ['F1 médiane (%)', x => f2(pct(x['F1 median']))], ['F1 SCA (%)', x => f2(pct(x['F1 SCA']))], ['ΔF1 vs moyenne', x => f2(x['dF1 vs mean'])],
  ['ΔF1 vs médiane', x => f2(x['dF1 vs median'])], ['Accuracy SCA (%)', x => f2(pct(x['Acc SCA']))], ['Temps (s)', x => x['Temps (s)']]], d);
  const f1Ids = cases.map(() => plotDiv(400)), [idD, hD] = plotDiv(400), [idT, hT] = plotDiv(400);
  h += '<h3>📊 F1-score par classifieur et par méthode</h3>' + f1Ids.map(x => x[1]).join('') + `<div class="cols2"><div>${hD}</div><div>${hT}</div></div>`;
  h += '<h3>🧮 Matrices de confusion du SCA par classifieur</h3><p class="caption">Lignes = classe réelle, colonnes = classe prédite (1 = potable).</p>';
  const cms = [];
  cases.forEach(c => {
    h += `<b>${c}</b><div class="cols3">`;
    d.filter(x => x.Cas === c).forEach(x => { const id = newId(); h += `<div class="plot" id="${id}" style="height:300px"></div>`; cms.push(() => cmPlot(id, x['cm SCA'], x.Classifieur, multi ? 1 : 0)); }); h += '</div>';
  });
  h += '<div class="info">À observer : un classifieur qui prédit presque toujours 0 a un F1 proche de 0 et laisse peu de signal au SCA (la fitness est quasi plate). Comparez le ΔF1 de chaque classifieur à sa propre référence, pas les F1 bruts entre eux.</div>';
  $('#r4').innerHTML = h;
  cases.forEach((c, i) => {
    const s = d.filter(x => x.Cas === c);
    groupedBars(f1Ids[i][0], s.map(x => x.Classifieur), [['Moyenne', 'F1 mean'], ['Médiane', 'F1 median'], ['SCA', 'F1 SCA']].map(([n, k]) => ({ name: n, y: s.map(x => x[k]), color: MCOL[n], text: s.map(x => pct(x[k]).toFixed(1) + '%') })),
      `F1-score — ${c}`, { yaxis: { tickformat: '.0%' } });
  });
  const series = k => cases.map(c => { const s = d.filter(x => x.Cas === c); return { name: c, y: s.map(x => x[k]), err: multi && k === 'dF1 vs mean' ? s.map(x => x['dF1 vs mean std']) : null }; });
  groupedBars(idD, clfs, series('dF1 vs mean'), 'ΔF1 (SCA − moyenne) par classifieur', { yaxis: { title: 'ΔF1 (points)' } });
  groupedBars(idT, clfs, series('Temps (s)'), "Temps d'exécution du SCA");
  cms.forEach(f => f());
}
$('#b4').onclick = () => launch('b4', 'p4', 'clf', { ...params(), test_size: +$('#ts4').value, clfs: picked('clfs4'), cases: picked('cases4') }, renderClf);

/* ------------------------------------------------------------ tab 5 */
function renderOpt(res, payload) {
  const d = res.rows, multi = payload.n_seeds > 1, cases = unique(d.map(x => x.Cas)), opts = unique(d.map(x => x.Optimiseur));
  let h = `<hr><p class="caption">Classifieur ${res.clf} | découpage ${splitLabel(payload.test_size)} | epoch=${payload.epoch}, pop=${res.pop}, ${payload.n_seeds} seed(s)${multi ? ' — barres d\'erreur : ± 1 écart-type.' : '.'}</p><h3>📋 Tableau comparatif</h3>`;
  h = h.replace('<h3>📋 Tableau comparatif</h3>', winners(d, cases, multi) + '<h3>📋 Tableau comparatif</h3>');
  h += table([['Optimiseur', x => x.Optimiseur], ['Cas', x => x.Cas], ['F1 moyenne (%)', x => f2(pct(x['F1 mean']))], ['F1 médiane (%)', x => f2(pct(x['F1 median']))],
  ['F1 optimiseur (%)', x => f2(pct(x['F1 opt']))], ['ΔF1 vs moyenne', x => f2(x['dF1 vs mean'])], ['ΔF1 vs médiane', x => f2(x['dF1 vs median'])],
  ['Accuracy (%)', x => f2(pct(x['Acc opt']))], ['Temps (s)', x => x['Temps (s)']]], d);
  const [idD, hD] = plotDiv(400), [idT, hT] = plotDiv(400), curveIds = cases.map(() => plotDiv(430));
  h += `<div class="cols2"><div>${hD}</div><div>${hT}</div></div><h3>📉 Courbes de convergence</h3>` + curveIds.map(x => x[1]).join('');
  h += '<div class="info">Comparez les optimiseurs entre eux sur le ΔF1 <b>et</b> le temps, avec plusieurs seeds : un écart de 1 à 2 points d\'un run unique n\'est pas une preuve.</div>';
  $('#r5').innerHTML = h;
  const series = k => cases.map(c => { const s = d.filter(x => x.Cas === c); return { name: c, y: s.map(x => x[k]), err: multi && k === 'dF1 vs mean' ? s.map(x => x['dF1 vs mean std']) : null }; });
  groupedBars(idD, opts, series('dF1 vs mean'), 'ΔF1 (optimiseur − moyenne)', { yaxis: { title: 'ΔF1 (points)' } });
  groupedBars(idT, opts, series('Temps (s)'), "Temps d'exécution");
  cases.forEach((c, i) => {
    const s = d.filter(x => x.Cas === c), m = s[0]['F1 mean'], md = s[0]['F1 median'];
    plot(curveIds[i][0], s.map(x => ({ x: x.curve.map((_, j) => j + 1), y: x.curve, mode: 'lines', name: x.Optimiseur, line: { width: 3 } })),
      {
        title: `Meilleur F1 au fil des itérations — ${c}`, xaxis: { title: 'Itération' }, yaxis: { title: 'F1-score', tickformat: '.1%' },
        shapes: [m, md].map((y, k) => ({ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: y, y1: y, line: { dash: k ? 'dash' : 'dot', color: 'gray' } })),
        annotations: [{ xref: 'paper', x: 1, y: m, text: 'moyenne', showarrow: false, yshift: 8 }, { xref: 'paper', x: 1, y: md, text: 'médiane', showarrow: false, yshift: -8 }]
      });
    animateCurves(curveIds[i][0], s.map((_, k) => k));
  });
}
$('#b5').onclick = () => launch('b5', 'p5', 'opt', { ...params(), test_size: +$('#ts5').value, opts: picked('opts5'), clf: $('#clf5').value, cases: picked('cases5') }, renderOpt);

/* ------------------------------------------------------------ effets visuels */
const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/* Courbes de convergence qui se dessinent, avec bouton « Rejouer » */
function animateCurves(id, traces) {
  const el = document.getElementById(id);
  const full = traces.map(i => ({ x: el.data[i].x.slice(), y: el.data[i].y.slice() }));
  const n = Math.max(...full.map(t => t.x.length));
  // axes figés pour éviter que le graphique saute pendant l'animation
  Plotly.relayout(el, { 'xaxis.range': el._fullLayout.xaxis.range.slice(), 'yaxis.range': el._fullLayout.yaxis.range.slice() });
  let frame = 0;
  const play = () => {
    cancelAnimationFrame(frame);
    const t0 = performance.now();
    const step = now => {
      const k = Math.max(1, Math.ceil(Math.min((now - t0) / 1800, 1) * n));
      Plotly.restyle(el, { x: full.map(t => t.x.slice(0, k)), y: full.map(t => t.y.slice(0, k)) }, traces);
      if (k < n) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
  };
  const b = document.createElement('button');
  b.className = 'replay'; b.textContent = '▶ Rejouer'; b.onclick = play;
  el.before(b);
  if (calm) return;
  new IntersectionObserver((entries, o) => {
    if (entries[0].isIntersecting) { o.disconnect(); play(); }
  }, { threshold: .4 }).observe(el);
}

/* Meilleur optimiseur de chaque cas */
function winners(d, cases, multi) {
  if (unique(d.map(x => x.Optimiseur)).length < 2) return '';
  return '<div class="winners">' + cases.map(c => {
    const s = d.filter(x => x.Cas === c);
    const top = Math.max(...s.map(x => x['F1 opt']));
    const names = s.filter(x => top - x['F1 opt'] < 1e-9).map(x => x.Optimiseur);
    return `<div class="winner"><span>🏆 ${names.length > 1 ? 'Ex æquo' : 'Meilleur F1'} — ${c}</span><b>${names.join(' · ')}</b>
      <em>${f2(pct(top))} %</em>${multi ? '' : '<small>1 seule seed : à confirmer</small>'}</div>`;
  }).join('') + '</div>';
}

/* Compteurs animés */
function countUp(el) {
  const m = el.dataset.n ? [null, el.dataset.n, ''] : el.textContent.match(/^([+-]?\d+(?:\.\d+)?)(.*)$/);
  if (!m || calm) return;
  const end = +m[1], dec = (String(m[1]).split('.')[1] || '').length, final = el.textContent;
  const sign = String(m[1]).startsWith('+') ? '+' : '';
  const t0 = performance.now();
  const step = now => {
    const p = Math.min((now - t0) / 900, 1);
    if (p === 1) { el.textContent = final; return; }
    const v = end * (1 - Math.pow(1 - p, 3));
    el.textContent = (v >= 0 ? sign : '') + (el.dataset.n ? Math.round(v).toLocaleString('fr-FR') : v.toFixed(dec) + m[2]);
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

/* Apparition progressive des résultats */
const reveal = new IntersectionObserver(entries => entries.forEach(e => {
  if (e.isIntersecting) { e.target.classList.add('in'); reveal.unobserve(e.target); }
}), { threshold: .08 });
new MutationObserver(muts => muts.forEach(m => m.addedNodes.forEach(node => {
  if (node.nodeType !== 1) return;
  const all = sel => [...(node.matches(sel) ? [node] : []), ...node.querySelectorAll(sel)];
  all('.kpi b, .metric b').forEach(countUp);
  if (!calm) all('.card, .plot, .tbl, .kpi, .winner').forEach(el => { el.classList.add('reveal'); reveal.observe(el); });
}))).observe($('main'), { childList: true, subtree: true });

/* Réglages prédéfinis */
$('#presets').addEventListener('click', e => {
  const p = e.target.dataset.preset; if (!p) return;
  const [ep, po, ns] = p.split(',');
  $('#epoch').value = ep; $('#pop').value = po; $('#n_seeds').value = ns;
  updSidebar();
});

/* ------------------------------------------------------------ init */
['ts1', 'ts3', 'ts4', 'ts5'].forEach(id => fillSelect(id, SPLITS, splitLabel, 0.2));
fillSelect('clf5', CLFS, x => x, 'KNN');
checks('splits2', SPLITS, [0.2, 0.3, 0.5], splitLabel);
checks('cases2', CASES, CASES);
checks('clfs4', CLFS, ['KNN', 'SVM', 'MLP']);
checks('cases4', CASES, ['A : déséquilibré']);
checks('opts5', OPTS, ['SCA', 'AOA', 'Hybride AOA–SCA', 'Hybride SCA–GA']);
checks('cases5', CASES, ['A : déséquilibré']);
updSidebar();
loadDataset();