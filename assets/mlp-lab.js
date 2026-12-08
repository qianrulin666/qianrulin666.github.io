/* MLP 参数实验室
 * 一个 2→3→1 多层感知机的真实参数学习演示：
 * SVG 网络图实时显示权重/激活，Canvas 显示损失曲线与学到的决策边界。
 * 纯原生实现，无外部依赖，可直接部署到 GitHub Pages。
 */
(function () {
  'use strict';

  const $ = (sel, ctx) => (ctx || document).querySelector(sel);
  const $$ = (sel, ctx) => Array.from((ctx || document).querySelectorAll(sel));
  const clamp = (n, a, b) => Math.max(a, Math.min(b, n));
  const fmt = (n) => (Math.abs(n) < 0.0005 ? 0 : n).toFixed(3);
  const signed = (n) => (n < 0 ? '−' : '+') + fmt(Math.abs(n));
  const clone = (o) => JSON.parse(JSON.stringify(o));

  /* ---------- 模型与数据 ---------- */
  const INIT = {
    W1: [[0.5, -1.0], [0.3, -0.5], [1.5, -0.25]],
    b1: [-0.1, 0.1, 0.1],
    W2: [0.8, 0.7, 1.0],
    b2: -0.08
  };
  const DATA = [
    { x: [0.8, 0.4], t: 0.77, label: 'A' },
    { x: [0.2, 0.9], t: 0.12, label: 'B' },
    { x: [0.9, 0.1], t: 0.88, label: 'C' },
    { x: [0.4, 0.6], t: 0.35, label: 'D' }
  ];
  let model = clone(INIT);
  let sample = 0;
  let epoch = 0;
  let training = false;
  let tick = 0;
  let history = [datasetLoss(model)];

  function forward(x, m) {
    m = m || model;
    const z1 = m.W1.map((row, j) => row[0] * x[0] + row[1] * x[1] + m.b1[j]);
    const h = z1.map((v) => Math.max(0, v));
    const z2 = h.reduce((s, v, j) => s + v * m.W2[j], 0) + m.b2;
    const y = 1 / (1 + Math.exp(-clamp(z2, -40, 40)));
    return { z1, h, z2, y };
  }

  function datasetLoss(m) {
    return DATA.reduce((s, d) => {
      const y = forward(d.x, m).y;
      return s + 0.5 * Math.pow(y - d.t, 2);
    }, 0) / DATA.length;
  }

  // 批量梯度下降：L = 1/N Σ ½(y−t)²
  function trainStep(lr) {
    const gW1 = [[0, 0], [0, 0], [0, 0]];
    const gb1 = [0, 0, 0];
    const gW2 = [0, 0, 0];
    let gb2 = 0;
    for (const d of DATA) {
      const f = forward(d.x);
      const dz2 = (f.y - d.t) * f.y * (1 - f.y);
      gb2 += dz2;
      for (let j = 0; j < 3; j++) {
        gW2[j] += dz2 * f.h[j];
        const dh = dz2 * model.W2[j] * (f.z1[j] > 0 ? 1 : 0);
        gb1[j] += dh;
        gW1[j][0] += dh * d.x[0];
        gW1[j][1] += dh * d.x[1];
      }
    }
    const n = DATA.length;
    for (let j = 0; j < 3; j++) {
      model.b1[j] -= lr * gb1[j] / n;
      model.W2[j] -= lr * gW2[j] / n;
      model.W1[j][0] -= lr * gW1[j][0] / n;
      model.W1[j][1] -= lr * gW1[j][1] / n;
    }
    model.b2 -= lr * gb2 / n;
  }

  /* ---------- SVG 网络图 ---------- */
  const svg = $('#net-svg');
  const NS = 'http://www.w3.org/2000/svg';
  function svgEl(tag, attrs) {
    const e = document.createElementNS(NS, tag);
    if (attrs) Object.keys(attrs).forEach((k) => e.setAttribute(k, attrs[k]));
    return e;
  }
  const POS = { inX: 100, hidX: 300, outX: 478, inY: [110, 230], hidY: [60, 170, 280], outY: 170 };
  let edges = [];
  let nodes = [];

  function buildNetwork() {
    if (!svg) return;
    svg.innerHTML = '';
    edges = [];
    nodes = [];

    [[POS.inX, '输入层'], [POS.hidX, '隐藏层 · ReLU'], [POS.outX, '输出层 · Sigmoid']].forEach((p) => {
      const t = svgEl('text', {
        x: p[0], y: 26, 'text-anchor': 'middle',
        fill: '#9C99B0', 'font-size': '12', 'font-family': 'system-ui, sans-serif'
      });
      t.textContent = p[1];
      svg.appendChild(t);
    });

    function addEdge(ax, ay, bx, by, getter, sign) {
      const line = svgEl('line', { class: 'net-edge' });
      const text = svgEl('text', {
        class: 'net-w', 'text-anchor': 'middle',
        'paint-order': 'stroke', stroke: '#100F18', 'stroke-width': '3'
      });
      svg.appendChild(line);
      svg.appendChild(text);
      edges.push({ line, text, a: { x: ax, y: ay }, b: { x: bx, y: by }, get: getter, sign });
    }

    for (let i = 0; i < 2; i++) {
      for (let j = 0; j < 3; j++) {
        addEdge(POS.inX, POS.inY[i], POS.hidX, POS.hidY[j], () => model.W1[j][i], i === 0 ? -1 : 1);
      }
    }
    for (let j = 0; j < 3; j++) {
      addEdge(POS.hidX, POS.hidY[j], POS.outX, POS.outY, () => model.W2[j], j === 0 ? -1 : j === 2 ? 1 : 0);
    }

    function addNode(x, y, label, side, biasFn) {
      const c = svgEl('circle', { cx: x, cy: y, r: 10, fill: '#9B8CFF', stroke: '#100F18', 'stroke-width': '2' });
      svg.appendChild(c);
      const lt = svgEl('text', {
        'font-size': '12', 'font-family': 'system-ui, sans-serif', fill: '#F2F1F7'
      });
      if (side === 'left') { lt.setAttribute('x', x - 16); lt.setAttribute('y', y + 4); lt.setAttribute('text-anchor', 'end'); }
      else if (side === 'right') { lt.setAttribute('x', x + 16); lt.setAttribute('y', y + 4); lt.setAttribute('text-anchor', 'start'); }
      else { lt.setAttribute('x', x); lt.setAttribute('y', y + 24); lt.setAttribute('text-anchor', 'middle'); }
      svg.appendChild(lt);
      let bt = null;
      if (biasFn) {
        bt = svgEl('text', {
          'font-size': '10', 'font-family': 'ui-monospace, monospace', fill: '#FF8A7A',
          x: x, y: y + 38, 'text-anchor': 'middle'
        });
        svg.appendChild(bt);
      }
      nodes.push({ c, lt, bt, label, biasFn });
    }

    addNode(POS.inX, POS.inY[0], '饥饿', 'left', null);
    addNode(POS.inX, POS.inY[1], '价格贵', 'left', null);
    for (let j = 0; j < 3; j++) addNode(POS.hidX, POS.hidY[j], 'h' + (j + 1), 'bottom', () => model.b1[j]);
    addNode(POS.outX, POS.outY, '输出', 'right', () => model.b2);
  }

  function updateNetwork() {
    if (!svg) return;
    const d = DATA[sample], f = forward(d.x);
    edges.forEach((e) => {
      const v = e.get();
      const col = v < 0 ? '#FF8A7A' : '#9B8CFF';
      e.line.setAttribute('stroke', col);
      e.line.setAttribute('stroke-width', (0.8 + Math.min(4.5, Math.abs(v) * 1.7)).toFixed(2));
      e.line.setAttribute('stroke-opacity', (0.35 + Math.min(0.5, Math.abs(v) * 0.15)).toFixed(2));
      e.text.setAttribute('fill', col);
      e.text.textContent = fmt(v);
      const mx = (e.a.x + e.b.x) / 2, my = (e.a.y + e.b.y) / 2;
      const dx = e.b.x - e.a.x, dy = e.b.y - e.a.y, len = Math.hypot(dx, dy) || 1;
      e.text.setAttribute('x', mx - dy / len * e.sign * 9);
      e.text.setAttribute('y', my + dx / len * e.sign * 9 + 3);
    });
    const values = [d.x[0], d.x[1], f.h[0], f.h[1], f.h[2], f.y];
    nodes.forEach((n, i) => {
      n.c.setAttribute('r', (8 + Math.min(13, Math.abs(values[i]) * 8)).toFixed(1));
      n.lt.textContent = n.label + ' ' + fmt(values[i]);
      if (n.bt) n.bt.textContent = 'b ' + signed(n.biasFn());
    });
  }

  function updateLedger() {
    const el = $('#calc-ledger');
    if (!el) return;
    const d = DATA[sample], f = forward(d.x), w = model;
    let html = '<div class="calc-title">样本 ' + d.label + '：饥饿 ' + fmt(d.x[0]) + ' · 价格贵 ' + fmt(d.x[1]) + ' · 目标 ' + fmt(d.t) + '</div>';
    for (let j = 0; j < 3; j++) {
      html += '<div class="calc-row"><span>h' + (j + 1) + ' = ' + fmt(d.x[0]) + '×(' + fmt(w.W1[j][0]) + ') + ' + fmt(d.x[1])
        + '×(' + fmt(w.W1[j][1]) + ') ' + signed(w.b1[j]) + ' = <b>' + fmt(f.z1[j]) + '</b></span>'
        + '<span>ReLU → <b>' + fmt(f.h[j]) + '</b></span></div>';
    }
    const terms = f.h.map((v, j) => fmt(v) + '×' + fmt(w.W2[j])).join(' + ');
    html += '<div class="calc-row"><span>输出 = ' + terms + ' ' + signed(w.b2) + ' = <b>' + fmt(f.z2) + '</b></span>'
      + '<span>Sigmoid → <b>' + fmt(f.y) + '</b></span></div>';
    el.innerHTML = html;
  }

  /* ---------- 损失曲线 ---------- */
  function drawLoss() {
    const c = $('#loss-canvas');
    if (!c) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = c.clientWidth || 360, h = 150;
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
      c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); c.style.height = h + 'px';
    }
    const g = c.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    g.fillStyle = '#1A1926'; g.fillRect(0, 0, w, h);
    const pad = { l: 42, r: 12, t: 12, b: 24 };
    const maxY = Math.max(0.02, history[0] * 1.05);
    g.strokeStyle = '#302E40'; g.lineWidth = 1;
    for (let i = 0; i <= 3; i++) {
      const y = pad.t + (h - pad.t - pad.b) * i / 3;
      g.beginPath(); g.moveTo(pad.l, y); g.lineTo(w - pad.r, y); g.stroke();
      g.fillStyle = '#9C99B0'; g.font = '10px ui-monospace, monospace'; g.textAlign = 'right';
      g.fillText((maxY * (1 - i / 3)).toFixed(3), pad.l - 6, y + 3);
    }
    g.textAlign = 'left'; g.fillStyle = '#9C99B0';
    g.fillText('损失 L', 6, 11); g.fillText('训练轮次 →', pad.l, h - 5);
    if (history.length < 2) return;
    const n = history.length;
    const px = (i) => pad.l + (w - pad.l - pad.r) * i / Math.max(1, n - 1);
    const py = (v) => pad.t + (h - pad.t - pad.b) * (1 - clamp(v / maxY, 0, 1));
    g.beginPath();
    history.forEach((v, i) => i ? g.lineTo(px(i), py(v)) : g.moveTo(px(i), py(v)));
    g.lineTo(px(n - 1), h - pad.b); g.lineTo(px(0), h - pad.b); g.closePath();
    g.fillStyle = 'rgba(155,140,255,0.14)'; g.fill();
    g.beginPath();
    history.forEach((v, i) => i ? g.lineTo(px(i), py(v)) : g.moveTo(px(i), py(v)));
    g.strokeStyle = '#9B8CFF'; g.lineWidth = 2; g.stroke();
  }

  /* ---------- 决策边界 ---------- */
  function drawBoundary() {
    const c = $('#boundary-canvas');
    if (!c) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = c.clientWidth || 360, h = 210;
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
      c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); c.style.height = h + 'px';
    }
    const g = c.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const nx = 48, ny = 28, cw = w / nx, ch = h / ny;
    const field = [];
    let lo = Infinity, hi = -Infinity;
    for (let ix = 0; ix < nx; ix++) {
      field[ix] = [];
      for (let iy = 0; iy < ny; iy++) {
        const p = forward([(ix + 0.5) / nx, 1 - (iy + 0.5) / ny]).y;
        field[ix][iy] = p;
        if (p < lo) lo = p;
        if (p > hi) hi = p;
      }
    }
    // 概率区间通常很窄（0.5~0.8），固定 0→1 色阶会糊成一片灰；这里按实际区间做自适应对比
    const span = Math.max(hi - lo, 0.06), mid = (lo + hi) / 2;
    for (let ix = 0; ix < nx; ix++) {
      for (let iy = 0; iy < ny; iy++) {
        const t = clamp((field[ix][iy] - mid) / span + 0.5, 0, 1);
        const r = Math.round(255 + (108 - 255) * t);
        const gg = Math.round(138 + (140 - 138) * t);
        const b = Math.round(122 + (255 - 122) * t);
        g.fillStyle = 'rgba(' + r + ',' + gg + ',' + b + ',0.62)';
        g.fillRect(ix * cw, iy * ch, cw + 0.6, ch + 0.6);
      }
    }
    g.strokeStyle = 'rgba(255,255,255,0.08)'; g.lineWidth = 1;
    for (let i = 0; i <= nx; i += 8) { g.beginPath(); g.moveTo(i * cw, 0); g.lineTo(i * cw, h); g.stroke(); }
    for (let j = 0; j <= ny; j += 7) { g.beginPath(); g.moveTo(0, j * ch); g.lineTo(w, j * ch); g.stroke(); }
    DATA.forEach((d, i) => {
      const px = d.x[0] * w, py = (1 - d.x[1]) * h;
      g.beginPath(); g.arc(px, py, i === sample ? 7 : 5.5, 0, Math.PI * 2);
      g.fillStyle = d.t > 0.5 ? '#9B8CFF' : '#FF8A7A'; g.fill();
      g.lineWidth = 2; g.strokeStyle = '#100F18'; g.stroke();
      if (i === sample) {
        g.beginPath(); g.arc(px, py, 11, 0, Math.PI * 2);
        g.strokeStyle = '#FFFFFF'; g.lineWidth = 1.5; g.stroke();
      }
    });
  }

  /* ---------- 参数列表 ---------- */
  const weightDefs = [
    { name: 'w₁ 饥饿→h1', get: () => model.W1[0][0] },
    { name: 'w₁ 价格→h1', get: () => model.W1[0][1] },
    { name: 'b h1', get: () => model.b1[0] },
    { name: 'w₁ 饥饿→h2', get: () => model.W1[1][0] },
    { name: 'w₁ 价格→h2', get: () => model.W1[1][1] },
    { name: 'b h2', get: () => model.b1[1] },
    { name: 'w₁ 饥饿→h3', get: () => model.W1[2][0] },
    { name: 'w₁ 价格→h3', get: () => model.W1[2][1] },
    { name: 'b h3', get: () => model.b1[2] },
    { name: 'w₂ h1→输出', get: () => model.W2[0] },
    { name: 'w₂ h2→输出', get: () => model.W2[1] },
    { name: 'w₂ h3→输出', get: () => model.W2[2] },
    { name: 'b 输出', get: () => model.b2 }
  ];
  function buildWeightTable() {
    const el = $('#weight-table');
    if (!el) return;
    el.innerHTML = weightDefs.map((d) =>
      '<div class="wt-item"><div class="wt-top"><span class="wt-name">' + d.name
      + '</span><span class="wt-val mono">0.000</span></div>'
      + '<div class="wt-track"><span class="wt-fill"></span></div></div>'
    ).join('');
  }
  function updateWeightTable() {
    const el = $('#weight-table');
    if (!el) return;
    $$('.wt-item', el).forEach((item, i) => {
      const v = weightDefs[i].get();
      const val = $('.wt-val', item), fill = $('.wt-fill', item);
      val.textContent = fmt(v);
      val.className = 'wt-val mono ' + (v < 0 ? 'is-neg' : 'is-pos');
      const size = Math.min(50, Math.abs(v) * 22);
      fill.style.width = size + '%';
      fill.style.left = v < 0 ? (50 - size) + '%' : '50%';
      fill.style.background = v < 0 ? '#FF8A7A' : '#9B8CFF';
    });
  }

  /* ---------- 控制与刷新 ---------- */
  const epochEl = $('#train-epoch'), lossEl = $('#train-loss'), predEl = $('#train-pred');
  const toggleBtn = $('#train-toggle'), stepBtn = $('#train-step'), resetBtn = $('#train-reset');
  const lrInput = $('#train-lr'), lrVal = $('#train-lr-val');

  function refreshAll() {
    if (epochEl) epochEl.textContent = String(epoch);
    if (lossEl) lossEl.textContent = history[history.length - 1].toFixed(5);
    if (predEl) predEl.textContent = (forward(DATA[sample].x).y * 100).toFixed(1) + '%';
    updateNetwork();
    updateLedger();
    updateWeightTable();
    drawLoss();
    drawBoundary();
  }

  function setTraining(on) {
    training = on;
    if (toggleBtn) {
      toggleBtn.textContent = on ? '暂停训练' : epoch ? '继续训练' : '开始训练';
      toggleBtn.classList.toggle('is-active', on);
    }
  }

  if (toggleBtn) toggleBtn.onclick = () => setTraining(!training);
  if (stepBtn) stepBtn.onclick = () => {
    setTraining(false);
    trainStep(parseFloat(lrInput ? lrInput.value : '0.1') || 0.1);
    epoch++;
    history.push(datasetLoss(model));
    if (history.length > 400) history.shift();
    refreshAll();
  };
  if (resetBtn) resetBtn.onclick = () => {
    setTraining(false);
    model = clone(INIT); epoch = 0; tick = 0; history = [datasetLoss(model)];
    refreshAll();
  };
  if (lrInput) lrInput.oninput = () => { if (lrVal) lrVal.textContent = parseFloat(lrInput.value).toFixed(2); };

  $$('#sample-switch .btn').forEach((b) => {
    b.onclick = () => {
      sample = parseInt(b.dataset.sample, 10) || 0;
      $$('#sample-switch .btn').forEach((x) => x.classList.toggle('is-selected', x === b));
      refreshAll();
    };
  });

  window.addEventListener('resize', () => { drawLoss(); drawBoundary(); });

  function trainFrame() {
    if (training) {
      trainStep(parseFloat(lrInput ? lrInput.value : '0.1') || 0.1);
      epoch++; tick++;
      history.push(datasetLoss(model));
      if (history.length > 400) history.shift();
      if (tick % 3 === 0 || epoch >= 500) refreshAll();
      if (epoch >= 500) setTraining(false);
    }
    requestAnimationFrame(trainFrame);
  }

  buildNetwork();
  buildWeightTable();
  refreshAll();
  requestAnimationFrame(trainFrame);
})();
