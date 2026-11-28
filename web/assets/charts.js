/*
 * The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
 * Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
 *
 * Tiny SVG chart kit, no dependency. Classic script (not a module) so the page
 * also works when opened from the disk. Colours are CSS variables, so the dark
 * theme switches without redrawing.
 *
 *   Charts.line(container, options)  line chart with crosshair tooltip
 *   Charts.bars(container, options)  horizontal bars on a log scale
 *   Charts.spark(points, color)      inline sparkline, returns an SVG string
 */
(function () {
  'use strict';

  const NS = 'http://www.w3.org/2000/svg';

  function svgEl(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
    if (parent) parent.appendChild(node);
    return node;
  }

  function text(parent, x, y, content, cls, attrs) {
    const node = svgEl('text', Object.assign({ x, y, class: cls }, attrs || {}), parent);
    node.textContent = content;
    return node;
  }

  function escapeHtml(value) {
    return String(value).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  function scale(d0, d1, r0, r1) {
    const f = (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
    f.invert = (p) => d0 + ((p - r0) / (r1 - r0 || 1)) * (d1 - d0);
    return f;
  }

  /* Round steps (1, 2, 5 x 10^n) covering [min, max]. */
  function niceTicks(min, max, count) {
    const raw = (max - min) / count;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / mag;
    const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
    const ticks = [];
    for (let v = Math.floor(min / step) * step; v <= max + step * 0.999; v += step) {
      ticks.push(Number(v.toFixed(10)));
      if (v >= max) break;
    }
    return ticks;
  }

  function tooltip(container) {
    const tip = document.createElement('div');
    tip.className = 'tip';
    tip.hidden = true;
    tip.setAttribute('role', 'status');
    container.appendChild(tip);
    return tip;
  }

  /* Keep the tooltip inside the chart, on the side of the pointer with room. */
  function placeTip(tip, container, x, y) {
    const width = container.clientWidth;
    const tw = tip.offsetWidth;
    const th = tip.offsetHeight;
    let left = x + 16;
    if (left + tw > width) left = x - tw - 16;
    tip.style.left = Math.max(0, left) + 'px';
    tip.style.top = Math.max(0, y - th / 2) + 'px';
  }

  /* Monotone cubic curve through pixel points (Fritsch and Carlson): smooth,
   * never overshoots, so a smoothed line cannot invent a peak. */
  function monotonePath(pts) {
    const n = pts.length;
    if (n < 3) return pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('');
    const dx = [], m = [];
    for (let i = 0; i < n - 1; i++) {
      dx.push(pts[i + 1][0] - pts[i][0]);
      m.push((pts[i + 1][1] - pts[i][1]) / (dx[i] || 1));
    }
    const tangent = [m[0]];
    for (let i = 1; i < n - 1; i++) {
      tangent.push(m[i - 1] * m[i] <= 0 ? 0
        : (3 * (dx[i - 1] + dx[i])) / ((2 * dx[i] + dx[i - 1]) / m[i - 1] + (dx[i] + 2 * dx[i - 1]) / m[i]));
    }
    tangent.push(m[n - 2]);
    let d = `M${pts[0][0].toFixed(1)},${pts[0][1].toFixed(1)}`;
    for (let i = 0; i < n - 1; i++) {
      const h = dx[i] / 3;
      d += `C${(pts[i][0] + h).toFixed(1)},${(pts[i][1] + tangent[i] * h).toFixed(1)} ` +
        `${(pts[i + 1][0] - h).toFixed(1)},${(pts[i + 1][1] - tangent[i + 1] * h).toFixed(1)} ` +
        `${pts[i + 1][0].toFixed(1)},${pts[i + 1][1].toFixed(1)}`;
    }
    return d;
  }

  function pointerX(svg, width, event) {
    const rect = svg.getBoundingClientRect();
    return (event.clientX - rect.left) * (width / rect.width);
  }

  /*
   * Line chart.
   *   series      [{ id, label, color, points: [{ x, y, ...extra }] }]
   *   xMin, xMax  domain of the x axis (decimal years)
   *   xTicks      values of the x ticks, xTickFormat(value)
   *   yLabel      title of the y axis, yFormat(value)
   *   refY        horizontal dashed reference line
   *   band        { x0, x1, label } shaded period
   *   bands       [{ x0, x1, label, cls, top }] more shaded periods (e.g. "no data yet"),
   *               labelled at the top when `top` is set
   *   series[].smooth  draw a monotone curve instead of straight segments
   *   series[].raw     [{ x, y }] raw values drawn as faint dots behind the line
   *   animate     lines get pathLength=1 and the class "draw", for a CSS draw-in
   *   releases    [{ name, x }] vertical lines labelled at the top
   *   tipTitle(x, rows), tipValue(point, series)
   */
  function line(container, opts) {
    container.innerHTML = '';
    container.classList.add('chart');
    const series = opts.series.filter((s) => s.points.length);
    if (!series.length) {
      container.innerHTML = '<p class="chart-empty">' + escapeHtml(opts.emptyText || '') + '</p>';
      return;
    }

    const width = Math.max(300, container.clientWidth || 600);
    const height = opts.height || (width < 560 ? 280 : 340);
    const withLabels = opts.directLabels !== false && width >= 560;
    const labelSpace = withLabels
      ? Math.min(170, 14 + 7 * Math.max(...series.map((s) => s.label.length)))
      : 14;
    const margin = { top: 14, right: labelSpace, bottom: 30, left: 54 };

    const points = series.flatMap((s) => s.points);
    const xMin = opts.xMin != null ? opts.xMin : Math.min(...points.map((p) => p.x));
    const xMax = opts.xMax != null ? opts.xMax : Math.max(...points.map((p) => p.x));
    const x = scale(xMin, xMax, margin.left, width - margin.right);

    // Release labels, one row each when they would touch. A label's vertical line
    // runs down through every row below it, so a label goes BELOW every row whose
    // last label still covers its x. Two labels never overlap and no line ever
    // crosses a label.
    const rowsEnd = [];
    const releases = (opts.releases || [])
      .filter((r) => r.x >= xMin && r.x <= xMax)
      .sort((a, b) => a.x - b.x)
      .map((r) => {
        const px = x(r.x);
        let lastBusy = -1;
        rowsEnd.forEach((end, i) => { if (end >= px) lastBusy = i; });
        const row = lastBusy + 1;
        if (row === rowsEnd.length) rowsEnd.push(0);
        rowsEnd[row] = px + 10 + r.name.length * 6.3;
        return Object.assign({}, r, { px, row });
      });
    const releaseTop = margin.top;
    margin.top += rowsEnd.length * 14 + (rowsEnd.length ? 4 : 0);

    const yValues = points.map((p) => p.y).concat(opts.refY != null ? [opts.refY] : []);
    const yMin = opts.yMin != null ? opts.yMin : 0;
    const yTicks = niceTicks(yMin, Math.max(...yValues) * 1.04, 5);
    const y = scale(yTicks[0], yTicks[yTicks.length - 1], height - margin.bottom, margin.top);

    const svg = svgEl('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': opts.ariaLabel || '' }, container);
    const plotBottom = height - margin.bottom;
    const plotRight = width - margin.right;

    const bands = (opts.band ? [opts.band] : []).concat(opts.bands || []);
    for (const b of bands) {
      const x0 = Math.max(x(b.x0), margin.left);
      const x1 = Math.min(x(b.x1), plotRight);
      if (x1 <= x0) continue;
      svgEl('rect', { x: x0, y: margin.top, width: x1 - x0, height: plotBottom - margin.top, class: 'band ' + (b.cls || '') }, svg);
      if (b.label) text(svg, x0 + 6, b.top ? margin.top + 14 : plotBottom - 7, b.label, 'band-label ' + (b.cls || ''));
    }

    const grid = svgEl('g', { class: 'grid' }, svg);
    for (const t of yTicks) {
      svgEl('line', { x1: margin.left, x2: plotRight, y1: y(t), y2: y(t) }, grid);
      text(svg, margin.left - 8, y(t), opts.yFormat ? opts.yFormat(t) : t, 'tick', { 'text-anchor': 'end', 'dominant-baseline': 'middle' });
    }
    svgEl('line', { x1: margin.left, x2: plotRight, y1: plotBottom, y2: plotBottom, class: 'axis-line' }, svg);
    for (const t of opts.xTicks || []) {
      if (t < xMin || t > xMax) continue;
      svgEl('line', { x1: x(t), x2: x(t), y1: plotBottom, y2: plotBottom + 4, class: 'axis-line' }, svg);
      text(svg, x(t), plotBottom + 18, opts.xTickFormat ? opts.xTickFormat(t) : t, 'tick', { 'text-anchor': 'middle' });
    }
    if (opts.yLabel) {
      text(svg, 12, (margin.top + plotBottom) / 2, opts.yLabel, 'axis-title', {
        'text-anchor': 'middle',
        transform: `rotate(-90 12 ${(margin.top + plotBottom) / 2})`,
      });
    }
    if (opts.refY != null) {
      svgEl('line', { x1: margin.left, x2: plotRight, y1: y(opts.refY), y2: y(opts.refY), class: 'ref' }, svg);
    }
    for (const r of releases) {
      const labelY = releaseTop + r.row * 14 + 9;
      svgEl('line', { x1: r.px, x2: r.px, y1: labelY + 4, y2: plotBottom, class: 'release' }, svg);
      text(svg, r.px + 3, labelY, r.name, 'release-label');
    }

    const sorted = series.map((s) => ({ s, pts: s.points.slice().sort((a, b) => a.x - b.x) }));
    for (const { s } of sorted) {
      for (const p of s.raw || []) {
        const dot = svgEl('circle', { cx: x(p.x), cy: y(p.y), r: 3.2, class: 'series-raw' }, svg);
        dot.style.fill = s.color;
      }
    }
    for (const { s, pts } of sorted) {
      const pixels = pts.map((p) => [x(p.x), y(p.y)]);
      const d = s.smooth
        ? monotonePath(pixels)
        : pixels.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('');
      const path = svgEl('path', { d, class: 'series-line' + (opts.animate ? ' draw' : '') }, svg);
      if (opts.animate) path.setAttribute('pathLength', '1');
      path.style.stroke = s.color;
      if (opts.markers !== false && !s.smooth) {
        for (const p of pts) {
          const dot = svgEl('circle', { cx: x(p.x), cy: y(p.y), r: 2.6, class: 'series-dot' }, svg);
          dot.style.fill = s.color;
        }
      }
    }

    // Direct labels: in the right margin for lines that reach the recent years,
    // just above the end for lines that stop earlier (UK Commons in 2019).
    if (withLabels) {
      const ends = sorted.map(({ s, pts }) => {
        const last = pts[pts.length - 1];
        return { s, last, px: x(last.x), py: y(last.y) };
      });
      const marginAfter = xMax - (opts.marginLabelYears || 2.5);
      for (const e of ends.filter((e) => e.last.x < marginAfter)) {
        text(svg, e.px, e.py - 10, e.s.label, 'direct-label', { 'text-anchor': 'middle' });
      }
      let previous = -Infinity;
      for (const e of ends.filter((e) => e.last.x >= marginAfter).sort((a, b) => a.py - b.py)) {
        const ly = Math.max(e.py, previous + 16);
        previous = ly;
        const leader = svgEl('path', { d: `M${e.px},${e.py} L${plotRight + 4},${ly}`, class: 'leader' }, svg);
        leader.style.stroke = e.s.color;
        text(svg, plotRight + 8, ly, e.s.label, 'direct-label', { 'dominant-baseline': 'middle' });
      }
    }

    // Hover layer: crosshair on the nearest x, one dot per series, tooltip.
    const xs = Array.from(new Set(points.map((p) => p.x))).sort((a, b) => a - b);
    const hover = svgEl('g', { visibility: 'hidden' }, svg);
    const cross = svgEl('line', { y1: margin.top, y2: plotBottom, class: 'crosshair' }, hover);
    const dots = sorted.map(({ s }) => {
      const dot = svgEl('circle', { r: 5, class: 'hover-dot' }, hover);
      dot.style.fill = s.color;
      return dot;
    });
    const overlay = svgEl('rect', { x: margin.left, y: margin.top, width: plotRight - margin.left, height: plotBottom - margin.top, fill: 'transparent' }, svg);
    const tip = tooltip(container);

    function show(event) {
      const mx = pointerX(svg, width, event);
      const xv = x.invert(mx);
      let best = xs[0];
      for (const v of xs) if (Math.abs(v - xv) < Math.abs(best - xv)) best = v;
      cross.setAttribute('x1', x(best));
      cross.setAttribute('x2', x(best));
      hover.setAttribute('visibility', 'visible');
      const rows = [];
      sorted.forEach(({ s, pts }, i) => {
        const p = pts.find((q) => Math.abs(q.x - best) < 1e-9);
        if (p) {
          dots[i].setAttribute('cx', x(p.x));
          dots[i].setAttribute('cy', y(p.y));
          dots[i].setAttribute('visibility', 'visible');
          rows.push({ s, p });
        } else {
          dots[i].setAttribute('visibility', 'hidden');
        }
      });
      rows.sort((a, b) => b.p.y - a.p.y);
      tip.innerHTML =
        `<div class="tip-title">${escapeHtml(opts.tipTitle ? opts.tipTitle(best, rows) : best)}</div>` +
        rows
          .map(({ s, p }) =>
            `<div class="tip-row"><span class="sw" style="background:${s.color}"></span>` +
            `<span class="tip-name">${escapeHtml(s.label)}</span>` +
            `<span class="tip-val">${escapeHtml(opts.tipValue ? opts.tipValue(p, s) : p.y)}</span></div>`)
          .join('') +
        (opts.tipFooter ? `<div class="muted" style="margin-top:.25rem;font-size:.75rem">${escapeHtml(opts.tipFooter(best, rows))}</div>` : '');
      tip.hidden = false;
      const box = container.getBoundingClientRect();
      placeTip(tip, container, event.clientX - box.left, event.clientY - box.top);
    }

    overlay.addEventListener('pointermove', show);
    overlay.addEventListener('pointerdown', show);
    overlay.addEventListener('pointerleave', () => {
      hover.setAttribute('visibility', 'hidden');
      tip.hidden = true;
    });
  }

  /*
   * Horizontal bars on a log scale (ratios), reference line at 1.
   *   rows        [{ label, value, bold, details: [[name, value], ...] }]
   *   color       CSS colour of the bars
   *   valueFormat(value), tickFormat(value) (default "×value")
   *   ticks       tick values, to replace the default 1, 2, 5, 10...
   */
  function bars(container, opts) {
    container.innerHTML = '';
    container.classList.add('chart');
    const rows = opts.rows;
    if (!rows.length) {
      container.innerHTML = '<p class="chart-empty">' + escapeHtml(opts.emptyText || '') + '</p>';
      return;
    }
    const width = Math.max(280, container.clientWidth || 500);
    const rowH = 26;
    const labelW = Math.min(180, 16 + 7.4 * Math.max(...rows.map((r) => r.label.length)));
    const margin = { top: 6, right: 64, bottom: 30, left: labelW };
    const height = margin.top + margin.bottom + rows.length * rowH;
    const maxPow = Math.ceil(Math.log10(Math.max(...rows.map((r) => r.value), 2)));
    const top = Math.pow(10, maxPow);
    const x = (v) => margin.left + (Math.log10(Math.max(v, 1)) / Math.log10(top)) * (width - margin.left - margin.right);

    const svg = svgEl('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': opts.ariaLabel || '' }, container);
    const plotBottom = height - margin.bottom;
    const grid = svgEl('g', { class: 'grid' }, svg);
    let ticks = [];
    for (let p = 0; p <= maxPow; p++) {
      ticks.push(Math.pow(10, p));
      if (maxPow <= 2 && p < maxPow) ticks.push(2 * Math.pow(10, p), 5 * Math.pow(10, p));
    }
    if (opts.ticks) ticks = opts.ticks.filter((v) => v <= top);
    for (const t of ticks.sort((a, b) => a - b)) {
      svgEl('line', { x1: x(t), x2: x(t), y1: margin.top, y2: plotBottom }, grid);
      text(svg, x(t), plotBottom + 18, opts.tickFormat ? opts.tickFormat(t) : '×' + t, 'tick', { 'text-anchor': 'middle' });
    }
    svgEl('line', { x1: margin.left, x2: margin.left, y1: margin.top, y2: plotBottom, class: 'axis-line' }, svg);

    const tip = tooltip(container);
    rows.forEach((r, i) => {
      const cy = margin.top + i * rowH + rowH / 2;
      const g = svgEl('g', { class: 'bar-row' }, svg);
      const bar = svgEl('rect', { x: margin.left, y: cy - 7, width: Math.max(2, x(r.value) - margin.left), height: 14, rx: 3, class: 'bar' }, g);
      bar.style.fill = opts.color;
      text(g, margin.left - 8, cy, r.label, 'bar-label' + (r.bold ? ' bold' : ''), { 'text-anchor': 'end', 'dominant-baseline': 'middle' });
      text(g, x(r.value) + 6, cy, opts.valueFormat ? opts.valueFormat(r.value) : r.value, 'bar-value', { 'dominant-baseline': 'middle' });
      const hit = svgEl('rect', { x: 0, y: cy - rowH / 2, width, height: rowH, fill: 'transparent' }, g);
      const showTip = (event) => {
        tip.innerHTML = `<div class="tip-title">${escapeHtml(r.label)}</div>` +
          (r.details || []).map(([k, v]) => `<div class="tip-kv"><span>${escapeHtml(k)}</span><span class="tip-val">${escapeHtml(v)}</span></div>`).join('');
        tip.hidden = false;
        const box = container.getBoundingClientRect();
        placeTip(tip, container, event.clientX - box.left, event.clientY - box.top);
      };
      hit.addEventListener('pointermove', showTip);
      hit.addEventListener('pointerdown', showTip);
      hit.addEventListener('pointerleave', () => { tip.hidden = true; });
    });
  }

  /* Sparkline for tables: one series, a dot on the last value. */
  function spark(points, color, opts) {
    const w = (opts && opts.width) || 96;
    const h = (opts && opts.height) || 24;
    if (!points.length) return '';
    const xs = points.map((p) => p.x);
    const ys = points.map((p) => p.y);
    const x = scale(Math.min(...xs), Math.max(...xs), 2, w - 4);
    const y = scale(0, Math.max(...ys, 1e-9), h - 3, 3);
    const d = points.map((p, i) => `${i ? 'L' : 'M'}${x(p.x).toFixed(1)},${y(p.y).toFixed(1)}`).join('');
    const last = points[points.length - 1];
    const marker = opts && opts.markX != null
      ? `<line x1="${x(opts.markX)}" x2="${x(opts.markX)}" y1="1" y2="${h - 1}" stroke="var(--grid)" stroke-width="1"/>`
      : '';
    return `<svg class="spark" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-hidden="true">${marker}` +
      `<path d="${d}" fill="none" stroke="${color}" stroke-width="1.6" stroke-linejoin="round"/>` +
      `<circle cx="${x(last.x)}" cy="${y(last.y)}" r="2.2" fill="${color}"/></svg>`;
  }

  window.Charts = { line, bars, spark, escapeHtml };
})();
