/*
 * The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
 * Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
 *
 * The scrolling story at the top of the page: full screen slides that appear and
 * fade as you scroll, the smoothed index per country, the data coverage chart,
 * the typed "speech" of the opening screen and the methodology window.
 * Every number still comes from window.LLM_VOCAB, through the helpers of app.js.
 */
(function () {
  'use strict';

  const START = 2012;
  const END = 2026.75;
  const X_TICKS = [2012, 2014, 2016, 2018, 2020, 2022, 2024, 2026];
  const reduceMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* Weighted moving average over three half-years (1, 2, 1). A gap of more than
   * one half-year starts a new segment, so the line never bridges missing data. */
  function smooth(rows) {
    const out = [];
    rows.forEach((row, i) => {
      let sum = 2 * row.index;
      let weight = 2;
      for (const j of [i - 1, i + 1]) {
        const other = rows[j];
        if (other && Math.abs(other.x - row.x) < 0.6) {
          sum += other.index;
          weight += 1;
        }
      }
      out.push({ x: row.x, y: sum / weight, raw: row.index, row });
    });
    return out;
  }

  function lastX(sources, App) {
    return Math.max(...sources.flatMap((id) => App.indexRows(id).map((r) => r.x)));
  }

  /* One country slide: smoothed index, raw half-years as dots, model releases. */
  function storyChart(root, sources, App) {
    const { t, num, SOURCES, indexRows, releases, periodLabel, BASELINE } = App;
    const box = root.querySelector('.chart-box');
    const legend = root.querySelector('.legend');
    App.register(() => {
      if (legend) {
        legend.replaceChildren(...sources.map((id) => App.h('span', { class: 'legend-item' }, [
          App.h('span', { class: 'sw', style: `background:${SOURCES[id].color}` }), App.sourceLabel(id),
        ])));
      }
      const last = lastX(sources, App);
      const end = last + 0.25;
      const chatgpt = App.decimalYear(App.DATA.releases.ChatGPT);
      // The reference band stops where the data stop (UK Commons end in 2019).
      const bands = [{ x0: BASELINE[0], x1: Math.min(BASELINE[1] + 1, end), label: t('before ChatGPT: the 100 level', 'avant ChatGPT : le niveau 100') }];
      if (end < END - 0.3) {
        bands.push({
          x0: end,
          x1: END,
          label: last < chatgpt ? t('no data after this date', 'pas de données après') : t('no data yet', 'pas encore de données'),
          cls: 'nodata',
          top: true,
        });
      }
      const width = box.clientWidth || 600;
      Charts.line(box, {
        series: sources.map((id) => ({
          id,
          label: App.sourceLabel(id),
          color: SOURCES[id].color,
          smooth: true,
          points: smooth(indexRows(id)),
          raw: indexRows(id).map((r) => ({ x: r.x, y: r.index })),
        })),
        xMin: START,
        xMax: END,
        xTicks: X_TICKS,
        yMin: 0,
        height: Math.max(260, Math.min(440, Math.round(window.innerHeight * 0.46), Math.round(width * 0.62))),
        yFormat: (v) => num(v, 0),
        yLabel: t('index, 100 = 2016 to 2022', 'indice, 100 = 2016 à 2022'),
        refY: 100,
        bands,
        releases: releases(),
        animate: true,
        // One line: the slide title names it. Two lines: legend plus direct labels.
        directLabels: sources.length > 1,
        marginLabelYears: 3,
        ariaLabel: t('LLM vocabulary index by half-year', 'Indice du vocabulaire LLM par semestre'),
        tipTitle: (x, rows) => (rows.length ? periodLabel(rows[0].p.row.period) : ''),
        tipValue: (p) => `${num(p.raw, 0)}  (${t('smoothed', 'lissé')} ${num(p.y, 0)})`,
        tipFooter: () => t('index of AI-typical words, 100 = usual level', 'indice des mots typiques de l\'IA, 100 = niveau habituel'),
      });
    });
  }

  /* Which years each chamber covers, against the ChatGPT release. */
  function coverage(root, App) {
    const { t, num, SOURCES, indexRows, h } = App;
    const order = [
      ['us_congress', 'flag_us'],
      ['assemblee', 'flag_fr'],
      ['senat', 'flag_fr'],
      ['uk_commons', 'flag_uk'],
      ['uk_open', 'flag_uk'],
      ['italia', 'flag_it'],
      ['italia_open', 'flag_it'],
    ];
    const pos = (x) => `${((x - START) / (END - START)) * 100}%`;
    App.register(() => {
      const chatgpt = App.decimalYear(App.DATA.releases.ChatGPT);
      const rows = order.map(([id, flag]) => {
        const data = indexRows(id);
        const first = Math.min(...data.map((r) => r.x)) - 0.25;
        const last = Math.max(...data.map((r) => r.x)) + 0.25;
        const speeches = data.reduce((s, r) => s + r.n_speeches, 0);
        const years = `${Math.floor(first)}–${Math.floor(last - 0.01)}`;
        const after = last > chatgpt;
        return h('div', { class: 'cov-row' }, [
          h('div', { class: 'cov-name' }, [
            h('img', { src: `assets/img/${flag}.webp`, alt: '', class: 'cov-flag', 'aria-hidden': 'true' }),
            h('span', {}, App.sourceLabel(id)),
          ]),
          h('div', { class: 'cov-track' }, [
            h('div', {
              class: 'cov-bar' + (after ? '' : ' before-only'),
              style: `left:${pos(first)};width:calc(${pos(last)} - ${pos(first)});--c:${SOURCES[id].color}`,
              title: `${App.sourceLabel(id)} · ${years} · ${num(speeches, 0)} ${t('speeches', 'discours')}`,
            }, [h('span', { class: 'cov-label' }, `${years} · ${num(speeches, 0)} ${t('speeches', 'discours')}`)]),
          ]),
        ]);
      });
      const axis = h('div', { class: 'cov-axis' }, [h('div', {}), h('div', { class: 'cov-ticks' },
        X_TICKS.map((year) => h('span', { style: `left:${pos(year)}` }, String(year))))]);
      const marker = h('div', { class: 'cov-chatgpt', style: `left:${pos(chatgpt)}` }, [h('span', {}, 'ChatGPT')]);
      const shade = h('div', { class: 'cov-after', style: `left:${pos(chatgpt)}` }, [h('span', {}, t('→ after', '→ après'))]);
      root.replaceChildren(h('div', { class: 'cov-rows' }, [h('div', { class: 'cov-overlay' }, [shade, marker])].concat(rows)), axis);
    });
  }

  /* The opening screen types a speech, word by word, like a chatbot answer. */
  function typing(root, App) {
    const target = root.querySelector('.typed');
    let timer = null;
    function run() {
      clearInterval(timer);
      const text = target.dataset[App.lang()] || '';
      if (reduceMotion()) {
        target.textContent = text;
        return;
      }
      const words = text.split(' ');
      let i = 0;
      target.textContent = '';
      timer = setInterval(() => {
        i += 1;
        target.textContent = words.slice(0, i).join(' ');
        if (i >= words.length) clearInterval(timer);
      }, 140);
    }
    App.register(run);
    return run;
  }

  /* Slides fade in when they enter the screen and fade out when they leave. */
  function reveal(onHero) {
    const slides = Array.from(document.querySelectorAll('.slide'));
    const dots = Array.from(document.querySelectorAll('.dots a'));
    const observer = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        entry.target.classList.toggle('in-view', entry.isIntersecting);
        if (entry.isIntersecting && entry.target.id === 's-hero') onHero();
      }
    }, { threshold: 0.3 });
    slides.forEach((slide) => observer.observe(slide));

    // The dot of the slide that fills most of the screen is the active one.
    const ratios = new Map();
    const active = new IntersectionObserver((entries) => {
      for (const entry of entries) ratios.set(entry.target.id, entry.intersectionRatio);
      let best = null;
      for (const [id, ratio] of ratios) if (!best || ratio > ratios.get(best)) best = id;
      dots.forEach((dot) => dot.classList.toggle('active', dot.getAttribute('href') === `#${best}` && ratios.get(best) > 0));
    }, { threshold: [0, 0.25, 0.5, 0.75, 1] });
    slides.concat(document.getElementById('appendix') || []).forEach((node) => active.observe(node));
  }

  /* "Methodology and index calculation" window, opened from every chart slide. */
  function methodDialog() {
    const dialog = document.getElementById('method-dialog');
    if (!dialog) return;
    document.addEventListener('click', (event) => {
      if (event.target.closest('[data-open-method]')) {
        event.preventDefault();
        if (typeof dialog.showModal === 'function') dialog.showModal();
        else dialog.setAttribute('open', '');
      }
      if (event.target.closest('[data-close-method]') || event.target === dialog) dialog.close();
      const deep = event.target.closest('[data-open-appendix]');
      if (deep) {
        event.preventDefault();
        if (dialog.open) dialog.close();
        const details = document.querySelector('#appendix details');
        if (details) details.open = true;
        document.getElementById('appendix').scrollIntoView({ behavior: reduceMotion() ? 'auto' : 'smooth' });
      }
    });
  }

  function start() {
    const App = window.App;
    methodDialog();
    if (!App || !App.DATA) return;
    document.querySelectorAll('[data-story-chart]').forEach((root) => storyChart(root, root.dataset.storyChart.split(','), App));
    const cov = document.getElementById('coverage');
    if (cov) coverage(cov, App);
    const hero = document.getElementById('s-hero');
    const replay = hero ? typing(hero, App) : () => {};
    reveal(replay);
    // A window resize changes the chart heights too (they follow the screen height).
    let lastHeight = window.innerHeight;
    window.addEventListener('resize', () => {
      if (Math.abs(window.innerHeight - lastHeight) > 80) {
        lastHeight = window.innerHeight;
        App.renderAll();
      }
    });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
  else start();
})();
