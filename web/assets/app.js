/*
 * The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
 * Copyright (C) 2026 Hi!ckathon #7, Group 30. LGPL-3.0-or-later, see LICENSE.
 *
 * Page logic of the data science appendix: language switch, numbers bound to the
 * data, charts, tables and the command blocks of every <details>. The story above
 * it (assets/story.js) reuses the helpers exposed as window.App. All numbers come from
 * window.LLM_VOCAB (web/data/llm_vocab.js, written by `python -m src.web.build_site`),
 * so re-running the study updates the whole page, text included.
 */
(function () {
  'use strict';

  const DATA = window.LLM_VOCAB;
  const LANG_KEY = 'hickathon30-lang';
  const BASELINE = [2016, 2022];
  const SUMMARY_YEAR = 2024;

  const SOURCES = {
    us_congress: { color: 'var(--s-us)', en: 'US Congress', fr: 'Congrès américain' },
    assemblee: { color: 'var(--s-an)', en: 'French National Assembly', fr: 'Assemblée nationale' },
    senat: { color: 'var(--s-senat)', en: 'French Senate', fr: 'Sénat' },
    uk_commons: { color: 'var(--s-uk)', en: 'UK House of Commons', fr: 'Communes (R.-U.)' },
    italia: { color: 'var(--s-it)', en: 'Italian Parliament', fr: 'Parlement italien' },
    // Same two chambers rebuilt from open data, 2016 to today (src/data/open_data.py).
    uk_open: { color: 'var(--s-uk-open)', en: 'UK Commons, open data', fr: 'Communes, open data' },
    italia_open: { color: 'var(--s-it-open)', en: 'Italian Chamber, open data', fr: 'Chambre italienne, open data' },
  };

  /* --- Language and formatting ------------------------------------------------ */

  const lang = () => (document.documentElement.lang === 'fr' ? 'fr' : 'en');
  const t = (en, fr) => (lang() === 'fr' ? fr : en);
  const sourceLabel = (id) => SOURCES[id][lang()];

  function num(value, digits) {
    const d = digits == null ? 1 : digits;
    return new Intl.NumberFormat(lang() === 'fr' ? 'fr-FR' : 'en-US', {
      minimumFractionDigits: d,
      maximumFractionDigits: d,
    }).format(value);
  }

  const pctSign = () => (lang() === 'fr' ? ' %' : '%');
  const pct = (value, digits) => num(value * 100, digits == null ? 1 : digits) + pctSign();
  const signed = (value, digits) => (value >= 0 ? '+' : '−') + num(Math.abs(value), digits);

  /* A ratio to the trend (2.4) is shown as a percent change (+140 %): easier to
   * read for a non-technical audience. 1.0 gives 0 %, 0.87 gives −13 %. */
  function ratio(value) {
    if (value == null || !isFinite(value)) return t('new', 'nouveau');
    const change = Math.round((value - 1) * 100);
    if (change === 0) return '0' + pctSign();
    return (change > 0 ? '+' : '−') + num(Math.abs(change), 0) + pctSign();
  }

  function periodLabel(period) {
    const [year, half] = period.split('-H');
    return half === '1' ? t(`H1 ${year}`, `1er semestre ${year}`) : t(`H2 ${year}`, `2e semestre ${year}`);
  }

  function decimalYear(date) {
    const d = new Date(date + 'T00:00:00');
    const start = new Date(d.getFullYear(), 0, 1);
    return d.getFullYear() + (d - start) / (365.25 * 24 * 3600 * 1000);
  }

  /* --- Data helpers ------------------------------------------------------------- */

  const indexRows = (source) => DATA.marker_index.filter((r) => r.source === source);
  const wordRows = (source, word) =>
    DATA.word_rates.filter((r) => r.source === source && r.word === word).sort((a, b) => a.year - b.year);

  function testRow(test, source, year) {
    return DATA.marker_excess.find((r) => r.test === test && r.source === source && r.year === Number(year));
  }

  function wordStats(source, word) {
    const rows = wordRows(source, word);
    const base = rows.filter((r) => r.year >= BASELINE[0] && r.year <= BASELINE[1]);
    const mean = base.length ? base.reduce((s, r) => s + r.per_million, 0) / base.length : null;
    const latest = rows.find((r) => r.year === SUMMARY_YEAR);
    const value = latest ? latest.per_million : null;
    return { rows, mean, value, ratio: mean && value != null ? value / mean : value ? Infinity : null };
  }

  function releases(names) {
    return Object.entries(DATA.releases)
      .filter(([name]) => !names || names.includes(name))
      .map(([name, date]) => ({ name, x: decimalYear(date) }));
  }

  /* --- Numbers written inside the text --------------------------------------------
   * <span data-stat="kind|arg|arg|..."> gets its value from the data, in the
   * current language. Kinds:
   *   test|field|test|source|year|format   a line of the statistical tests
   *   index|source|period                  value of the marker index
   *   word|source|word|year                occurrences per million words
   *   wordratio|source|word                SUMMARY_YEAR against the 2016-2022 mean
   *   corpus                               number of speeches studied
   *   placebo                              significant placebo tests, "k / n"
   *   excess|source|count|replication      discovery summary
   *   run                                  run folder the page was built from
   *   speeches|source                      speeches of one parliament in the study
   *   years|source                         first and last year of one parliament
   *   indexrange|source                    lowest and highest half-year index
   *   overlap|source                       open data marker rate / organizers' one, common years
   *   overlapyears|source                  common years of that check
   */
  const FORMATS = {
    ratio: (v) => ratio(v),
    z: (v) => num(v, 1),
    pct: (v) => pct(v, 1),
    pts: (v) => signed(v * 100, 1) + ' pts',
    num0: (v) => num(v, 0),
    num1: (v) => num(v, 1),
  };

  function statValue(spec) {
    const [kind, ...args] = spec.split('|');
    if (kind === 'test') {
      const [field, test, source, year, format] = args;
      const row = testRow(test, source, year);
      return row ? FORMATS[format](row[field]) : '?';
    }
    if (kind === 'index') {
      const row = indexRows(args[0]).find((r) => r.period === args[1]);
      return row ? num(row.index, 0) : '?';
    }
    if (kind === 'word') {
      const row = wordRows(args[0], args[1]).find((r) => r.year === Number(args[2]));
      return row ? num(row.per_million, 0) : '?';
    }
    if (kind === 'wordratio') return ratio(wordStats(args[0], args[1]).ratio);
    if (kind === 'corpus') return num(DATA.marker_index.reduce((s, r) => s + r.n_speeches, 0), 0);
    if (kind === 'placebo') {
      const rows = DATA.marker_excess.filter((r) => r.test === 'placebo');
      return `${rows.filter((r) => Math.abs(r.rate_z) >= 2).length} / ${rows.length}`;
    }
    if (kind === 'excess') {
      const rows = DATA.excess_words[args[0]] || [];
      if (args[1] === 'count') return num(rows.length, 0);
      const rep = rows.length ? rows.filter((r) => r.replicated).length / rows.length : 0;
      return pct(rep, 0);
    }
    if (kind === 'run') return DATA.run || '?';
    if (kind === 'speeches') return num(indexRows(args[0]).reduce((s, r) => s + r.n_speeches, 0), 0);
    if (kind === 'years') {
      const years = indexRows(args[0]).map((r) => r.year);
      return years.length ? `${Math.min(...years)}–${Math.max(...years)}` : '?';
    }
    if (kind === 'overlap' || kind === 'overlapyears') {
      const rows = (DATA.open_data_overlap || []).filter((r) => r.source === args[0]);
      if (!rows.length) return '?';
      if (kind === 'overlapyears') return `${rows[0].year}–${rows[rows.length - 1].year}`;
      const open = rows.reduce((s, r) => s + r.open_per_million, 0);
      const organizers = rows.reduce((s, r) => s + r.organizers_per_million, 0);
      return '×' + num(open / organizers, 2);
    }
    if (kind === 'indexrange') {
      const values = indexRows(args[0]).map((r) => r.index);
      return values.length ? `${num(Math.min(...values), 0)} → ${num(Math.max(...values), 0)}` : '?';
    }
    return '?';
  }

  function bindStats() {
    document.querySelectorAll('[data-stat]').forEach((node) => {
      node.textContent = statValue(node.dataset.stat);
    });
  }

  /* --- Small DOM helpers ------------------------------------------------------------ */

  function h(tag, attrs, children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (key === 'class') node.className = value;
      else if (key === 'html') node.innerHTML = value;
      else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value);
    }
    for (const child of [].concat(children || [])) {
      node.append(child instanceof Node ? child : document.createTextNode(child));
    }
    return node;
  }

  function chip(label, color, pressed, onClick, tag) {
    const node = h('button', { class: 'chip', type: 'button', 'aria-pressed': String(pressed), onclick: onClick });
    if (color) node.append(h('span', { class: 'sw', style: `background:${color}` }));
    node.append(label);
    if (tag) node.append(h('span', { class: 'tag' }, tag));
    return node;
  }

  /* Every chart registers its render function, called again on resize and on a
   * language switch (labels, number formats). */
  const renders = [];
  function register(render) {
    renders.push(render);
    render();
  }
  function renderAll() {
    bindStats();
    renders.forEach((render) => render());
  }

  /* --- Charts --------------------------------------------------------------------- */

  const X_TICKS = [2012, 2014, 2016, 2018, 2020, 2022, 2024, 2026];

  function indexChart(root, sources, withReleases) {
    const visible = new Set(sources);
    const chips = root.querySelector('.chips');
    const box = root.querySelector('.chart-box');
    const xs = DATA.marker_index.map((r) => r.x);

    register(() => {
      chips.replaceChildren(
        ...sources.map((id) =>
          chip(sourceLabel(id), SOURCES[id].color, visible.has(id), () => {
            if (visible.has(id) && visible.size > 1) visible.delete(id);
            else visible.add(id);
            renderAll();
          }))
      );
      Charts.line(box, {
        series: sources.filter((id) => visible.has(id)).map((id) => ({
          id,
          label: sourceLabel(id),
          color: SOURCES[id].color,
          points: indexRows(id).map((r) => ({ x: r.x, y: r.index, row: r })),
        })),
        xMin: Math.min(...xs) - 0.3,
        xMax: Math.max(...xs) + 0.3,
        xTicks: X_TICKS,
        yFormat: (v) => num(v, 0),
        yLabel: t('index, 2016 to 2022 average = 100', 'indice, moyenne 2016 à 2022 = 100'),
        refY: 100,
        band: { x0: BASELINE[0], x1: BASELINE[1] + 1, label: t('reference period', 'période de référence') },
        releases: withReleases ? releases() : releases(['ChatGPT']),
        ariaLabel: t('Marker index by half-year', 'Indice des mots marqueurs par semestre'),
        tipTitle: (x, rows) => (rows.length ? periodLabel(rows[0].p.row.period) : ''),
        tipValue: (p) => `${num(p.y, 0)}  (${num(p.row.per_million, 0)} / M)`,
        tipFooter: () => t('index (marker words per million words)', 'indice (mots marqueurs par million de mots)'),
      });
    });
  }

  function wordExplorer(root, cfg) {
    const primary = cfg.tableSources[0];
    const controls = cfg.controls || [];
    const words = Array.from(new Set(DATA.word_rates.filter((r) => r.source === primary).map((r) => r.word)));
    const total = (w) => wordRows(primary, w).reduce((s, r) => s + r.per_million, 0);
    words.sort((a, b) => (controls.includes(b) - controls.includes(a)) || total(b) - total(a));
    const markers = words.filter((w) => !controls.includes(w));

    // Several words can be ticked at once. The chart then shows their sum, and
    // with every marker word ticked it is the global trend behind the index.
    const selected = new Set([cfg.defaultWord]);

    const actions = root.querySelector('.word-actions');
    const chips = root.querySelector('.chips');
    const box = root.querySelector('.chart-box');
    const tableBox = root.querySelector('.word-table');
    const withTable = cfg.table !== false && tableBox;

    function toggle(word) {
      if (selected.has(word)) selected.delete(word);
      else selected.add(word);
      renderAll();
    }
    function setSelection(list) {
      selected.clear();
      list.forEach((w) => selected.add(w));
      renderAll();
    }

    /* Occurrences per million words of the ticked words, summed per year. */
    function combined(source) {
      const byYear = new Map();
      for (const w of selected) {
        for (const r of wordRows(source, w)) byYear.set(r.year, (byYear.get(r.year) || 0) + r.per_million);
      }
      return Array.from(byYear, ([year, y]) => ({ x: year + 0.5, y, year })).sort((a, b) => a.x - b.x);
    }

    function selectionLabel() {
      const onlyMarkers = selected.size === markers.length && markers.every((w) => selected.has(w));
      if (onlyMarkers) return t('every marker word, the global trend', 'tous les mots marqueurs, la tendance globale');
      if (selected.size === 1) return `« ${Array.from(selected)[0]} »`;
      return t(`${selected.size} words added up`, `${selected.size} mots cumulés`);
    }

    register(() => {
      const allTicked = markers.every((w) => selected.has(w));
      actions.replaceChildren(
        h('button', { class: 'action-btn' + (allTicked ? ' active' : ''), type: 'button', onclick: () => setSelection(markers) },
          '☑️ ' + t(`Tick every marker word (${markers.length})`, `Cocher tous les mots marqueurs (${markers.length})`)),
        h('button', { class: 'action-btn', type: 'button', onclick: () => setSelection([]) }, t('Untick all', 'Tout décocher')),
        h('span', { class: 'selection-label' }, [t('Shown: ', 'Affiché : '), h('strong', {}, selectionLabel())])
      );
      chips.replaceChildren(
        ...words.map((w) => chip(w, null, selected.has(w), () => toggle(w), controls.includes(w) ? t('control', 'contrôle') : null))
      );
      Charts.line(box, {
        series: selected.size
          ? cfg.chartSources.map((id) => ({ id, label: sourceLabel(id), color: SOURCES[id].color, points: combined(id) }))
          : [],
        xMin: 2012,
        xMax: 2027,
        xTicks: X_TICKS,
        yFormat: (v) => num(v, 0),
        yLabel: selected.size === 1
          ? t(`${selectionLabel()} per million words`, `${selectionLabel()} par million de mots`)
          : t('ticked words per million words', 'mots cochés par million de mots'),
        band: { x0: BASELINE[0], x1: BASELINE[1] + 1, label: t('reference period', 'période de référence') },
        releases: releases(['ChatGPT']),
        marginLabelYears: 4,
        ariaLabel: selectionLabel(),
        emptyText: t('Tick at least one word.', 'Cochez au moins un mot.'),
        tipTitle: (x, rows) => (rows.length ? String(rows[0].p.year) : ''),
        tipValue: (p) => num(p.y, 1),
        tipFooter: () => `${selectionLabel()}, ${t('per million words', 'par million de mots')}`,
      });

      if (!withTable) return;
      // Table: one row per word, a group of columns per parliament.
      const head1 = h('tr', {}, [h('th', { rowspan: '2' }, t('Word', 'Mot'))].concat(
        cfg.tableSources.map((id) => h('th', { colspan: '4', style: 'text-align:center' }, [
          h('span', { class: 'sw', style: `background:${SOURCES[id].color};margin-right:.4rem;vertical-align:-1px` }),
          sourceLabel(id),
        ]))
      ));
      const head2 = h('tr', {}, cfg.tableSources.flatMap(() => [
        h('th', { class: 'num' }, t('mean 2016 to 2022', 'moyenne 2016 à 2022')),
        h('th', { class: 'num' }, String(SUMMARY_YEAR)),
        h('th', { class: 'num' }, t('change', 'évolution')),
        h('th', {}, t('curve', 'courbe')),
      ]));
      // Largest rise in occurrences per million words first, so that a rare word
      // going from 0.4 to 3 (a big ratio on a handful of uses) does not lead.
      const sortKey = (s) => (s.value != null && s.mean != null ? s.value - s.mean : -Infinity);
      const rows = words
        .map((w) => ({ w, stats: cfg.tableSources.map((id) => wordStats(id, w)) }))
        .sort((a, b) => sortKey(b.stats[0]) - sortKey(a.stats[0]));
      const missing = t('n/a', 'n/d');
      const body = rows.map(({ w, stats }) => {
        // A click on a row shows that word alone.
        const tr = h('tr', { class: 'clickable' + (selected.has(w) ? ' selected' : ''), onclick: () => setSelection([w]) },
          [h('td', { class: selected.has(w) ? 'strong' : '' }, w + (controls.includes(w) ? ` (${t('control', 'contrôle')})` : ''))]);
        stats.forEach((s, i) => {
          const color = SOURCES[cfg.tableSources[i]].color;
          tr.append(
            h('td', { class: 'num' }, s.mean == null ? missing : num(s.mean, 1)),
            h('td', { class: 'num' }, s.value == null ? missing : num(s.value, 1)),
            h('td', { class: 'num' + (s.ratio >= 2 && isFinite(s.ratio) ? ' strong' : '') }, s.ratio == null ? missing : ratio(s.ratio)),
            h('td', { html: Charts.spark(s.rows.map((r) => ({ x: r.year, y: r.per_million })), color, { markX: 2022.9 }) })
          );
        });
        return tr;
      });
      tableBox.replaceChildren(h('div', { class: 'table-wrap' }, h('table', { class: 'data' }, [h('thead', {}, [head1, head2]), h('tbody', {}, body)])));
    });
  }

  function excessChart(root, source) {
    const box = root.querySelector(`.chart-box[data-source="${source}"]`);
    register(() => {
      const rows = (DATA.excess_words[source] || [])
        .filter((r) => r.replicated)
        .sort((a, b) => b.ratio - a.ratio)
        .slice(0, 15);
      Charts.bars(box, {
        rows: rows.map((r) => ({
          label: r.word,
          value: r.ratio,
          bold: r.literature,
          details: [
            [t(`Speeches with the word, ${SUMMARY_YEAR}`, `Discours avec le mot, ${SUMMARY_YEAR}`), pct(r.observed, 2)],
            [t('Expected from the trend', 'Attendu selon la tendance'), pct(r.expected, 2)],
            [t('Against the trend, train split', 'Par rapport à la tendance, partie train'), ratio(r.ratio)],
            ['z', num(r.z, 1)],
            [t('Against the trend, test split', 'Par rapport à la tendance, partie test'), ratio(r.ratio_test)],
            [t('A priori LLM marker', 'Marqueur LLM a priori'), r.literature ? t('yes', 'oui') : t('no', 'non')],
          ],
        })),
        color: SOURCES[source].color,
        valueFormat: ratio,
        tickFormat: ratio,
        // Ratios whose percent change is a round number: 0 %, +100 %, +400 %...
        ticks: [1, 2, 5, 11, 51, 101],
        ariaLabel: sourceLabel(source),
        emptyText: t(
          `No word passes the test in ${SUMMARY_YEAR} (at least +50%, z ≥ 4, found again on the test split).`,
          `Aucun mot ne passe le test en ${SUMMARY_YEAR} (au moins +50 %, z ≥ 4, retrouvé sur la partie test).`
        ),
      });
    });
  }

  const TEST_NAMES = {
    real: { en: 'Real', fr: 'Réel' },
    placebo: { en: 'Placebo', fr: 'Placebo' },
    real_dedup: { en: 'Real, no copies', fr: 'Réel, sans copies' },
    placebo_dedup: { en: 'Placebo, no copies', fr: 'Placebo, sans copies' },
  };

  function testsTable(root) {
    const shown = new Set(['real', 'placebo']);
    const chips = root.querySelector('.chips');
    const box = root.querySelector('.tests-table');
    register(() => {
      chips.replaceChildren(
        ...Object.keys(TEST_NAMES).map((k) =>
          chip(TEST_NAMES[k][lang()], null, shown.has(k), () => {
            if (shown.has(k) && shown.size > 1) shown.delete(k);
            else shown.add(k);
            renderAll();
          }))
      );
      const head = h('tr', {}, [
        t('Test', 'Test'), t('Parliament', 'Parlement'), t('Year', 'Année'),
        t('Markers per M, observed', 'Marqueurs par M, observé'), t('expected', 'attendu'), t('vs trend', 'vs tendance'), 'z',
        t('Speeches with a marker', 'Discours avec un marqueur'), t('expected', 'attendu'), t('gap', 'écart'),
      ].map((label, i) => h('th', { class: i >= 2 ? 'num' : '' }, label)));
      const body = DATA.marker_excess.filter((r) => shown.has(r.test)).map((r) => {
        const strong = Math.abs(r.rate_z) >= 2 ? ' strong' : '';
        return h('tr', {}, [
          h('td', {}, TEST_NAMES[r.test][lang()]),
          h('td', {}, [h('span', { class: 'sw', style: `background:${SOURCES[r.source].color};margin-right:.4rem;vertical-align:-1px` }), sourceLabel(r.source)]),
          h('td', { class: 'num' }, String(r.year)),
          h('td', { class: 'num' }, num(r.rate_per_million, 0)),
          h('td', { class: 'num' }, num(r.rate_expected_per_million, 0)),
          h('td', { class: 'num' + strong }, ratio(r.rate_ratio)),
          h('td', { class: 'num' + strong }, num(r.rate_z, 1)),
          h('td', { class: 'num' }, pct(r.share_observed, 1)),
          h('td', { class: 'num' }, pct(r.share_expected, 1)),
          h('td', { class: 'num' }, signed(r.share_gap * 100, 1) + ' pts'),
        ]);
      });
      box.replaceChildren(h('div', { class: 'table-wrap' }, h('table', { class: 'data' }, [h('thead', {}, head), h('tbody', {}, body)])));
    });
  }

  /* Data table of an index chart, inside its <details>. */
  function indexTable(node) {
    const sources = node.dataset.sources.split(',');
    register(() => {
      const periods = Array.from(new Set(DATA.marker_index.filter((r) => sources.includes(r.source)).map((r) => r.period))).sort();
      const head = h('tr', {}, [h('th', {}, t('Half-year', 'Semestre'))].concat(sources.map((id) => h('th', { class: 'num' }, sourceLabel(id)))));
      const body = periods.map((period) => h('tr', {}, [h('td', {}, periodLabel(period))].concat(sources.map((id) => {
        const row = indexRows(id).find((r) => r.period === period);
        return h('td', { class: 'num' + (row && row.index >= 150 ? ' strong' : '') }, row ? num(row.index, 0) : t('n/a', 'n/d'));
      }))));
      node.replaceChildren(h('div', { class: 'table-wrap' }, h('table', { class: 'data' }, [h('thead', {}, head), h('tbody', {}, body)])));
    });
  }

  /* --- <details> summaries and command blocks ----------------------------------------- */

  function decorateDetails() {
    document.querySelectorAll('details.explain').forEach((details) => {
      const titleFr = details.dataset.titleFr || 'Reproduire et comprendre cette courbe';
      const titleEn = details.dataset.titleEn || 'Reproduce and understand this chart';
      const summary = h('summary', {}, [
        h('span', { class: 'arrow', 'aria-hidden': 'true' }, '▶'),
        h('span', {}, ['🔧 ', h('span', { lang: 'fr' }, titleFr), h('span', { lang: 'en' }, titleEn)]),
        h('span', { class: 'hint' }, [
          h('span', { class: 'hint-open' }, [h('span', { lang: 'fr' }, 'Cliquer pour déplier'), h('span', { lang: 'en' }, 'Click to expand')]),
          h('span', { class: 'hint-close' }, [h('span', { lang: 'fr' }, 'Cliquer pour replier'), h('span', { lang: 'en' }, 'Click to collapse')]),
        ]),
      ]);
      details.prepend(summary);
    });
  }

  function codeBlock(command) {
    return h('pre', { class: 'code' }, [h('code', {}, command), h('button', { class: 'copy-btn', type: 'button' }, t('Copy', 'Copier'))]);
  }

  function commandBlocks() {
    // Copy buttons written in the HTML follow the language like the generated ones.
    register(() => {
      document.querySelectorAll('pre.code .copy-btn').forEach((button) => { button.textContent = t('Copy', 'Copier'); });
    });
    document.querySelectorAll('.cmds').forEach((node) => {
      register(() => {
        const show = `python -m src.web.show ${node.dataset.show}`;
        const steps = [
          [t('Once, from the root of the repository: install the dependencies (Python 3.10). The competition data must sit in Info/, it is not redistributed.',
             'Une fois, depuis la racine du dépôt : installer les dépendances (Python 3.10). Les données du concours doivent être dans Info/, elles ne sont pas redistribuées.'),
           ['pip install -r requirements.txt']],
          [t('Recompute the whole study: about 3 minutes on a laptop CPU, no GPU. The journal goes to outputs/logs/, the metrics to MLflow (mlruns/).',
             "Recalculer toute l'étude : environ 3 minutes sur le processeur d'un portable, sans GPU. Le journal va dans outputs/logs/, les métriques dans MLflow (mlruns/)."),
           ['python -m src.analysis.run_llm_vocabulary']],
          [t('Copy the results of the latest run into this page (web/data/).', 'Copier les résultats du dernier run dans cette page (web/data/).'),
           ['python -m src.web.build_site']],
          [t('Print in the terminal the exact numbers of this chart.', 'Afficher dans le terminal les chiffres exacts de cette courbe.'),
           node.dataset.word ? [show, `${show} --word ${node.dataset.word}`] : [show]],
        ];
        node.replaceChildren(...steps.map(([text, commands], i) =>
          h('div', { class: 'cmd-step' }, [h('p', {}, `${i + 1}. ${text}`)].concat(commands.map(codeBlock)))));
      });
    });

    document.addEventListener('click', (event) => {
      const button = event.target.closest('.copy-btn');
      if (!button) return;
      const command = button.parentElement.querySelector('code').textContent;
      const done = () => {
        button.textContent = t('Copied', 'Copié');
        setTimeout(() => { button.textContent = t('Copy', 'Copier'); }, 1500);
      };
      if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(command).then(done, done);
      else {
        const area = h('textarea', { style: 'position:fixed;opacity:0' }, command);
        document.body.append(area);
        area.select();
        try { document.execCommand('copy'); } catch (e) { /* the text stays selectable by hand */ }
        area.remove();
        done();
      }
    });
  }

  /* --- Theme and language switches, revealed by a growing circle ------------------------ */

  function revealFrom(button, apply) {
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduce || typeof document.startViewTransition !== 'function') {
      apply();
      return;
    }
    const { left, top, width, height } = button.getBoundingClientRect();
    const x = left + width / 2;
    const y = top + height / 2;
    const radius = Math.hypot(Math.max(x, window.innerWidth - x), Math.max(y, window.innerHeight - y));
    const root = document.documentElement;
    root.style.setProperty('--reveal-x', `${x}px`);
    root.style.setProperty('--reveal-y', `${y}px`);
    root.style.setProperty('--reveal-radius', `${radius}px`);
    document.startViewTransition(apply);
  }

  function setupToggles() {
    document.getElementById('lang-toggle').addEventListener('click', (event) => {
      revealFrom(event.currentTarget, () => {
        const next = lang() === 'fr' ? 'en' : 'fr';
        document.documentElement.lang = next;
        try { localStorage.setItem(LANG_KEY, next); } catch (e) { /* private browsing */ }
        renderAll();
      });
    });
  }

  /* --- Start ---------------------------------------------------------------------------- */

  function start() {
    setupToggles();
    decorateDetails();
    if (!DATA) {
      document.querySelector('main').prepend(h('div', { class: 'error-banner' },
        'web/data/llm_vocab.js is missing. Run: python -m src.analysis.run_llm_vocabulary, then python -m src.web.build_site'));
      return;
    }
    commandBlocks();
    indexChart(document.getElementById('chart-overview'), ['us_congress', 'assemblee', 'senat', 'uk_commons', 'italia', 'uk_open', 'italia_open'], false);
    indexChart(document.getElementById('chart-us-index'), ['us_congress'], true);
    wordExplorer(document.getElementById('chart-us-words'), {
      chartSources: ['us_congress', 'uk_commons', 'uk_open'], tableSources: ['us_congress', 'uk_open'], defaultWord: 'unwavering', controls: ['critical'],
    });
    excessChart(document.getElementById('chart-us-excess'), 'us_congress');
    indexChart(document.getElementById('chart-eu-index'), ['assemblee', 'senat', 'uk_commons', 'italia'], true);
    indexChart(document.getElementById('chart-open-index'), ['uk_commons', 'uk_open', 'italia', 'italia_open'], true);
    wordExplorer(document.getElementById('chart-fr-words'), {
      chartSources: ['assemblee', 'senat'], tableSources: ['assemblee', 'senat'], defaultWord: 'crucial',
    });
    excessChart(document.getElementById('chart-fr-excess'), 'assemblee');
    excessChart(document.getElementById('chart-fr-excess'), 'senat');
    wordExplorer(document.getElementById('chart-it-words'), {
      chartSources: ['italia', 'italia_open'], tableSources: ['italia', 'italia_open'], defaultWord: 'cruciale', table: false,
    });
    testsTable(document.getElementById('tests'));
    document.querySelectorAll('[data-table="index"]').forEach(indexTable);
    bindStats();

    // Redraw when a chart's width changes (window resize, sidebar, rotation).
    let lastWidth = document.querySelector('main').clientWidth;
    let timer = null;
    new ResizeObserver(() => {
      const width = document.querySelector('main').clientWidth;
      if (width === lastWidth) return;
      lastWidth = width;
      clearTimeout(timer);
      timer = setTimeout(renderAll, 120);
    }).observe(document.querySelector('main'));
    // Charts drawn inside a closed <details> have no width yet: draw them on opening.
    document.querySelectorAll('details').forEach((d) => d.addEventListener('toggle', () => { if (d.open) renderAll(); }));
  }

  // Helpers shared with the story (assets/story.js), which starts after this file.
  window.App = {
    DATA, SOURCES, BASELINE, lang, t, num, ratio, periodLabel, decimalYear,
    indexRows, releases, register, renderAll, h, sourceLabel,
  };

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
  else start();
})();
