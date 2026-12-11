// Tab: several runs of the selected game on one chart, with the config fields that differ between
// them. The chart shows a training curve (from the exploring policy) or an evaluation metric (greedy
// games). Runs of different games are never mixed: the list is the selected game's runs only.

import { get, post } from "../api.js";
import { debounce, formatDuration, formatNumber, formatSteps, h, message, replace } from "../dom.js";
import { groupSection } from "../compare_group.js";
import { groupRuns } from "../run_groups.js";
import { loadSchema } from "../schema.js";
import { currentGame, gameUrl, isCurrent } from "../game.js";
import { LineChart, movingAverage, renderLegend, seriesColor, seriesDash } from "../chart.js";
import { bestValue, chartableDefinitions, evaluationPoints, formatMetric, headlineDefinition, trainingEvaluations } from "../evaluation_metrics.js";
import { estimatedSeconds, median, monotonic, points, secondsAtSteps } from "../metric_series.js";
import { rulesSummary } from "../rules_summary.js";

const METRIC_LABELS = { mean_score: "mean score", mean_length: "mean episode length", mean_return: "mean return" };
const TRAINING = "train:"; // metric option values: "train:<metrics key>" or "eval:<evaluation metric key>"
const EVALUATION = "eval:";
const POLL_MS = 10000;

let els = {};
let chart;
let checked = new Set();
let data = null; // {runs, differences}
let series = []; // persistent per run name so legend toggles survive redraws
let visible = false;
let timer = null;
let kindOrder = []; // the schema's model kind names, in schema order
const collapsed = new Set(); // kinds the viewer folded in the run list (kept across refreshes)

function onToggle(names, on) {
  for (const name of names) {
    if (on) checked.add(name);
    else checked.delete(name);
  }
  scheduleCompare();
}

/** The runs of `data` grouped by kind, in the schema's kind order: the order of the list, chart legend and table. */
function groupedRuns() {
  return groupRuns(data.runs, kindOrder);
}

async function refreshRuns() {
  const game = currentGame().name;
  try {
    const [runs, loaded] = await Promise.all([get(gameUrl("/api/runs", game)), loadSchema(game).catch(() => null)]);
    if (!isCurrent(game)) return;
    kindOrder = loaded ? Object.keys(loaded.schema.model_kinds) : [];
    const names = new Set(runs.map((r) => r.name));
    checked = new Set([...checked].filter((n) => names.has(n)));
    replace(
      els.list,
      runs.length === 0
        ? h("p", { class: "empty", text: `No ${currentGame().title} runs yet.` })
        : groupRuns(runs, kindOrder).map((group) => groupSection(group, checked, collapsed, onToggle)),
    );
  } catch (error) {
    if (isCurrent(game)) message(els.status, "error", error.message);
  }
}

function seriesFor(name, index) {
  let s = series.find((x) => x.label === name);
  if (!s) {
    s = { label: name, hidden: false, points: [] };
    series.push(s);
  }
  s.color = seriesColor(index);
  s.dash = seriesDash(index);
  return s;
}

/** The selected chart metric: {evaluation: false, key} for a training curve, {evaluation: true, key, definition} otherwise. */
function selectedMetric() {
  const value = els.metric.value;
  if (value.startsWith(EVALUATION)) {
    const key = value.slice(EVALUATION.length);
    return { evaluation: true, key, definition: chartableDefinitions().find((d) => d.key === key) };
  }
  return { evaluation: false, key: value.slice(TRAINING.length) };
}

function fillMetricOptions() {
  const previous = els.metric.value;
  replace(
    els.metric,
    h("optgroup", { label: "training (with exploration)" }, Object.entries(METRIC_LABELS).map(([k, label]) => h("option", { value: `${TRAINING}${k}`, text: label }))),
    h("optgroup", { label: "evaluation (greedy)" }, chartableDefinitions().map((d) => h("option", { value: `${EVALUATION}${d.key}`, text: `${d.label} (evaluation)` }))),
  );
  if ([...els.metric.options].some((o) => o.value === previous)) els.metric.value = previous;
}

/** [[x, y]] of `metric` for `run`; x = env steps, or estimated training seconds when `byTime` (null if unknown). */
function runPoints(run, metric, byTime) {
  const records = monotonic(run.metrics);
  const seconds = byTime ? estimatedSeconds(records) : null;
  if (byTime && !seconds) return null;
  if (!metric.evaluation) return points(records, metric.key, seconds);
  const evaluated = evaluationPoints(trainingEvaluations(run.evaluations), metric.key);
  if (!byTime) return evaluated;
  return evaluated.map(([steps, y]) => [secondsAtSteps(records, seconds, steps), y]).filter(([x]) => x !== null);
}

function drawChart() {
  if (!data) return;
  const metric = selectedMetric();
  const byTime = els.xAxis.value === "time";
  const window = Number(els.smooth.value);
  els.smoothLabel.textContent = window <= 1 ? "off" : `${window} points`;
  const shown = groupedRuns().flatMap((group) => group.runs).map((run, i) => {
    const s = seriesFor(run.name, i);
    s.points = movingAverage(runPoints(run, metric, byTime) ?? [], window);
    return s;
  });
  series = shown;
  chart.options.xFormat = byTime ? formatDuration : formatSteps;
  chart.options.yFormat = metric.evaluation && metric.definition ? (v) => formatMetric({ ...metric.definition, unit: "" }, v) : formatNumber;
  chart.options.empty = checked.size ? `No ${metric.evaluation ? "evaluations recorded while training" : "metrics"} for the selected runs yet.` : "Select runs to compare.";
  els.metricNote.textContent = metric.evaluation
    ? `Evaluation (greedy): complete games with the best action at every step (most likely, or highest Q-value), recorded while training. ${metric.definition?.description ?? ""}`
    : "Training (with exploration): running averages over the episodes the exploring policy played while it trained.";
  chart.setSeries(shown);
  renderLegend(els.legend, shown, () => chart.draw());
  const missingTime = byTime && data.runs.some((run) => runPoints(run, metric, true) === null);
  els.timeNote.hidden = !byTime;
  els.timeNote.textContent = missingTime
    ? "Some runs have no steps_per_second in their metrics and are left out of the time axis."
    : "Training time is estimated from the logged steps_per_second (time spent outside training updates, and pauses between resumes, are not included).";
}

/** The evaluation metric of the table: the charted one if it is an evaluation metric, else the game's headline. */
function tableEvaluationMetric() {
  const metric = selectedMetric();
  return metric.evaluation && metric.definition ? metric.definition : headlineDefinition();
}

function summaryTable() {
  const evaluated = tableEvaluationMetric();
  const evalHead = evaluated ? [`latest evaluation: ${evaluated.label}`, `best evaluation: ${evaluated.label}`] : [];
  const head = ["", "run", "algorithm", "parameters", "rules", "metrics at step", "final mean score (training)", "best mean score (training)", ...evalHead, "steps / s", "description"];
  const numeric = (t, i) => (i >= 3 && i !== 4 && i < head.length - 1 ? "num" : null);
  return h(
    "table",
    {},
    h("thead", {}, h("tr", {}, head.map((t, i) => h("th", { class: numeric(t, i), text: t })))),
    h(
      "tbody",
      {},
      tableRows(evaluated, head.length),
    ),
  );
}

/** One heading row per kind, then its runs; a run's swatch colour is its index in the grouped order (as in the chart). */
function tableRows(evaluated, columns) {
  let index = 0;
  return groupedRuns().flatMap((group) => [
    h("tr", { class: "group-row" }, h("th", { colspan: columns, text: `${group.kind} (${group.runs.length})` })),
    ...group.runs.map((run) => runTableRow(run, index++, evaluated)),
  ]);
}

function runTableRow(run, i, evaluated) {
  const records = monotonic(run.metrics);
  const scores = records.map((r) => r.mean_score).filter((v) => typeof v === "number");
  const speeds = records.map((r) => r.steps_per_second).filter((v) => typeof v === "number");
  return h(
    "tr",
    {},
    h("td", {}, h("span", { class: "swatch", style: `background:${seriesColor(i)}` })),
    h("td", { class: "mono", text: run.name }),
    h("td", { text: run.algorithm ?? "?", title: run.config_error ?? "" }),
    h("td", { class: "num", text: formatNumber(run.parameters) }),
    h("td", { text: rulesSummary(run.rules) }),
    h("td", { class: "num", text: formatSteps(records.at(-1)?.env_steps) }),
    h("td", { class: "num", text: scores.length ? formatNumber(scores[scores.length - 1], 2) : "–" }),
    h("td", { class: "num", text: scores.length ? formatNumber(Math.max(...scores), 2) : "–" }),
    evaluated ? evaluationCells(run, evaluated) : null,
    h("td", { class: "num", text: formatNumber(median(speeds), 0) }),
    h("td", { class: "small pre-wrap", text: run.description ?? "–" }),
  );
}

/** Latest and best recorded value of `definition` for `run` (any evaluation, training-time or on request). */
function evaluationCells(run, definition) {
  const values = run.evaluations.map((e) => e.statistics[definition.key]);
  if (values.length === 0) return [h("td", { class: "num muted", text: "not evaluated" }), h("td", { class: "num muted", text: "–" })];
  const best = bestValue(definition, values);
  return [
    h("td", { class: "num", text: formatMetric(definition, values.at(-1)), title: `evaluated at ${formatSteps(run.evaluations.at(-1).env_steps)} steps` }),
    h("td", { class: "num", text: definition.higher_is_better === null ? "–" : formatMetric(definition, best) }),
  ];
}

function differencesTable() {
  if (data.runs.length < 2) return h("p", { class: "muted small", text: "Select at least two runs to see how their configs differ." });
  if (data.differences.length === 0) return h("p", { class: "muted small", text: "The selected runs have identical configs." });
  const show = (v) => (v === null || v === undefined ? "None" : String(v));
  return h(
    "div",
    { style: "overflow-x:auto" },
    h(
      "table",
      {},
      h("thead", {}, h("tr", {}, h("th", { text: "field" }), data.runs.map((r) => h("th", { class: "mono", text: r.name })))),
      h(
        "tbody",
        {},
        data.differences.map((d) =>
          h("tr", {}, h("td", { class: "mono", text: `${d.section}.${d.field}` }), data.runs.map((r) => h("td", { class: "mono", text: show(d.values[r.name]) }))),
        ),
      ),
    ),
  );
}

/**
 * One block per seed group (runs <stem>-s<k> with configs equal but for the seed): each run's final training-time
 * evaluation of the table's metric, then their mean, sample standard deviation and count.
 */
function seedGroupsTable(groups) {
  const definition = tableEvaluationMetric();
  if (!definition) return h("p", { class: "muted small", text: "This game has no evaluation metric to summarise." });
  const value = (v) => (typeof v === "number" ? formatMetric(definition, v) : "–");
  const head = ["run", "train.seed", "state", "final evaluation at step", `final evaluation: ${definition.label}`];
  const rows = groups.flatMap((group) => {
    const stats = group.statistics[definition.key];
    const running = group.runs.filter((run) => ["running", "external"].includes(run.state)).length;
    const summary = stats && stats.n > 0
      ? `mean ${value(stats.mean)} · std ${stats.std === null ? "–" : value(stats.std)} · ${stats.n} of ${group.runs.length} seeds`
      : `no final evaluation yet (${group.runs.length} seeds)`;
    return [
      h("tr", { class: "group-row" }, h("th", { colspan: head.length, text: `${group.name}: ${summary}${running ? ` · ${running} still training, so not final` : ""}` })),
      ...group.runs.map((run) =>
        h(
          "tr",
          {},
          h("td", { class: "mono", text: run.name }),
          h("td", { class: "num", text: String(run.seed) }),
          h("td", { text: run.state }),
          h("td", { class: "num", text: run.env_steps === null ? "–" : formatSteps(run.env_steps) }),
          h("td", { class: "num", text: run.statistics ? value(run.statistics[definition.key]) : "not evaluated" }),
        ),
      ),
    ];
  });
  return h(
    "div",
    {},
    h("p", { class: "muted small", text: "Selected runs named <name>-s<k> whose configs differ only in the seed. Final evaluation: each run's last evaluation while training. std is the sample standard deviation (n − 1); with few seeds it is a rough guide." }),
    h(
      "div",
      { style: "overflow-x:auto" },
      h(
        "table",
        {},
        h("thead", {}, h("tr", {}, head.map((t, i) => h("th", { class: i === 1 || i >= 3 ? "num" : null, text: t })))),
        h("tbody", {}, rows),
      ),
    ),
  );
}

async function compare() {
  clearTimeout(timer);
  if (checked.size === 0) {
    data = { runs: [], differences: [] };
    drawChart();
    replace(els.tables);
    message(els.status, "", "");
    return;
  }
  const game = currentGame().name;
  let result;
  try {
    result = await post("/api/compare", { game, runs: [...checked] });
  } catch (error) {
    if (isCurrent(game)) message(els.status, "error", error.message);
    return;
  }
  if (!isCurrent(game)) return; // the game changed while waiting: these runs are not shown any more
  data = result;
  message(els.status, "", "");
  drawChart();
  renderTables();
  if (visible && data.runs.some((r) => ["running", "external"].includes(r.status.state))) timer = setTimeout(compare, POLL_MS);
}

function renderTables() {
  if (!data || data.runs.length === 0) {
    replace(els.tables);
    return;
  }
  const groups = data.seed_groups ?? [];
  replace(
    els.tables,
    groups.length ? h("div", { class: "panel" }, h("h3", { text: "Seed groups" }), seedGroupsTable(groups)) : null,
    h("div", { class: "panel" }, h("h3", { text: "Runs" }), h("div", { style: "overflow-x:auto" }, summaryTable())),
    h("div", { class: "panel" }, h("h3", { text: "Config fields that differ" }), differencesTable()),
  );
}

function onMetricChange() {
  drawChart();
  renderTables();
}

const scheduleCompare = debounce(compare, 200);

export function init(root) {
  els = {
    list: h("div", { class: "run-list compare-list" }),
    status: h("div", { class: "message", role: "status" }),
    metric: h("select", { id: "cmp-metric" }),
    metricNote: h("p", { class: "muted small" }),
    xAxis: h("select", { id: "cmp-x" }, h("option", { value: "steps", text: "env steps" }), h("option", { value: "time", text: "training time (estimated)" })),
    smooth: h("input", { type: "range", id: "cmp-smooth", min: "1", max: "50", value: "1" }),
    smoothLabel: h("span", { class: "muted small mono", text: "off" }),
    chartWrap: h("div", { class: "chart-wrap", style: "height:340px" }),
    legend: h("div", { class: "legend" }),
    timeNote: h("p", { class: "muted small", hidden: true }),
    tables: h("div", {}),
  };
  fillMetricOptions();
  els.metric.addEventListener("change", onMetricChange);
  els.xAxis.addEventListener("change", drawChart);
  els.smooth.addEventListener("input", drawChart);
  const label = (forId, text) => h("label", { for: forId, class: "label", text });
  replace(
    root,
    h("h2", { text: "Compare runs" }),
    h("p", { class: "lead", text: "Tick runs to draw them on one chart. Runs of different lengths simply end at different points; hover for values, click a legend entry to hide a line." }),
    h(
      "div",
      { class: "columns narrow-left" },
      h("div", { class: "panel sticky" }, h("div", { class: "row spread" }, h("h3", { text: "Runs", style: "margin:0" }), h("button", { type: "button", class: "clear", text: "Refresh", onclick: () => refreshRuns().then(compare) })), els.list),
      h(
        "div",
        {},
        h(
          "div",
          { class: "panel" },
          h("div", { class: "row", style: "margin-bottom:12px" }, label("cmp-metric", "metric"), els.metric, label("cmp-x", "x axis"), els.xAxis, label("cmp-smooth", "smoothing"), els.smooth, els.smoothLabel),
          els.metricNote,
          els.chartWrap,
          els.legend,
          els.timeNote,
          els.status,
        ),
        els.tables,
      ),
    ),
  );
  chart = new LineChart(els.chartWrap, { xFormat: formatSteps, empty: "Select runs to compare." });
}

export async function show() {
  visible = true;
  await refreshRuns();
  compare();
}

export function hide() {
  visible = false;
  clearTimeout(timer);
}

export function reset() {
  clearTimeout(timer);
  fillMetricOptions(); // the evaluation metrics are the new game's
  checked = new Set();
  series = [];
  data = { runs: [], differences: [] };
  drawChart();
  replace(els.list, h("p", { class: "empty", text: "Loading…" }));
  replace(els.tables);
  message(els.status, "", "");
}
