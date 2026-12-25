"use strict";

const $ = (id) => document.getElementById(id);
const number = (value, digits = 2) => value.toFixed(digits);
const pct = (value) => number(value * 100) + "%";
let activeCase = "";
let requestNumber = 0;
let benchmarkLoaded = false;
let liveEnabled = false;
let library = null;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const content = await response.json();
  if (!response.ok) throw new Error(content.error || "The request could not be completed.");
  return content;
}

function renderPrediction(container, row, context) {
  const grid = element("div", null, "results");
  for (const [label, value] of [
    ["Predicted response class", row.label],
    ["Predicted LN_IC50", number(row.predicted_ln_ic50)],
  ]) {
    const cell = element("div", null, "result");
    cell.append(element("small", label), element("strong", value));
    grid.append(cell);
  }
  const metrics = "Resistance score " + number(row.resistance_score, 3) +
    " · decision threshold " + number(row.threshold) +
    " · response cutoff " + number(row.median_cutoff);
  container.replaceChildren(
    element("p", context, "case-context"), grid, element("p", metrics, "support"),
    element("p", "The resistance score is used to assign a class. It is not a calibrated probability.", "support"),
  );
}

function sourceItem(source) {
  const item = element("li");
  const link = element("a", source.title || source.reference);
  link.href = source.url;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  item.append(link);

  const meta = element("p", null, "source-reference");
  meta.append(document.createTextNode(source.reference + " · " + source.id));
  if (source.topic) meta.append(element("span", source.topic, "badge"));
  if (source.retrieval === "live") meta.append(element("span", "live PubMed", "badge live"));
  for (const term of (source.case_terms || []).slice(0, 2)) {
    meta.append(element("span", "mentions " + term, "badge case-hit"));
  }
  item.append(meta);

  if (typeof source.score === "number") {
    const bar = element("div", null, "score");
    const fill = element("div", null, "score-fill");
    fill.style.width = Math.max(4, Math.round(source.score * 100)) + "%";
    bar.append(fill, element("span", "relevance " + number(source.score, 2), "score-label"));
    item.append(bar);
  }

  const abstract = String(source.summary || "");
  if (abstract.length > 260) {
    const details = element("details", null, "abstract");
    details.append(element("summary", "Abstract"), element("p", abstract));
    item.append(details);
  } else if (abstract) {
    item.append(element("p", abstract));
  }
  return item;
}

function renderEvidence(container, references, heading) {
  if (!references || references.length === 0) {
    container.replaceChildren();
    container.hidden = true;
    return;
  }
  const list = element("ul", null, "evidence-list");
  for (const source of references) list.append(sourceItem(source));
  container.replaceChildren(element("h3", heading), list);
  container.hidden = false;
}

function mountEvidence(container) {
  container.append($("evidence-assistant").content.cloneNode(true));
  const form = container.querySelector("form");
  const question = form.elements.question;
  const retrieve = form.querySelector("[data-retrieve]");
  const clear = form.querySelector("[data-clear]");
  const setup = form.querySelector("[data-ai-setup]");
  const note = form.querySelector("[data-generation-note]");
  const thread = container.querySelector(".literature-thread");
  const status = container.querySelector(".literature-status");
  const scope = container.querySelector(".evidence-scope");
  const meta = container.querySelector("[data-library]");
  const grounding = container.querySelector("[data-grounding]");
  const suggestions = form.querySelector("[data-suggestions]");
  const baseSuggestions = Array.from(suggestions.children).map((button) => ({
    label: button.textContent, question: button.dataset.question,
  }));
  let context = null;
  let version = 0;
  let history = [];

  function updateAvailability() {
    setup.hidden = liveEnabled;
    note.hidden = !liveEnabled;
    if (library) {
      const engine = library.retrieval === "hybrid"
        ? "hybrid search: embeddings + keywords"
        : "keyword search only";
      const embeddings = library.embeddings || {};
      const extra = {
        building: " · building embeddings…",
        failed: " · embeddings failed, see terminal",
        no_key: " · no API key",
      }[embeddings.state] || "";
      meta.textContent = "Library of " + library.papers + " papers · " + engine + extra;
      meta.title = embeddings.detail || "";
      meta.hidden = false;
      const topic = form.elements.topic;
      if (topic && topic.options.length === 1 && library.topics) {
        for (const [name, count] of Object.entries(library.topics)) {
          const option = element("option", name + " (" + count + ")");
          option.value = name;
          topic.append(option);
        }
      }
    }
  }

  function citedAnswer(node, summary, evidence) {
    const refs = new Map(evidence.map((source) => ["[" + source.id + "]", source]));
    const cited = new Set();
    for (const line of summary.split("\n")) {
      const paragraph = element("p");
      for (const chunk of line.split(/(\[PMID:\d+\])/g)) {
        const source = refs.get(chunk);
        if (source) {
          cited.add(source);
          const link = element("a", chunk, "citation");
          link.href = source.url;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          paragraph.append(link);
        } else {
          paragraph.append(document.createTextNode(chunk));
        }
      }
      node.append(paragraph);
    }
    return Array.from(cited);
  }

  function newTurn(text) {
    const turn = element("article", null, "turn");
    turn.append(element("p", text, "turn-question"));
    const body = element("div", null, "turn-body");
    body.append(element("p", "Working…", "note turn-status"));
    turn.append(body);
    thread.append(turn);
    turn.scrollIntoView({block: "nearest"});
    return {turn, body};
  }

  async function ask(mode) {
    if (!context) return;
    const asked = question.value.trim();
    const current = ++version;
    const {body} = newTurn(asked || "Evidence for this prediction");
    form.querySelectorAll("button").forEach((button) => { button.disabled = true; });
    status.textContent = mode === "generate" ? "Generating a cited answer…" : "Searching the literature…";
    try {
      const data = await api("/api/evidence", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          ...context, question: asked, mode, history,
          scope_source: form.elements.scope_source.value,
          topic: form.elements.topic.value,
          limit: Number(form.elements.limit.value),
        }),
      });
      if (current !== version) return;
      scope.textContent = data.scope;
      body.replaceChildren();
      const papers = element("div", null, "turn-sources");
      if (data.mode === "generate") {
        const cited = citedAnswer(body, data.explanation, data.evidence);
        renderEvidence(papers, cited.length ? cited : data.evidence, "Papers cited");
        history = [...history, {question: asked, answer: data.explanation}].slice(-6);
      } else {
        renderEvidence(papers, data.evidence, "Matching papers");
      }
      body.append(papers);
      if (data.notice || data.mode === "no_match") {
        body.append(element("p", data.notice || "No matching papers. Try another question or widen the topic filter.", "note"));
      }
      clear.hidden = thread.childElementCount === 0;
      status.textContent = "";
    } catch (error) {
      if (current === version) {
        body.replaceChildren(element("p", error.message, "note"));
        status.textContent = "";
      }
    } finally {
      if (current === version) form.querySelectorAll("button").forEach((button) => { button.disabled = false; });
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    ask("generate");
  });
  retrieve.addEventListener("click", () => ask("retrieve"));
  clear.addEventListener("click", () => {
    history = [];
    thread.replaceChildren();
    clear.hidden = true;
    question.value = "";
    question.focus();
  });
  function describeCase(info) {
    if (!info) {
      grounding.hidden = true;
      return;
    }
    const name = info.cell_line_name;
    const tumour = info.cancer_type_detail || info.cancer_type;
    const parts = [];
    if (name) parts.push(name);
    if (info.model_id && name) parts.push("(" + info.model_id + ")");
    else if (info.model_id) parts.push(info.model_id);
    if (tumour) parts.push("· " + tumour);
    if (info.prediction) parts.push("· predicted " + info.prediction.toLowerCase());
    const reliability = info.model_reliability_for_this_cancer_type;
    let tail = "";
    if (reliability && typeof reliability.accuracy === "number") {
      tail = " On held-out " + (tumour || "lines") + " the ensemble was correct " +
        pct(reliability.accuracy) + " of the time (n=" + reliability.held_out_lines + ").";
    }
    grounding.replaceChildren(
      element("strong", name ? "Answers grounded in " + parts.join(" ") : "Answers grounded in this prediction"),
      document.createTextNode(tail),
    );
    grounding.hidden = false;
  }

  function setSuggestions(info) {
    const items = [];
    const tumour = info && (info.cancer_type_detail || info.cancer_type);
    const name = info && info.cell_line_name;
    if (name && info.prediction) {
      items.push({
        label: "Why this prediction?",
        question: "Why might " + name + ", a " + tumour + " line, be " +
          info.prediction.toLowerCase().replace("more ", "more ") + " to Nutlin-3a?",
      });
    }
    if (tumour) {
      items.push({label: "This tumour type", question: "What is known about Nutlin-3a or MDM2 inhibition in " + tumour + "?"});
    }
    if (name) {
      items.push({label: "This cell line", question: "What has been published about the " + name + " cell line?"});
    }
    const chosen = items.concat(baseSuggestions).slice(0, 4);
    suggestions.replaceChildren(...chosen.map((item) => {
      const button = element("button", item.label, "quiet");
      button.type = "button";
      button.dataset.question = item.question;
      button.title = item.question;
      button.addEventListener("click", () => {
        question.value = button.dataset.question;
        ask(liveEnabled ? "generate" : "retrieve");
      });
      return button;
    }));
  }

  return {
    updateAvailability,
    reset(nextContext, references = [], info = null) {
      version += 1;
      context = nextContext;
      history = [];
      question.value = "";
      describeCase(context ? info : null);
      setSuggestions(context ? info : null);
      form.hidden = !context;
      form.querySelectorAll("button").forEach((button) => { button.disabled = false; });
      clear.hidden = true;
      scope.hidden = !context;
      status.textContent = "";
      thread.replaceChildren();
      if (context && references.length) {
        const turn = element("article", null, "turn");
        const body = element("div", null, "turn-body");
        const papers = element("div", null, "turn-sources");
        renderEvidence(papers, references, "Starting points for this prediction");
        body.append(papers);
        turn.append(body);
        thread.append(turn);
      }
      updateAvailability();
    },
  };
}

const caseLiterature = mountEvidence($("case-evidence"));
const uploadLiterature = mountEvidence($("upload-evidence"));

async function showCase(id) {
  const current = ++requestNumber;
  activeCase = "";
  $("case-status").textContent = "";
  $("case-result").replaceChildren();
  caseLiterature.reset(null);
  $("lab-result").hidden = true;
  $("lab-result").replaceChildren();
  $("reveal").textContent = "Reveal lab result";
  $("reveal").setAttribute("aria-expanded", "false");
  $("reveal").disabled = true;
  try {
    const row = await api("/api/cases/" + encodeURIComponent(id));
    if (current !== requestNumber) return;
    activeCase = row.model_id;
    renderPrediction($("case-result"), row, row.model_id + " · " + row.cancer_type + " · Fold " + row.fold);
    caseLiterature.reset({model_id: row.model_id}, row.evidence, row.context);
    $("reveal").disabled = false;
  } catch (error) {
    if (current === requestNumber) $("case-status").textContent = error.message;
  }
}

$("case-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const field = $("case-id");
  field.value = field.value.trim().toUpperCase();
  showCase(field.value);
});

for (const button of document.querySelectorAll("[data-case]")) {
  button.addEventListener("click", () => {
    $("case-id").value = button.dataset.case;
    showCase(button.dataset.case);
  });
}

$("reveal").addEventListener("click", async () => {
  const lab = $("lab-result");
  const button = $("reveal");
  if (!lab.hidden) {
    lab.hidden = true;
    button.textContent = "Reveal lab result";
    button.setAttribute("aria-expanded", "false");
    return;
  }
  if (!activeCase) return;
  const current = requestNumber;
  button.disabled = true;
  try {
    const value = await api("/api/cases/" + encodeURIComponent(activeCase) + "/measurement");
    if (current !== requestNumber) return;
    lab.replaceChildren(
      element("strong", "Measured LN_IC50 " + number(value.ln_ic50)),
      element("div", value.label + " · absolute prediction error " + number(value.absolute_error)),
    );
    lab.hidden = false;
    button.textContent = "Hide lab result";
    button.setAttribute("aria-expanded", "true");
  } catch (error) {
    if (current === requestNumber) $("case-status").textContent = error.message;
  } finally {
    if (current === requestNumber) button.disabled = false;
  }
});

async function submitProfile(getFile, isExample) {
  $("upload-status").textContent = "Running prediction…";
  $("upload-result").replaceChildren();
  uploadLiterature.reset(null);
  const buttons = $("upload-form").querySelectorAll("button");
  buttons.forEach((button) => { button.disabled = true; });
  try {
    const file = await getFile();
    const form = new FormData();
    form.append("expression", file, file.name || "example_expression.csv");
    const result = await api("/api/predict", {method: "POST", body: form});
    const context = isExample
      ? "Bundled example · SIDM01139 was included in the final fit."
      : "Uploaded RNA profile · Final fitted ensembles";
    renderPrediction($("upload-result"), result, context);
    uploadLiterature.reset({prediction_context: result.prediction_context}, result.evidence, {
      prediction: result.label, model_id: isExample ? "SIDM01139" : null,
    });
    $("upload-status").textContent = "";
  } catch (error) {
    $("upload-status").textContent = error.message;
  } finally {
    buttons.forEach((button) => { button.disabled = false; });
  }
}

$("upload-form").addEventListener("submit", (event) => {
  event.preventDefault();
  submitProfile(() => $("profile").files[0], false);
});

$("run-example").addEventListener("click", () => {
  submitProfile(async () => {
    const response = await fetch("/example_expression.csv");
    if (!response.ok) throw new Error("The example profile could not be loaded.");
    return response.blob();
  }, true);
});

function makeTable(columns, rows) {
  const table = element("table");
  const head = element("thead");
  const body = element("tbody");
  const firstRow = element("tr");
  for (const label of columns) {
    const th = element("th", label);
    th.scope = "col";
    firstRow.append(th);
  }
  head.append(firstRow);
  for (const values of rows) {
    const row = element("tr");
    values.forEach((value, index) => {
      const cell = element(index === 0 ? "th" : "td", value);
      if (index === 0) cell.scope = "row";
      row.append(cell);
    });
    body.append(row);
  }
  table.append(head, body);
  return table;
}

function plot(points) {
  const canvas = $("scatter");
  const ctx = canvas.getContext("2d");
  const left = 89, bottom = 419, top = 20, right = 925, min = -1, max = 10;
  const x = (value) => left + (right - left) * (value - min) / (max - min);
  const y = (value) => bottom - (bottom - top) * (value - min) / (max - min);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.font = "16px Segoe UI, sans-serif";
  ctx.strokeStyle = "#dbe6e9";
  ctx.fillStyle = "#465c6e";
  for (let value = 0; value <= 10; value += 2) {
    ctx.beginPath();
    ctx.moveTo(x(value), top); ctx.lineTo(x(value), bottom);
    ctx.moveTo(left, y(value)); ctx.lineTo(right, y(value)); ctx.stroke();
    ctx.fillText(String(value), x(value) - 5, bottom + 23);
    ctx.fillText(String(value), left - 25, y(value) + 5);
  }
  ctx.strokeStyle = "#46616d";
  ctx.setLineDash([6, 5]);
  ctx.beginPath(); ctx.moveTo(left, bottom); ctx.lineTo(right, top); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "rgba(8, 100, 81, .35)";
  for (const point of points) {
    ctx.beginPath(); ctx.arc(x(point[0]), y(point[1]), 3.5, 0, 2 * Math.PI); ctx.fill();
  }
  ctx.fillStyle = "#13283c";
  ctx.fillText("Measured LN_IC50", left + 22, 464);
  ctx.save(); ctx.translate(28, bottom - 10); ctx.rotate(-Math.PI / 2);
  ctx.fillText("Predicted LN_IC50", 0, 0); ctx.restore();
}

async function showBenchmarks() {
  if (benchmarkLoaded) return;
  try {
    const data = await api("/api/benchmarks");
    $("class-table").replaceChildren(makeTable(["Method", "Accuracy", "ROC-AUC", "F1"], data.classification.map((row) => [
      row.method === "Soft vote" ? "Voting ensemble" : row.method,
      pct(row.accuracy_mean), number(row.roc_auc_mean, 3), number(row.f1_resistant_mean, 3),
    ])));
    $("reg-table").replaceChildren(makeTable(["Method", "MAE", "RMSE", "R²"], data.regression.map((row) => [
      row.model, number(row.mae_mean, 3), number(row.rmse_mean, 3), number(row.r2_mean, 3),
    ])));
    const c = data.confusion;
    $("confusion").replaceChildren(element("strong", "Voting ensemble · confusion matrix"), makeTable(
      ["Measured class", "Pred. sensitive", "Pred. resistant"],
      [["More sensitive", c.tn, c.fp], ["More resistant", c.fn, c.tp]],
    ));
    plot(data.regression_points);
    benchmarkLoaded = true;
    $("benchmark-status").textContent = "";
  } catch (error) {
    $("benchmark-status").textContent = error.message;
  }
}

function selectView() {
  const id = ["explore", "predict", "benchmark"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "explore";
  for (const view of document.querySelectorAll(".view")) view.hidden = view.id !== id;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === "#" + id) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (id === "benchmark") showBenchmarks();
}
window.addEventListener("hashchange", selectView);
selectView();

api("/api/cases").then((data) => {
  liveEnabled = data.live_generation;
  library = data.library;
  for (const row of data.cases) {
    const option = element("option");
    option.value = row.model_id;
    option.label = row.cancer_type;
    $("case-options").append(option);
  }
  caseLiterature.updateAvailability();
  uploadLiterature.updateAvailability();
}).catch((error) => { $("case-status").textContent = error.message; });
showCase($("case-id").value);
