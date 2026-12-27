"use strict";

const CIRCUMFERENCE = 2 * Math.PI * 50;
let predictionData = null;

function showBanner(message) {
  const banner = document.getElementById("status-banner");
  if (!banner) return;
  banner.textContent = message;
  banner.classList.remove("hidden");
}

function pct(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function renderOverview(summary) {
  const ds = summary.dataset;
  document.getElementById("kpi-rows").textContent = String(ds.rows);
  document.getElementById("kpi-split").textContent = `Test set: ${ds.test_set_size} passengers`;
  document.getElementById("kpi-survival").textContent = pct(ds.survival_rate);
  document.getElementById("kpi-counts").textContent = `${ds.survived_count} survived / ${ds.died_count} died`;

  const bySex = Object.fromEntries(summary.survival_by_sex.map((item) => [item.label.toLowerCase(), item.survival_rate]));
  document.getElementById("kpi-sex").textContent = `${Math.round((bySex.female || 0) * 100)}% / ${Math.round((bySex.male || 0) * 100)}%`;

  const byClass = Object.fromEntries(summary.survival_by_class.map((item) => [item.pclass, item.survival_rate]));
  document.getElementById("kpi-class").textContent = `${Math.round((byClass[1] || 0) * 100)}% / ${Math.round((byClass[3] || 0) * 100)}%`;

  const tbody = document.querySelector("#model-table tbody");
  tbody.innerHTML = "";
  summary.classification_models.forEach((row) => {
    const tr = document.createElement("tr");
    if (row.selected) tr.className = "selected-row";

    const nameCell = document.createElement("td");
    nameCell.textContent = row.model;
    if (row.selected) {
      const badge = document.createElement("span");
      badge.className = "badge-selected";
      badge.textContent = "Selected";
      nameCell.appendChild(badge);
    }

    const cells = [
      row.cv_roc_auc.toFixed(3),
      row.test_roc_auc.toFixed(3),
      row.test_accuracy.toFixed(3),
      row.test_f1.toFixed(3),
    ];
    tr.appendChild(nameCell);
    cells.forEach((val) => {
      const td = document.createElement("td");
      td.textContent = val;
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });

  const regBody = document.querySelector("#regression-table tbody");
  regBody.innerHTML = "";
  summary.regression_models.forEach((row) => {
    const tr = document.createElement("tr");
    [row.model, row.mae.toFixed(2), row.r2.toFixed(3)].forEach((val) => {
      const td = document.createElement("td");
      td.textContent = val;
      tr.appendChild(td);
    });
    regBody.appendChild(tr);
  });
}

function populateSelect(selectId, items, getValue, getLabel, defaultIndex = 0) {
  const select = document.getElementById(selectId);
  select.innerHTML = "";
  items.forEach((item, idx) => {
    const opt = document.createElement("option");
    opt.value = getValue(item);
    opt.textContent = getLabel(item);
    if (idx === defaultIndex) opt.selected = true;
    select.appendChild(opt);
  });
}

function initPredictor(data) {
  predictionData = data;
  const opts = data.options;

  populateSelect("input-age", opts.age_group, (i) => i.id, (i) => i.label, 1);
  populateSelect("input-family", opts.family, (i) => i.id, (i) => i.label, 0);
  populateSelect("input-fare", opts.fare_tier, (i) => i.id, (i) => i.label, 0);
  populateSelect("input-embarked", opts.embarked, (i) => i.code, (i) => i.label, 0);

  runPrediction();
}

function updateGauge(prob) {
  const arc = document.getElementById("gauge-arc");
  const pctEl = document.getElementById("result-pct");
  const badge = document.getElementById("result-badge");
  const title = document.getElementById("result-title");
  const explanation = document.getElementById("result-explanation");

  let color = "#dc2626";
  let label = "Lower chance";
  let note = "Based on historical Titanic patterns, passengers with this profile survived less often.";

  if (prob >= 0.7) {
    color = "#0d9488";
    label = "Higher chance";
    note = "Based on historical Titanic patterns, passengers with this profile survived more often than not.";
  } else if (prob >= 0.45) {
    color = "#d97706";
    label = "Uncertain / mixed";
    note = "The saved XGBoost model is fairly split on this profile.";
  }

  arc.style.stroke = color;
  arc.style.transition = "stroke-dashoffset 0.55s ease";
  arc.style.strokeDashoffset = (CIRCUMFERENCE * (1 - prob)).toFixed(2);
  pctEl.style.color = color;
  pctEl.textContent = `${Math.round(prob * 100)}%`;

  badge.textContent = label;
  badge.style.color = color;
  badge.style.background = `${color}1a`;
  title.textContent = `Estimated survival probability: ${(prob * 100).toFixed(1)}%`;
  explanation.textContent = note;
}

function runPrediction() {
  const errorEl = document.getElementById("form-error");
  errorEl.classList.add("hidden");

  if (!predictionData) {
    errorEl.textContent = "Prediction table is still loading or unavailable.";
    errorEl.classList.remove("hidden");
    return;
  }

  const pclass = document.getElementById("input-pclass").value;
  const sex = document.getElementById("input-sex").value;
  const embarked = document.getElementById("input-embarked").value;
  const ageGroup = document.getElementById("input-age").value;
  const familyId = document.getElementById("input-family").value;
  const fareId = document.getElementById("input-fare").value;

  const key = `${pclass}|${sex}|${embarked}|${ageGroup}|${familyId}|${fareId}`;
  const prob = predictionData.predictions[key];

  if (typeof prob !== "number") {
    errorEl.textContent = "No precomputed model prediction found for that combination.";
    errorEl.classList.remove("hidden");
    return;
  }

  updateGauge(prob);

  const ageObj = predictionData.options.age_group.find((a) => a.id === ageGroup);
  const famObj = predictionData.options.family.find((f) => f.id === familyId);
  const fareObj = predictionData.options.fare_tier.find((f) => f.id === fareId);
  const familySize = famObj.sibsp + famObj.parch + 1;
  const farePerPerson = (fareObj.fare / familySize).toFixed(2);

  const pills = document.getElementById("engineered-summary");
  pills.innerHTML = "";
  [
    `family_size: ${familySize}`,
    `is_alone: ${familySize === 1 ? 1 : 0}`,
    `is_child: ${ageObj.age < 16 ? 1 : 0}`,
    `fare_per_person: £${farePerPerson}`,
  ].forEach((text) => {
    const span = document.createElement("span");
    span.textContent = text;
    pills.appendChild(span);
  });
}

async function loadData() {
  try {
    const [summaryRes, predRes] = await Promise.all([
      fetch("data/summary.json"),
      fetch("data/predictions.json"),
    ]);

    if (!summaryRes.ok || !predRes.ok) {
      throw new Error("Could not load JSON data files from web/data/.");
    }

    const [summary, predictions] = await Promise.all([
      summaryRes.json(),
      predRes.json(),
    ]);

    renderOverview(summary);
    initPredictor(predictions);
  } catch (err) {
    showBanner(
      "Could not load project summary data. Make sure you are serving the web/ folder over HTTP (e.g. Vercel or python -m http.server)."
    );
    console.error(err);
  }
}

document.getElementById("predict-form").addEventListener("submit", (event) => {
  event.preventDefault();
  runPrediction();
});

loadData();
