// The file works offline. Only the payment form ever calls the service.
const byId = (id) => document.getElementById(id);
const report = JSON.parse(byId("report-data").textContent);
const { days, test, meta, queue_audit: audit } = report;
const number = (n) => n.toLocaleString("ru-RU");
const decimal = (n, places = 3) => n.toFixed(places).replace(".", ",");
const percent = (n, places = 1) => decimal(n * 100, places) + "%";
const date = (day) =>
  new Date(Date.UTC(2018, 3, day)).toLocaleDateString("ru-RU", {
    day: "numeric",
    month: "long",
    timeZone: "UTC",
  });
const positives = days.reduce((sum, d) => sum + d.clients, 0);
const totalHits = (k) => days.reduce((sum, d) => sum + d.hits[k - 1], 0);

function buttons(container, select, initial = 0) {
  const options = [...container.children];
  options.forEach((button, index) => {
    button.onclick = () => {
      for (const option of options) {
        option.classList.toggle("active", option === button);
        option.setAttribute("aria-pressed", String(option === button));
      }
      select(index, button);
    };
  });
  options[initial].click();
}

function stat(label, value) {
  return `<div><div class="label">${label}</div><div class="strong teal">${value}</div></div>`;
}

function track(label, fraction, value, color = "#017968") {
  const width = Math.min(100, Math.max(0, 100 * fraction));
  return `<div class="row"><span>${label}</span><b>${value}</b></div>
          <div class="track"><div style="width:${width}%;background:${color}"></div></div>`;
}

function setupQueue() {
  const peak = Math.max(...days.map((d) => d.clients));
  let selected = days.findIndex((d) => d.clients === peak);
  const bars = days.map((day, index) => {
    const button = document.createElement("button");
    button.innerHTML = `<i style="height:${(100 * day.clients) / peak}%"><b></b></i>`;
    button.onclick = () => {
      selected = index;
      render();
    };
    byId("bars").append(button);
    return button;
  });

  function render() {
    const k = byId("capacity").valueAsNumber;
    const hits = totalHits(k);
    byId("k").textContent = k;
    byId("prec").textContent = percent(hits / (days.length * k));
    byId("rec").textContent = percent(hits / positives);
    byId("result").innerHTML =
      `Найдено <b class="lime">${number(hits)} из ${number(positives)}</b>
      случаев за ${number(days.length * k)} проверок. В разные дни один клиент может попасть в очередь повторно.`;
    days.forEach((day, i) => {
      const found = day.hits[k - 1];
      const bar = bars[i];
      bar.classList.toggle("chosen", i === selected);
      bar.title = `${date(day.day)} · ${found} из ${day.clients}`;
      bar.setAttribute("aria-label", bar.title);
      bar.setAttribute("aria-pressed", String(i === selected));
      bar.querySelector("b").style.height = percent(found / Math.max(1, day.clients)).replace(
        ",",
        ".",
      );
    });
    const day = days[selected];
    const found = day.hits[k - 1];
    byId("day").innerHTML =
      `<b>${date(day.day)}</b> &nbsp; В очереди ${found} из ${day.clients} клиентов с фродом.
       Вне очереди осталось ${day.clients - found}.`;

    // Above 200 the stored curves end before k + 50. Show the previous 50 places instead.
    const start = k <= 200 ? k : k - 50;
    const end = start + 50;
    const extra = totalHits(end) - totalHits(start);
    const slots = 50 * days.length;
    byId("marginal-title").textContent =
      `Что дают места с ${start + 1}-го по ${end}-е каждый день?`;
    byId("comparison").innerHTML =
      stat("Дополнительных проверок", number(slots)) +
      stat("Найдено ещё случаев", number(extra)) +
      stat("Доля фрода на этих местах", percent(extra / slots));
  }
  byId("capacity").oninput = render;
  render();
}

function renderExperiments() {
  const names = {
    amount: "По сумме",
    linear: "Логистическая регрессия",
    clock: "Сумма и время",
    no_terminal: "Без агрегатов терминала",
    no_edges: "Без связей",
    history_6: "История · глубина 6",
    history_8: "История · глубина 8",
    weighted: "Вес фрода ×8",
  };
  byId("experiments").innerHTML = report.experiments
    .map(
      (row) =>
        `<tr class="${row.name === meta.selected ? "winner" : ""}">
      <td>${names[row.name]}</td><td>${row.features}</td><td>${decimal(row.ap)}</td>
      <td>${decimal(row.auc)}</td><td>${percent(row.card100.precision)}</td></tr>`,
    )
    .join("");
  byId("ap").textContent = decimal(test.champion.ap);
  byId("ci").textContent =
    `Average Precision · 95% интервал ${test.ap_ci95.map((v) => decimal(v)).join(" — ")}. Бутстрэп по дням.`;
  byId("models").innerHTML = [
    ["Сумма", test.amount],
    ["Логистическая регрессия", test.linear],
    ["CatBoost", test.champion],
  ]
    .map(([name, model]) => track(name, model.ap, decimal(model.ap)))
    .join("");
  const reduced = report.experiments.find((r) => r.name === "no_terminal");
  byId("ablation").textContent =
    `Без шести признаков терминала AP на валидации ниже на ${decimal(meta.validation_ap - reduced.ap)}. В эту группу входят объём платежей и подтверждённый фрод.`;
  byId("paired").innerHTML =
    stat("Обе модели", number(audit.both_found)) +
    stat("Только CatBoost", number(audit.trees_only)) +
    stat("Только логистическая регрессия", number(audit.linear_only));
  byId("pairNote").textContent =
    `Разница за весь период — ${audit.net} случаев в пользу CatBoost. Дней с преимуществом CatBoost — ${audit.days_won} из ${days.length}.`;
}

function showCase(item) {
  const { features, score, shap, scenario } = item;
  const review = score >= meta.threshold;
  const rows = [
    ["Сумма", decimal(features.amount, 2)],
    ["Средняя за 14 дней", decimal(features.mean14, 2)],
    ["Платежей клиента", features.n14d],
    ["Фрод на терминале", `${features.bad} из ${features.known}`],
  ];
  byId("case").innerHTML =
    `<div class="rule"></div><small>РИСК · ПОРОГ ${percent(meta.threshold, 3)}</small>
    <div class="big ${review ? "orange" : "teal"}">${percent(score, 3)}</div>
    <b>${review ? "На проверку" : "Пропустить"} · ${scenario ? "фрод" : "обычный платёж"}</b>
    <div class="rule"></div>${rows.map(([name, value]) => `<div class="row"><span>${name}</span><b>${value}</b></div>`).join("")}`;
  const terms = Object.entries(shap)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, 7);
  const [main, largest] = terms[0];
  byId("shap").innerHTML = terms
    .map(([name, value]) => {
      const side = value > 0 ? "left:50%;background:#dd6035" : "right:50%;background:#017968";
      const width = Math.abs(value / largest) * 49;
      return `<div class="contribution"><span>${name}</span>
      <div class="axis"><div style="${side};width:${width}%"></div></div>
      <span class="right">${value > 0 ? "+" : ""}${decimal(value, 2)}</span></div>`;
    })
    .join("");
  const termsRU = {
    bad_rate: "Сглаженная доля фрода на терминале",
    bad: "Подтверждённые случаи на терминале",
    ratio: "Сумма, делённая на среднее плюс один",
    sd14: "Разброс платежей клиента за 14 дней",
    mean14: "Средний платёж клиента",
    visits14: "Число платежей на терминале за 14 дней",
    z_amount: "Отклонение от обычной суммы",
  };
  byId("why").textContent =
    `${termsRU[main] || main} = ${decimal(features[main])}. Этот признак сильнее остальных ${largest > 0 ? "повысил" : "снизил"} оценку. Показаны 7 из ${meta.features.length} вкладов.`;
}

function chooseCase(_, button) {
  const cases = report.cases.filter((c) => c.kind === button.dataset.t);
  const select = byId("cases");
  select.replaceChildren(...cases.map((c) => new Option(`№ ${c.tx} · ${date(c.day)}`)));
  select.onchange = () => showCase(cases[select.selectedIndex]);
  select.onchange();
}

function renderShift(index) {
  const sample = index ? report.drift.shock : report.drift.observed;
  byId("psi").innerHTML = Object.entries(sample.psi)
    .map(([field, value]) =>
      track(field, value / 1.6, decimal(value, 5), value > 0.2 ? "#dd6035" : "#017968"),
    )
    .join("");
  const advice = sample.alert
    ? "Проверьте валюту и единицы суммы до переобучения."
    : "Все показатели PSI ниже порога.";
  byId("alert").innerHTML =
    `<b>${percent(sample.review_share)} операций на проверку.</b> ${advice}`;
}

function renderMature() {
  const day = byId("asof").valueAsNumber;
  const observed = days.filter((row) => row.available <= day);
  const sum = (key) => observed.reduce((n, row) => n + row[key], 0);
  const metrics = observed.length
    ? `
    <div class="values">${stat("Precision", percent(sum("tp") / sum("reviews")))}
    ${stat("Recall", percent(sum("tp") / sum("fraud")))}</div>
    <p>Ложные тревоги · ${number(sum("fp"))}<br>Пропуски · ${number(sum("fn"))}
    <br>Средний дневной AP · ${decimal(sum("ap") / observed.length)}</p>`
    : '<p class="note">За эти дни подтверждения ещё не поступили.</p>';
  byId("mature").innerHTML = `<div class="rule"></div><b>На конец дня · ${date(day)}</b>
    <div class="big teal">${observed.length} / ${days.length}</div><p>дней с полной разметкой</p>${metrics}`;
}

function renderLoad() {
  const panel = byId("load");
  if (!report.load) {
    panel.hidden = true;
    return;
  }
  const rows = report.load.runs.map(
    (run) => `<div><b>${decimal(run.rps, 2)} запросов/с · p95 ${decimal(run.p95, 2)} мс</b>
    <p>Цель ${run.target} в секунду · ${number(run.n)} запросов · ошибок ${run.errors}</p></div>`,
  );
  panel.innerHTML = `<h2>Локальный HTTP-тест · ${report.load.db}</h2><div class="split sub">${rows.join("")}</div>`;
}

function setupDelays() {
  const options = [...new Set(audit.delays.map((row) => row.delay))];
  const panel = byId("delays");
  panel.innerHTML = options.map((delay) => `<button>${delay}</button>`).join("");
  buttons(
    panel,
    (index) => {
      const lag = options[index];
      const rows = audit.delays.filter((row) => row.delay === lag);
      const fixed = rows.find((row) => row.lookback === 14);
      const extended = rows.find((row) => row.lookback === lag + 7);
      const diff = extended.hits - fixed.hits;
      const variants = [
        ["CatBoost · история 14 дней", fixed.hits, "#087864"],
        ["Логистическая регрессия · 14 дней", fixed.linear_hits, "#647c7b"],
        ["CatBoost · 7 дней с метками", extended.hits, "#bf5a33"],
      ];
      byId("delayBars").innerHTML = variants
        .map(([label, count, color]) =>
          track(label, count / positives, `${number(count)} из ${number(positives)}`, color),
        )
        .join("");
      byId("delayReading").textContent =
        `При окне 14 дней CatBoost находит ${percent(fixed.recall)} случаев.
      Число платежей, для которых уже известен хотя бы один случай фрода на терминале, — ${number(fixed.with_signal)}.`;
      byId("delayLoss").textContent = fixed.hits - test.champion.card100.hits;
      byId("delayDetail").textContent =
        lag === 7
          ? "Оба окна совпадают. Выберите 10 дней, чтобы проверить, удастся ли восполнить пропуски старыми данными."
          : `Для семи дней с метками нужны события за последние ${extended.lookback} дней. Модель находит ${number(extended.hits)} случаев. Это на ${Math.abs(diff)} ${diff < 0 ? "меньше" : "больше"}, чем при окне 14 дней.`;
    },
    options.indexOf(10),
  );
}

// A static preview should never send requests to its hosting service.
async function connectLocalApi() {
  const send = byId("send");
  send.disabled = true;
  byId("hint").textContent =
    "Автономный отчёт. Для отправки платежей запустите make serve и откройте http://127.0.0.1:8000/";
  if (!["localhost", "127.0.0.1", "[::1]"].includes(location.hostname)) return;
  try {
    const info = await fetch("/model-info");
    const remote = await info.json();
    if (!info.ok || !remote.model_version) return;
    byId("hint").textContent = `Сервер · ${remote.model_version}. Время запроса в UTC.`;
  } catch {
    return;
  }
  send.disabled = false;
  byId("form").onsubmit = async (event) => {
    event.preventDefault();
    send.disabled = true;
    const body = {
      transaction_id: "demo-" + Date.now(),
      customer_id: byId("cust").valueAsNumber,
      terminal_id: byId("term").valueAsNumber,
      amount: byId("amt").valueAsNumber,
      tx_datetime: new Date().toISOString().split(".")[0] + "Z",
    };
    try {
      const response = await fetch("/v1/score", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      byId("response").textContent = JSON.stringify(await response.json(), null, 2);
    } catch {
      byId("response").textContent = "Сервис недоступен";
    } finally {
      send.disabled = false;
    }
  };
}

buttons(document.querySelector("nav"), (index) => {
  document
    .querySelectorAll("main section")
    .forEach((section, i) => section.classList.toggle("active", index === i));
});
byId("version").textContent = meta.model_version + " / REPLAY";
setupQueue();
renderExperiments();
buttons(byId("types"), chooseCase);
buttons(byId("shift"), renderShift);
byId("asof").oninput = renderMature;
renderMature();
renderLoad();
setupDelays();
connectLocalApi();
