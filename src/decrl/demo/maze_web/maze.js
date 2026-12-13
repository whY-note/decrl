"use strict";

const $ = (id) => document.getElementById(id);
const directionButtons = [...$("directions").querySelectorAll("button")];
const directions = { north: "北", east: "东", south: "南", west: "西" };
const keys = { ArrowUp: "north", ArrowRight: "east", ArrowDown: "south", ArrowLeft: "west" };
const directionStatus = { untried: "可尝试", blocked: "已受阻", open: "已走通" };
const outcomes = { in_progress: "进行中", success: "已到达终点", budget_exhausted: "尝试次数耗尽" };
const sources = { manual: "手动", model: "模型", verified_edge_reposition: "规则回退" };
const scoreLevels = ["closer", "not_closer", "collision"];
const percent = new Intl.NumberFormat("zh-CN", { style: "percent", maximumFractionDigits: 1 });
const rewardFormat = new Intl.NumberFormat("zh-CN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

let state = null;
let pending = false;
let running = false;
let timer = null;

function element(tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

function samePosition(position, row, col) {
  return position[0] === row && position[1] === col;
}

function coordinate(position) {
  return `(${position.join(", ")})`;
}

function markEndpoints(cell, marks, row, col) {
  if (samePosition(state.start, row, col)) {
    cell.classList.add("start");
    marks.push("起点");
  }
  if (samePosition(state.goal, row, col)) {
    cell.classList.add("goal");
    marks.push("终点");
  }
}

function renderBoards() {
  const visited = new Set(state.history.map(({ next_position }) => next_position.join(",")));
  const radius = Math.floor(state.local_map.length / 2);
  const [agentRow, agentCol] = state.position;
  const full = document.createDocumentFragment();
  const local = document.createDocumentFragment();

  state.board.forEach((line, row) => {
    [...line].forEach((tile, col) => {
      const cell = element("span", "", "cell");
      const marks = [tile === "#" ? "墙" : "通路"];
      if (tile === "#") {
        cell.classList.add("wall");
      }
      if (Math.abs(row - agentRow) <= radius && Math.abs(col - agentCol) <= radius) {
        cell.classList.add("in-view");
      }
      if (visited.has(`${row},${col}`)) {
        cell.classList.add("visited");
        marks.push("轨迹");
      }
      markEndpoints(cell, marks, row, col);
      if (samePosition(state.position, row, col)) {
        cell.classList.add("agent");
        marks.push("当前位置");
      }
      cell.title = `${coordinate([row, col])} ${marks.join("、")}`;
      full.append(cell);
    });
  });

  const tileNames = { "#": "墙", ".": "通路", A: "角色", X: "越界" };
  const tileStyles = { "#": "wall", A: "agent" };
  const localLabels = state.local_map.map((line, row) =>
    [...line].map((tile, col) => {
      if (tile === "X") {
        // Keep the slot so the agent stays centered in the 5×5 view.
        local.append(element("span"));
        return tileNames[tile];
      }
      const cell = element("span", "", "cell");
      const marks = [tileNames[tile]];
      if (tileStyles[tile]) {
        cell.classList.add(tileStyles[tile]);
      }
      const mapRow = agentRow + row - radius;
      const mapCol = agentCol + col - radius;
      cell.classList.toggle("edge-north", mapRow === 0);
      cell.classList.toggle("edge-east", mapCol === state.board[mapRow].length - 1);
      cell.classList.toggle("edge-south", mapRow === state.board.length - 1);
      cell.classList.toggle("edge-west", mapCol === 0);
      markEndpoints(cell, marks, mapRow, mapCol);
      cell.title = marks.join("、");
      local.append(cell);
      return cell.title;
    }).join("、"),
  );
  $("full-board").replaceChildren(full);
  $("local-board").replaceChildren(local);
  $("full-board").setAttribute("aria-label", `全局迷宫，当前位置 ${coordinate(state.position)}，终点 ${coordinate(state.goal)}`);
  $("local-board").setAttribute("aria-label", `5 × 5 局部视野。由北向南各行：${localLabels.join("；")}`);
}

function renderDecision() {
  const { decision, forced_action, model_name, model_note, outcome, suggestion } = state;
  $("checkpoint").hidden = !model_name;
  $("checkpoint").textContent = model_name || "";
  $("prediction").hidden = !decision;
  $("model-note").hidden = Boolean(decision);
  if (!decision) {
    let note = model_note || "模型暂不可用。";
    if (forced_action) {
      note = `下一步由环境规则执行，向${directions[forced_action]}回退。`;
    } else if (outcome !== "in_progress") {
      note = "本局已结束。";
    }
    $("model-note").textContent = note;
  }
  $("state-text").parentElement.hidden = state.candidates.length === 0;
  $("state-text").textContent = state.state_text;
  if (!decision) {
    return;
  }

  $("success-probability").textContent = percent.format(decision.noul);
  const choiceRows = [];
  const scoreRows = [];
  for (const { id } of state.candidates) {
    const label = element("span", directions[id]);
    const item = element("li");
    if (id === suggestion) {
      item.classList.add("suggested");
      label.append(element("small", " 推荐"));
    }
    const bar = element("progress");
    bar.max = 1;
    bar.value = decision.choice[id];
    bar.setAttribute("aria-label", `向${directions[id]}动作概率`);
    item.append(label, bar, element("strong", percent.format(bar.value)));
    choiceRows.push(item);

    const row = element("tr");
    const direction = element("th", directions[id]);
    direction.scope = "row";
    row.append(direction);
    const scores = scoreLevels.map((level) => decision.score[id][level]);
    const best = Math.max(...scores);
    for (const probability of scores) {
      row.append(element("td", percent.format(probability), probability === best ? "most-likely" : ""));
    }
    scoreRows.push(row);
  }
  $("choice").replaceChildren(...choiceRows);
  $("score").replaceChildren(...scoreRows);
}

function renderHistory() {
  const rows = [];
  for (const event of [...state.history].reverse()) {
    let result = "移动";
    if (event.collision) {
      result = event.collision_reason === "outside" ? "越界" : "撞墙";
    } else if (event.success) {
      result = "到达终点";
    }
    const position = event.collision
      ? coordinate(event.position)
      : `${coordinate(event.position)} → ${coordinate(event.next_position)}`;
    const row = element("tr");
    const step = element("th", event.step);
    step.scope = "row";
    row.append(
      step,
      element("td", directions[event.action]),
      element("td", sources[event.actor]),
      element("td", result, event.collision ? "collision" : event.success ? "reached" : ""),
      element("td", position),
      element("td", rewardFormat.format(event.reward)),
      element("td", state.max_steps - event.step),
    );
    rows.push(row);
  }
  $("history").replaceChildren(...rows);
  $("history-wrap").hidden = rows.length === 0;
  $("empty-history").hidden = rows.length > 0;
}

function canAutoRun() {
  return state?.outcome === "in_progress" && Boolean(state.suggestion || (state.model_name && state.forced_action));
}

function renderControls() {
  const live = state?.outcome === "in_progress";
  const available = new Set(state?.candidates.map(({ id }) => id));
  const loading = pending && !state;
  $("seed").disabled = loading;
  $("difficulty").disabled = loading;
  $("start-button").disabled = pending;
  $("restart-button").disabled = pending || !state;
  for (const button of directionButtons) {
    const id = button.dataset.action;
    const candidate = available.has(id);
    button.dataset.candidate = candidate;
    button.disabled = pending || running || !live || !candidate;
    const memory = state?.direction_memory[id];
    let label = directionStatus[memory] || "";
    if (state?.forced_action === id) {
      label = "规则回退";
    } else if (memory === "untried" && !candidate) {
      label = "未尝试";
    }
    button.querySelector("small").textContent = label;
  }
  $("step-button").textContent = state?.forced_action ? "回退一步" : "模型走一步";
  $("step-button").disabled = pending || running || !live || !(state.suggestion || state.forced_action);
  $("run-button").textContent = running ? "暂停" : "自动运行";
  $("run-button").disabled = !running && (pending || !canAutoRun());
  $("control-note").textContent = state?.forced_action
    ? `需向${directions[state.forced_action]}回退，消耗一次尝试。`
    : "";
}

function render() {
  $("outcome").dataset.outcome = state.outcome;
  $("outcome").textContent = outcomes[state.outcome];
  $("position").textContent = coordinate(state.position);
  $("goal").textContent = coordinate(state.goal);
  $("used").textContent = `${state.used_steps} / ${state.max_steps}`;
  $("remaining").textContent = state.remaining_steps;
  $("collisions").textContent = state.collisions;
  $("reward").textContent = rewardFormat.format(state.total_reward);
  renderBoards();
  renderDecision();
  renderHistory();
  renderControls();
}

async function request(path, payload) {
  const response = await fetch(path, payload === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(data.error);
    error.status = response.status;
    throw error;
  }
  return data;
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

function pause() {
  running = false;
  clearTimeout(timer);
  timer = null;
  renderControls();
}

async function change(path, payload) {
  if (pending) {
    return;
  }
  pending = true;
  showError("");
  renderControls();
  try {
    state = await request(path, payload);
    if (path === "/api/state") {
      $("seed").value = state.seed;
      $("difficulty").value = state.difficulty;
    }
    render();
  } catch (error) {
    pause();
    if (error.status === 409) {
      try {
        state = await request("/api/state");
        render();
      } catch (refreshError) {
        showError(`刷新回合失败。${refreshError.message}`);
        return;
      }
    }
    showError(error.message);
  } finally {
    pending = false;
    if (running && canAutoRun()) {
      timer = setTimeout(advance, 450);
      renderControls();
    } else {
      pause();
    }
  }
}

function step(mode, action) {
  return change("/api/step", { revision: state.revision, mode, action });
}

function advance() {
  return step(state.forced_action ? "forced" : "model");
}

function startRound() {
  const seed = $("seed").valueAsNumber;
  if (!Number.isSafeInteger(seed)) {
    showError("请输入有效的整数地图种子。");
    return;
  }
  pause();
  return change("/api/reset", { seed, difficulty: $("difficulty").value });
}

for (const button of directionButtons) {
  button.addEventListener("click", () => step("manual", button.dataset.action));
}

document.addEventListener("keydown", (event) => {
  if (event.target.matches("input, textarea, select, [contenteditable]") || event.repeat) {
    return;
  }
  const button = directionButtons.find(({ dataset }) => dataset.action === keys[event.key]);
  if (button && !button.disabled) {
    event.preventDefault();
    button.click();
  }
});

$("show-full").addEventListener("change", (event) => {
  $("full-view").hidden = !event.target.checked;
});
$("step-button").addEventListener("click", advance);
$("run-button").addEventListener("click", () => {
  if (running) {
    pause();
  } else if (canAutoRun()) {
    running = true;
    advance();
  }
});
$("seed-form").addEventListener("submit", (event) => {
  event.preventDefault();
  startRound();
});
$("restart-button").addEventListener("click", () => {
  pause();
  change("/api/reset", { seed: state.seed, difficulty: state.difficulty });
});

change("/api/state").then(() => {
  if (!state) {
    $("outcome").textContent = "连接失败";
    $("model-note").textContent = "尚未连接到演示服务。";
  }
});
