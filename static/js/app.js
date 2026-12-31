import { METRICS_MODULE_INFO } from "./metrics.js";
import { initBenchmarkPanel } from "./benchmark.js";
import { initQloraPanel } from "./qlora.js";
import { initMemoryPanel } from "./memory.js";
import { initExperimentsPanel } from "./experiments.js";

const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));
const tabById = new Map(tabs.map((tab) => [tab.id, tab]));
const sharedState = new Map();
const stateSubscribers = new Map();

function activateTab(tab, { focus = false } = {}) {
  if (!tabs.includes(tab)) {
    return false;
  }
  const panelId = tab.getAttribute("aria-controls");

  for (const currentTab of tabs) {
    const isSelected = currentTab === tab;
    currentTab.setAttribute("aria-selected", String(isSelected));
    currentTab.tabIndex = isSelected ? 0 : -1;
  }

  for (const panel of panels) {
    panel.hidden = panel.id !== panelId;
  }

  if (focus) {
    tab.focus();
  }
  return true;
}

function setSharedState(key, value) {
  if (typeof key !== "string" || key.trim() === "") {
    throw new TypeError("Shared state keys must be non-empty strings.");
  }
  sharedState.set(key, value);
  for (const subscriber of stateSubscribers.get(key) ?? []) {
    subscriber(value);
  }
}

function subscribeToState(key, subscriber) {
  if (typeof subscriber !== "function") {
    throw new TypeError("Shared state subscribers must be functions.");
  }
  const subscribers = stateSubscribers.get(key) ?? new Set();
  subscribers.add(subscriber);
  stateSubscribers.set(key, subscribers);
  if (sharedState.has(key)) {
    subscriber(sharedState.get(key));
  }
  return () => {
    subscribers.delete(subscriber);
    if (subscribers.size === 0) {
      stateSubscribers.delete(key);
    }
  };
}

export const workbenchBridge = Object.freeze({
  getState(key) {
    return sharedState.get(key);
  },
  setState: setSharedState,
  subscribe: subscribeToState,
  navigateTo(tabId, options) {
    const tab = tabById.get(tabId);
    return tab ? activateTab(tab, options) : false;
  },
});

globalThis.qloraEvaluationWorkbench = workbenchBridge;

for (const [index, tab] of tabs.entries()) {
  tab.addEventListener("click", () => activateTab(tab, { focus: true }));
  tab.addEventListener("keydown", (event) => {
    let nextIndex;

    if (event.key === "ArrowRight") {
      nextIndex = (index + 1) % tabs.length;
    } else if (event.key === "ArrowLeft") {
      nextIndex = (index - 1 + tabs.length) % tabs.length;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = tabs.length - 1;
    } else {
      return;
    }

    event.preventDefault();
    activateTab(tabs[nextIndex], { focus: true });
  });
}

const selectedTab = tabs.find((tab) => tab.getAttribute("aria-selected") === "true") ?? tabs[0];
if (selectedTab) {
  activateTab(selectedTab);
}

for (const action of document.querySelectorAll("[data-target-tab]")) {
  action.addEventListener("click", () => {
    workbenchBridge.navigateTo(action.dataset.targetTab, { focus: true });
  });
}

const benchmarkPanel = document.querySelector("#benchmark-panel");
const qloraPanel = document.querySelector("#qlora-panel");
const memoryPanel = document.querySelector("#memory-panel");
const experimentsPanel = document.querySelector("#experiments-panel");

if (benchmarkPanel) {
  initBenchmarkPanel(benchmarkPanel);
}
if (qloraPanel) {
  initQloraPanel(qloraPanel);
}
if (memoryPanel) {
  initMemoryPanel(memoryPanel);
}
if (experimentsPanel) {
  initExperimentsPanel(experimentsPanel);
}

document.documentElement.dataset.metricsModule = METRICS_MODULE_INFO.name;
