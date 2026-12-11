import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import vm from "node:vm";

class FakeElement {
  constructor(tagName = "div") {
    this.tagName = tagName.toLowerCase();
    this.children = [];
    this.attributes = {};
    this.dataset = {};
    this.style = {};
    this.listeners = {};
    this.className = "";
    this.value = "";
    this.hidden = false;
    this.type = "";
    this._text = null;
    this.classList = {
      add: (...names) => { this.className = [...new Set([...this.className.split(/\s+/).filter(Boolean), ...names])].join(" "); },
      remove: (...names) => { this.className = this.className.split(/\s+/).filter((name) => name && !names.includes(name)).join(" "); },
      contains: (name) => this.className.split(/\s+/).includes(name)
    };
  }

  set textContent(value) {
    this._text = String(value);
    this.children = [];
  }

  get textContent() {
    return this._text === null ? this.children.map((child) => child.textContent).join("") : this._text;
  }

  append(...nodes) {
    for (const node of nodes) {
      if (node === null || node === undefined) continue;
      if (typeof node === "string") this.children.push(new FakeElement("text").withText(node));
      else this.children.push(node);
    }
    this._text = null;
  }

  withText(value) { this.textContent = value; return this; }
  replaceChildren(...nodes) { this.children = []; this._text = null; this.append(...nodes); }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return this.attributes[name] ?? null; }
  addEventListener(name, callback) { this.listeners[name] = callback; }
  dispatch(name) { this.listeners[name]?.({ currentTarget: this, target: this }); }
  focus() {}
  scrollIntoView() {}

  matches(selector) {
    if (selector.startsWith(".")) return this.classList.contains(selector.slice(1));
    return this.tagName === selector.toLowerCase();
  }

  querySelectorAll(selector) {
    const found = [];
    const visit = (node) => {
      for (const child of node.children) {
        if (child.matches(selector)) found.push(child);
        visit(child);
      }
    };
    visit(this);
    return found;
  }

  querySelector(selector) { return this.querySelectorAll(selector)[0] ?? null; }
}

const html = await readFile(new URL("./index.html", import.meta.url), "utf8");
const exampleFile = JSON.parse(await readFile(new URL("./training_graph_examples.json", import.meta.url), "utf8"));
const example = exampleFile.examples[0];
const ids = [
  "statusDot", "statusText", "exampleSelect", "exampleNote", "evidenceInput", "evidenceNote",
  "analyzeButton", "clearButton", "modeSelect", "evidenceLedger", "requestId", "resultMessage",
  "loadingLine", "resultEmpty", "modelResults", "graphSection", "graphSummary", "graphContent",
  "benchmarkSection", "benchmarkNote", "benchmarkHead", "benchmarkBody"
];
const elementsById = new Map(ids.map((id) => [id, new FakeElement()]));
const document = {
  getElementById: (id) => elementsById.get(id) ?? new FakeElement(),
  createElement: (tag) => new FakeElement(tag),
  createElementNS: (_namespace, tag) => new FakeElement(tag)
};
const testHooks = {};
const window = { __BABEL_DEMO_TEST__: testHooks };
const context = {
  document,
  window,
  Option: class extends FakeElement { constructor(label, value) { super("option"); this.textContent = label; this.value = value; } },
  fetch: async () => { throw new Error("offline test stub"); },
  console,
  Promise,
  Set,
  Array,
  Object,
  Number,
  Math,
  String,
  Error
};
const script = html.match(/<script>([\s\S]*?)<\/script>/)?.[1];
assert.ok(script, "demo's inline application script exists");
vm.runInNewContext(script, context, { filename: "demo/index.html" });
await new Promise((resolve) => setTimeout(resolve, 0));

const rows = testHooks.evidenceToRows(example.evidence);
assert.ok(rows.length > 40, "native multiline evidence becomes separate ledger rows");
for (const prefix of ["PI", "IN", "PH", "AL", "SC", "DV", "CX"]) {
  assert.ok(rows.some((row) => row.id.startsWith(prefix)), `native ${prefix} indicator lines are recognized`);
}
assert.ok(rows.every((row) => !row.id.startsWith("Evidence")), "native packet does not collapse into an Evidence row");
const sc5 = rows.find((row) => row.id === "SC5");
assert.match(sc5.text, /^SC5 Clone family:.*n_sites_sharing_bundle=\d+/, "indicator row retains its complete native text");

const structured = testHooks.evidenceToRows({ id: "custom-record", text: "A structured evidence value." });
assert.deepEqual(JSON.parse(JSON.stringify(structured)), [{ id: "custom-record", text: "A structured evidence value." }], "structured evidence fallback remains supported");
const nested = testHooks.evidenceToRows({ packet: { indicator: { id: "custom-2", description: "Nested structured evidence." } } });
assert.deepEqual(JSON.parse(JSON.stringify(nested)), [{ id: "custom-2", text: "Nested structured evidence." }], "nested structured evidence fallback remains supported");

testHooks.state.selectedExample = example;
testHooks.renderLedger();
const assessment = {
  decision: "go",
  prompt_injection: { status: "negative", p_low: 0.02, p_high: 0.12, indicators: [] },
  influence_network: { status: "not_assessed", p_low: null, p_high: null, indicators: [] },
  phishing: { status: "assessed", p_low: 0.2, p_high: 0.4, indicators: [] },
  action_lure: { status: "assessed", p_low: 0.1, p_high: 0.3, indicators: [] },
  scam_commerce: { status: "assessed", p_low: 0.7, p_high: 0.9, indicators: ["SC5"] }
};
const model = testHooks.renderModel("tuned", {
  model: "local test fixture",
  assessment,
  policy_decision: "no_go",
  raw_text: "raw model answer fixture",
  metrics: { latency_ms: 123 }
});
elementsById.get("modelResults").append(model);
assert.equal(model.querySelectorAll(".vector-row").length, 5, "all five risk vectors render");
assert.ok(model.textContent.includes("Negative"), "negative remains distinct");
assert.ok(model.textContent.includes("Not assessed"), "unknown remains distinct from negative");
assert.ok(model.textContent.includes("Raw model answer"), "raw decision label is explicit");
assert.ok(model.textContent.includes("Policy decision"), "separate policy decision is explicit");
assert.ok(model.textContent.includes("differs from the raw model answer"), "disagreement is flagged without replacing the raw answer");
assert.ok(model.textContent.includes("raw model answer fixture"), "raw response remains available");
assert.ok(model.textContent.includes("Service time 123 ms"), "live latency is labeled as service time");
const citation = model.querySelectorAll(".citation").find((button) => button.textContent === "SC5");
assert.ok(citation, "assessment citation button exists");
citation.dispatch("click");
const citedRows = elementsById.get("evidenceLedger").querySelectorAll(".ledger-row").filter((row) => row.classList.contains("cited"));
assert.ok(citedRows.length > 0, "citation targets ledger rows");
assert.ok(citedRows.every((row) => row.dataset.evidenceId === "SC5"), "citation highlights only exact native indicator rows");

testHooks.renderGraph(example.graph, example.description);
assert.equal(elementsById.get("graphSection").hidden, false, "source-derived graph is visible");
assert.equal(elementsById.get("graphContent").querySelectorAll("line").length, example.graph.edges.length, "SVG draws only the recorded edges");
assert.equal(elementsById.get("graphContent").querySelectorAll(".graph-trace").length, example.graph.edges.length, "each edge exposes its evidence trace");
assert.ok(elementsById.get("graphContent").textContent.includes("not proof of malicious coordination"), "graph caveat is visible in the UI");
assert.ok(elementsById.get("graphContent").textContent.includes("Bundle fingerprint"), "graph uses source-derived node labels in its text alternative");
elementsById.get("graphContent").querySelectorAll(".graph-trace")[0].dispatch("click");
assert.ok(elementsById.get("evidenceLedger").querySelectorAll(".ledger-row").some((row) => row.dataset.evidenceId === "SC5" && row.classList.contains("cited")), "graph edge trace jumps to its cited evidence row");

console.log(`demo UI checks passed: ${rows.length} native rows, ${example.graph.nodes.length} graph nodes, ${example.graph.edges.length} observed edges`);
