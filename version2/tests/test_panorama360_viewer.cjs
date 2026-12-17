const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

// Run the actual event handlers without claiming a browser/WebGL integration test.
const elements = {};
const listeners = new Map();
function element(id) {
  const events = new Map();
  return {
    events, dataset: {}, textContent: "", getContext: () => null,
    addEventListener: (name, callback) => events.set(name, callback),
    setPointerCapture() {},
    async requestFullscreen() {
      document.fullscreenElement = elements[id];
      listeners.get("fullscreenchange")();
    },
  };
}
const document = {
  querySelector: id => elements[id] ??= element(id),
  addEventListener: (name, callback) => listeners.set(name, callback),
  fullscreenElement: null,
  async exitFullscreen() {
    this.fullscreenElement = null;
    listeners.get("fullscreenchange")();
  },
};
class ResizeObserver { observe() {} }
const filename = path.join(__dirname, "../../AI-Panorama-Lab/AI-Panorama-Lab/static/panorama360.js");
let requestedURL;
const fetch = async (url) => { requestedURL = url; return ({ ok: true, json: async () => ({
  status: "rejected", verified_edges: 0, coverage: { pixel: .886879, sphere: .962982 },
}) }); };
const window = { location: { search: "?capture=supplemented" } };
vm.runInNewContext(fs.readFileSync(filename, "utf8"), { document, ResizeObserver, fetch, window, URLSearchParams });

async function test() {
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(requestedURL, "/api/panorama360?capture=supplemented");
  assert.match(elements["#status"].textContent, /88.69%.*96.30%/);
  assert.equal(elements["#status"].dataset.state, "rejected");
  const event = (name, args) => elements["#sphere"].events.get(name)(args);
  event("pointerdown", { pointerId: 1, clientX: 110, clientY: 100 });
  event("pointermove", { pointerId: 1, clientX: 10, clientY: 130 });
  assert.match(elements["#view-state"].textContent, /23.0°.*6.9°/);
  event("lostpointercapture");
  event("wheel", { deltaY: -5000, preventDefault() {} });
  assert.match(elements["#view-state"].textContent, /25.0°/);
  await elements["#full"].onclick();
  assert.equal(document.fullscreenElement, elements["#viewer"]);
  assert.equal(elements["#full"].textContent, "退出全屏");
  await elements["#full"].onclick();
  assert.equal(document.fullscreenElement, null);
  elements["#reset"].onclick();
  assert.match(elements["#view-state"].textContent, /0.0°.*0.0°.*75.0°/);
  console.log("PASS: diagnostic status, drag, wheel, fullscreen callbacks, reset (mock DOM)");
}
test().catch((error) => { console.error(error); process.exitCode = 1; });
