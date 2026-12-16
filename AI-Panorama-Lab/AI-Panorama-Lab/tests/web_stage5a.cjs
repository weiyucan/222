// Run against the local service. PLAYWRIGHT_MODULE may point to an installed copy.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium, webkit, devices } = require(process.env.PLAYWRIGHT_MODULE || "playwright");

const base = process.env.PANORAMA_WEB_URL || "http://127.0.0.1:8765/";
const shots = process.env.PANORAMA_SCREENSHOTS || "results/stage5a/screenshots";
const frames = [1, 2, 3, 4].map((i) => path.resolve("results", "stage3", "inputs", "crop_30_natural_7", `frame_${i}.png`));
const browserErrors = [];

async function ready(page) {
  page.on("pageerror", (error) => browserErrors.push(error.message));
  await page.goto(base);
  await page.waitForFunction(() => document.querySelector("#status").textContent.includes("可以开始"));
  assert.equal(await page.locator("html").getAttribute("lang"), "zh-CN");
}

async function fits(page) {
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth);
  assert.equal(overflow, false, "page must fit inside the viewport");
}

async function status(page, text) {
  await page.waitForFunction((value) => document.querySelector("#status").textContent.includes(value), text, {
    timeout: 90000,
  });
}

async function loaded(page, selector) {
  await page.waitForFunction((value) => {
    const photos = [...document.querySelectorAll(value)];
    return photos.length > 0 && photos.every((image) => image.complete && image.naturalWidth > 0);
  }, selector);
}

async function screenshot(page, name) {
  await page.screenshot({ path: path.join(shots, name), animations: "disabled", fullPage: true });
}

async function desktop(browser) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1040 }, acceptDownloads: true });
  const stages = [];
  await page.addInitScript(() => {
    window.stitchRequests = [];
    const originalFetch = window.fetch;
    window.fetch = (url, options) => {
      if (url === "api/stitch") {
        const form = options.body;
        window.stitchRequests.push({
          scoring: form.get("scoring"), projection: form.get("projection"),
          compare: form.get("compare"),
          files: form.getAll("images").map((file) => [file.name, file.size]),
        });
      }
      return originalFetch(url, options);
    };
  });
  await ready(page);
  await page.evaluate(() => {
    window.observedStatuses = [];
    const node = document.querySelector("#status");
    new MutationObserver(() => window.observedStatuses.push(node.textContent))
      .observe(node, { childList: true });
  });
  assert.equal(await page.locator("#scoringSelect").inputValue(), "improved");
  assert.equal(await page.locator("#projectionSelect").inputValue(), "auto");
  assert.equal(await page.locator("#runButton").isDisabled(), true);
  await fits(page);
  await screenshot(page, "desktop-home.png");

  const filePicker = page.waitForEvent("filechooser");
  await page.locator("#dropZone").click();
  await (await filePicker).setFiles(frames.slice(0, 3));
  await page.waitForFunction(() => document.querySelectorAll(".photo-filename").length === 3);
  assert.deepEqual(await page.locator(".photo-filename").allTextContents(), ["frame_1.png", "frame_2.png", "frame_3.png"]);
  await page.locator(".photo-remove").nth(1).click();
  assert.deepEqual(await page.locator(".photo-filename").allTextContents(), ["frame_1.png", "frame_3.png"]);
  await page.locator("#clearPhotos").click();
  assert.equal(await page.locator(".photo-filename").count(), 0);
  await page.locator("#photosInput").setInputFiles(Array.from({ length: 7 }, (_, i) => ({
    name: `pick_${i}.png`, mimeType: "image/png", buffer: fs.readFileSync(frames[i % 4]),
  })));
  await status(page, "最多选择");
  assert.equal(await page.locator(".photo-filename").count(), 6);
  await page.locator("#clearPhotos").click();
  await page.locator("#photosInput").setInputFiles({ name: "fake.jpg", mimeType: "image/jpeg", buffer: Buffer.from("no image") });
  await status(page, "请选择可用");
  assert.equal(await page.locator(".photo-filename").count(), 0);
  const huge = Buffer.alloc(40 * 1024 * 1024);
  fs.readFileSync(frames[0]).copy(huge);
  await page.locator("#photosInput").setInputFiles({ name: "huge.png", mimeType: "image/png", buffer: huge });
  await status(page, "39 MiB");
  assert.equal(await page.locator(".photo-filename").count(), 0);

  const payload = frames.slice(0, 3).map((file, i) => ({
    name: i === 0 ? "<b>literal</b>.png" : path.basename(file), bytes: fs.readFileSync(file).toString("base64"),
  }));
  await page.evaluate((files) => {
    const drop = new DataTransfer();
    for (const file of files) {
      const bytes = Uint8Array.from(atob(file.bytes), (character) => character.charCodeAt(0));
      drop.items.add(new File([bytes], file.name, { type: "image/png" }));
    }
    document.querySelector("#dropZone").dispatchEvent(new DragEvent("drop", { dataTransfer: drop, bubbles: true }));
  }, payload);
  await page.waitForFunction(() => document.querySelectorAll(".photo-filename").length === 3);
  assert.match(await page.locator(".photo-filename").first().textContent(), /literal/);
  assert.equal(await page.locator(".photo-filename b").count(), 0);
  await page.locator("#projectionSelect").selectOption("planar");
  await page.locator("#runButton").click();
  assert.equal(await page.locator("#runButton").isDisabled(), true);
  assert.equal(await page.locator("#compareButton").isDisabled(), true);
  await page.locator("#runButton").evaluate((el) => el.click());
  await status(page, "拼接完成");
  await loaded(page, "#panoramaImage");
  const firstSubmission = await page.evaluate(() => window.stitchRequests);
  assert.deepEqual(firstSubmission.map(({ scoring, projection }) => [scoring, projection]), [["improved", "planar"]]);
  stages.push(...await page.evaluate(() => window.observedStatuses));
  for (const text of ["正在上传", "正在分析 SIFT", "正在拼接和融合"]) {
    assert(stages.some((entry) => entry.includes(text)), text);
  }
  assert.match(await page.locator("#resultConfig").textContent(), /综合.*平面/);
  assert.match(await page.locator("#mOrder").textContent(), /→/);
  assert.match(await page.locator("#mOrder").getAttribute("title"), /literal/);
  await page.locator("#zoomButton").click();
  assert.equal(await page.locator("#imageDialog").evaluate((el) => el.open), true);
  await page.keyboard.press("Escape");
  const download = page.waitForEvent("download");
  await page.locator("#downloadButton").click();
  assert.equal((await download).suggestedFilename(), "panorama.jpg");
  await page.getByRole("tab", { name: /RANSAC 内点/ }).first().click();
  await loaded(page, "#detailImage");
  await screenshot(page, "desktop-upload-result.png");

  await page.locator("summary").click();
  assert.equal(await page.locator(".advanced dt").count(), 4);
  await page.locator("#compareButton").click();
  await status(page, "生成 2/2");
  await loaded(page, "#comparisonResults img");
  const sent = await page.evaluate(() => window.stitchRequests);
  assert.deepEqual(sent.map(({ compare }) => compare), [null, "1"]);
  assert.deepEqual(sent[0].files, sent[1].files);
  assert.equal(sent[0].projection, sent[1].projection);
  await page.locator("[data-evidence=improved]").click();
  assert.equal(await page.locator("[data-evidence=improved]").getAttribute("aria-pressed"), "true");
  await fits(page);
  await screenshot(page, "desktop-comparison.png");

  const fallbackRoute = "**/api/stitch";
  await page.route(fallbackRoute, async (route) => {
    const response = await route.fetch();
    const messages = (await response.text()).trim().split("\n").map(JSON.parse);
    const final = messages.at(-1);
    assert.equal(final.ok, true);
    // Controlled presentation test only. No screenshot is taken from this response.
    final.metrics.projectionFallbackCode = "homography_failed";
    await route.fulfill({ response, body: messages.map((message) => JSON.stringify(message)).join("\n") + "\n" });
  }, { times: 1 });
  await page.locator("#runButton").click();
  await status(page, "拼接完成");
  assert.equal(await page.locator("#fallbackNotice").isVisible(), true);
  assert.match(await page.locator("#fallbackNotice").textContent(), /回退到平面/);

  await page.locator("#clearPhotos").click();
  const blank = Buffer.from(await page.evaluate(() => {
    const canvas = document.createElement("canvas");
    canvas.width = 120;
    canvas.height = 120;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#555";
    ctx.fillRect(0, 0, 120, 120);
    return canvas.toDataURL("image/png").split(",")[1];
  }), "base64");
  await page.locator("#photosInput").setInputFiles([
    { name: "blank_1.png", mimeType: "image/png", buffer: blank },
    { name: "blank_2.png", mimeType: "image/png", buffer: blank },
  ]);
  await page.waitForFunction(() => !document.querySelector("#runButton").disabled);
  await page.locator("#runButton").click();
  await page.locator("#retryButton").waitFor({ state: "visible" });
  assert.equal(await page.locator("#downloadButton").isVisible(), false);
  assert.match(await page.locator("#status").textContent(), /照片缺少可识别的细节/);
  await screenshot(page, "desktop-failure.png");
  console.log("PASS Edge desktop: source selection, drop, filename, count, 39 MiB, upload and real stages, duplicate guard, zoom, JPEG download, matched input comparison, mocked fallback label, actual failure.");
  await page.close();
}

async function mobile(browser, name, device) {
  const context = await browser.newContext(device);
  const page = await context.newPage();
  await ready(page);
  await fits(page);
  assert.equal(await page.locator("#photosInput").evaluate((el) => el.multiple), true);
  assert(await page.locator("#runButton").evaluate((el) => el.getBoundingClientRect().height >= 44));
  await page.locator("#photosInput").setInputFiles(frames.slice(0, 2));
  await page.waitForFunction(() => document.querySelectorAll(".photo-filename").length === 2);
  await page.locator("#clearPhotos").click();
  await page.locator("[data-mode=example]").click();
  await page.waitForFunction(() => document.querySelectorAll("#examplePreview img").length === 2);
  assert.match(await page.locator("#examplePanel .hint").textContent(), /仓库示例/);
  await page.locator("#scoringSelect").selectOption("spatial_entropy");
  await page.locator("#projectionSelect").selectOption("cylindrical");
  await page.locator("#runButton").click();
  await status(page, "拼接完成");
  await loaded(page, "#panoramaImage");
  assert.match(await page.locator("#resultConfig").textContent(), /空间熵.*柱面/);
  await fits(page);
  await screenshot(page, `${name}-example.png`);
  await page.locator("#zoomButton").click();
  assert.equal(await page.locator("#imageDialog").evaluate((el) => el.open), true);
  await page.locator("#imageDialog button").click();
  await page.setViewportSize({ width: 667, height: 375 });
  await fits(page);
  await screenshot(page, `${name}-landscape.png`);
  await page.setViewportSize({ width: 932, height: 430 });
  await fits(page);
  assert(await page.evaluate(() => {
    const left = document.querySelector(".controls").getBoundingClientRect();
    const right = document.querySelector(".results").getBoundingClientRect();
    return right.top >= left.bottom;
  }), "a large phone in landscape must still have a single column");
  console.log(`PASS ${name}: mobile multi-select attribute, 44px run button, repository example, real cylindrical result, full image, portrait/landscape fit.`);
  await context.close();
}

async function main() {
  const browser = await chromium.launch({ executablePath: process.env.PANORAMA_EDGE, headless: true });
  try {
    await desktop(browser);
    const { defaultBrowserType, ...device } = devices["Pixel 5"];
    await mobile(browser, "android-emulated", { ...device, viewport: { width: 375, height: 812 } });
  } finally {
    await browser.close();
  }
  if (process.env.PANORAMA_WEBKIT === "1") {
    const apple = await webkit.launch();
    try {
      const { defaultBrowserType, ...device } = devices["iPhone SE"];
      await mobile(apple, "iphone-webkit", { ...device, viewport: { width: 375, height: 667 } });
    } finally {
      await apple.close();
    }
  }
  assert.deepEqual(browserErrors, [], "browser uncaught errors");
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
