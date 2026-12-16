// Real LAN requests using Playwright's mobile viewport, touch, and browser engines.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium, webkit, devices } = require(process.env.PLAYWRIGHT_MODULE || "playwright");

const base = process.env.PANORAMA_LAN_URL;
const local = process.env.PANORAMA_LOCAL_URL;
const evidence = process.env.PANORAMA_STAGE5C || "results/stage5c";
const screenshotDir = path.join(evidence, "screenshots");
const journal = [];
const fixtures = {
  two: ["sol1.jpg", "sag1.jpg"].map((name) => path.resolve("images/Clock", name)),
  six: [4, 1, 6, 2, 5, 3].map((i) => path.resolve("images/BalconySweep", `photo_${i}.jpg`)),
};

async function waitStatus(page, words) {
  await page.waitForFunction((text) => document.querySelector("#status").textContent.includes(text), words, {
    timeout: 95000,
  });
}

async function verifyLayout(page) {
  assert(await page.evaluate(() => {
    const controls = document.querySelector(".controls").getBoundingClientRect();
    const results = document.querySelector(".results").getBoundingClientRect();
    return document.documentElement.scrollWidth <= innerWidth && results.top >= controls.bottom
      && document.querySelector("#runButton").getBoundingClientRect().height >= 44;
  }));
}

async function choose(page, input) {
  const picker = page.waitForEvent("filechooser");
  await page.locator("#dropZone").tap();
  assert((await picker).isMultiple());
  await (await picker).setFiles(input);
  await page.waitForFunction((count) => {
    const thumbnails = [...document.querySelectorAll(".photo-thumb")];
    return thumbnails.length === count && thumbnails.every((photo) => photo.naturalWidth > 0);
  }, input.length);
}

async function submit(page) {
  const response = page.waitForResponse(
    (reply) => new URL(reply.url()).pathname === "/api/stitch", { timeout: 95000 }
  );
  await page.locator("#runButton").tap();
  await waitStatus(page, "拼接完成");
  return (await (await response).text()).trim().split("\n").map(JSON.parse).at(-1);
}

async function mobile(browser, identifier, device, input) {
  const { defaultBrowserType, ...options } = device;
  const context = await browser.newContext({
    ...options, acceptDownloads: true, viewport: { width: 375, height: 810 },
  });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(base);
  await waitStatus(page, "可以开始选择照片");
  assert.match(await page.locator("#backendMode").textContent(), /电脑端 Python \/ OpenCV/);
  await verifyLayout(page);

  await choose(page, input);
  await page.locator("#scoringSelect").selectOption("improved");
  await page.locator("#projectionSelect").selectOption("auto");
  await page.evaluate(() => {
    window.observedStages = [];
    const status = document.querySelector("#status");
    new MutationObserver(() => observedStages.push(status.textContent))
      .observe(status, { childList: true });
  });
  const run = await submit(page);
  assert.equal(run.ok, true);
  assert.equal(run.metrics.imageCount, input.length);
  assert.equal(run.metrics.scoring, "improved");
  assert.equal(run.requestedProjection, "auto");
  assert.equal(run.actualProjection, input.length === 6 ? "cylindrical" : "planar");
  const observed = await page.evaluate(() => observedStages);
  for (const stage of ["正在上传", "正在分析", "正在拼接"]) {
    assert(observed.some((text) => text.includes(stage)), stage);
  }
  await page.locator("#panoramaImage").evaluate((image) => image.decode());
  await page.screenshot({ path: path.join(screenshotDir, `${identifier}-upload.png`), fullPage: true });

  await page.locator("#zoomButton").tap();
  await page.locator("#zoomImage").evaluate((image) => image.decode());
  assert.equal(await page.locator("#openOriginal").getAttribute("href"), run.files.panorama);
  const popup = page.waitForEvent("popup");
  await page.locator("#openOriginal").tap();
  const original = await popup;
  await original.waitForLoadState("domcontentloaded");
  assert.equal(new URL(original.url()).pathname, run.files.panorama);
  await original.close();
  await page.locator("#imageDialog button").tap();

  const href = await page.locator("#downloadButton").getAttribute("href");
  const attachment = await page.request.get(href);
  assert.equal(attachment.headers()["content-disposition"], 'attachment; filename="panorama.jpg"');
  const download = page.waitForEvent("download");
  await page.locator("#downloadButton").tap();
  const file = await download;
  assert.equal(file.suggestedFilename(), "panorama.jpg");
  await file.saveAs(path.join(evidence, `${identifier}-panorama.jpg`));

  await page.setViewportSize({ width: 932, height: 430 });
  await verifyLayout(page);
  await page.reload();
  await waitStatus(page, "可以开始选择照片");
  assert.equal(await page.locator(".photo-filename").count(), 0);
  assert.equal(await page.locator("#downloadButton").isVisible(), false);
  await choose(page, fixtures.two);

  // Controlled network interruption. The following retry uses the real service.
  await page.route("**/api/stitch", (route) => route.abort("internetdisconnected"), { times: 1 });
  await page.locator("#runButton").tap();
  await waitStatus(page, "连接电脑服务中断");
  await page.screenshot({ path: path.join(screenshotDir, `${identifier}-network-error.png`), fullPage: true });
  assert.equal(await page.locator(".photo-filename").count(), 2);
  assert.match(await page.locator("#backendMode").textContent(), /电脑端/);
  const again = await submit(page);
  assert.notEqual(again.jobId, run.jobId);
  assert.equal(again.metrics.scoring, "improved");

  await page.route("**/api/health", (route) => route.abort(), { times: 1 });
  await page.reload();
  await waitStatus(page, "电脑服务未连接");
  assert.equal(await page.locator("#runButton").isDisabled(), true);
  assert.deepEqual(errors, []);
  journal.push({
    browser: identifier, input: input.map((item) => path.basename(item)), run, retry: again.jobId,
    checked: ["portrait", "landscape", "native-file-input", "thumbnail", "server-stages",
      "original-popup", "download", "reload", "request-interruption", "health-interruption"],
  });
  console.log(`PASS ${identifier}: ${input.length} files, improved + auto -> ${run.actualProjection}, JPG download and reconnect.`);
  await context.close();
}

async function main() {
  const edge = await chromium.launch({ executablePath: process.env.PANORAMA_EDGE });
  try {
    if (local) {
      const pc = await edge.newPage({ viewport: { width: 1120, height: 760 } });
      await pc.goto(new URL("/lan", local).href);
      await pc.locator("img").evaluate((image) => image.decode());
      assert.equal(await pc.locator("main p a").first().getAttribute("href"), base);
      await pc.screenshot({ path: path.join(screenshotDir, "desktop-qr.png") });
      await pc.close();
    }
    await mobile(edge, "android-chromium", devices["Pixel 5"], fixtures.six);
    // A server-served page must never silently fall back; a true static page does.
    const staticPage = await edge.newPage();
    let workerRequests = 0;
    staticPage.on("request", (request) => {
      if (request.url().endsWith("/static/worker.js")) workerRequests++;
    });
    await staticPage.route((url) => url.href === base, (route) => route.fulfill({
      status: 200, contentType: "text/html; charset=utf-8", body: fs.readFileSync("index.html", "utf8"),
    }));
    await staticPage.route((url) => url.pathname === "/static/app.js", (route) => route.fulfill({
      status: 200, contentType: "text/javascript", body: fs.readFileSync("static/app.js", "utf8"),
    }));
    await staticPage.route((url) => url.pathname === "/api/examples", (route) => route.abort());
    await staticPage.goto(base);
    assert.equal(await staticPage.locator('meta[name="panorama-backend"]').count(), 0);
    await staticPage.waitForFunction(() => document.querySelector("#backendMode").textContent.includes("Pyodide"), null, { timeout: 8000 })
      .catch(async (error) => {
        throw new Error(`Static detection failed: ${await staticPage.locator("#status").textContent()}`, { cause: error });
      });
    assert.equal(workerRequests, 0);
    await staticPage.close();
    console.log("PASS static-page simulation: explicit Pyodide label, no eager worker.");
  } finally {
    await edge.close();
  }
  const safari = await webkit.launch();
  try {
    await mobile(safari, "iphone-webkit", devices["iPhone SE"], fixtures.two);
  } finally {
    await safari.close();
  }
  fs.writeFileSync(path.join(evidence, "browser-results.json"), JSON.stringify(journal, null, 2));
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
