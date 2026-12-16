// Run with Playwright against the locally started Windows service.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const base = process.env.PANORAMA_WEB_URL || "http://127.0.0.1:8767/";
const evidence = path.resolve(process.env.PANORAMA_STAGE5B || "results/stage5b");
const fixtures = {
  clock: ["sol1.jpg", "sag1.jpg"].map((name) => path.resolve("images", "Clock", name)),
  balcony: [4, 1, 6, 2, 5, 3].map((i) => path.resolve("images", "BalconySweep", `photo_${i}.jpg`)),
};
const digest = (value) => crypto.createHash("sha256").update(value).digest("hex");
const uploads = [];
const outcomes = [];
const failures = [];

async function settled(page) {
  await page.waitForFunction(() => !document.querySelector("#runButton").disabled, null, { timeout: 90000 });
}

async function responseFor(page, selector) {
  const response = page.waitForResponse(
    (response) => new URL(response.url()).pathname === "/api/stitch", { timeout: 90000 },
  );
  await page.locator(selector).click();
  const reply = await response;
  const body = (await reply.text()).trim().split("\n").map(JSON.parse);
  await settled(page);
  return { status: reply.status(), stages: body.filter((item) => item.type === "stage"), result: body.at(-1) };
}

async function screenshot(page, name) {
  await page.screenshot({ path: path.join(evidence, "screenshots", `${name}.png`), fullPage: true });
}

async function checkImage(page, selector) {
  await page.waitForFunction((target) => {
    const images = [...document.querySelectorAll(target)];
    return images.length && images.every((image) => image.complete && image.naturalWidth > 0);
  }, selector);
}

async function choose(page, paths, scoring, projection) {
  if (await page.locator("#clearPhotos").isVisible()) await page.locator("#clearPhotos").click();
  await page.locator("#photosInput").setInputFiles(paths);
  await settled(page);
  assert.equal(await page.locator(".photo-filename").count(), paths.length);
  await page.locator("#scoringSelect").selectOption(scoring);
  await page.locator("#projectionSelect").selectOption(projection);
}

async function main() {
  const browser = await chromium.launch({ executablePath: process.env.PANORAMA_EDGE, headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1120 }, acceptDownloads: true });
    const pageErrors = [];
    page.on("pageerror", (error) => pageErrors.push(error.message));
    await page.addInitScript(() => {
      window.posted = [];
      const fetchRequest = window.fetch;
      window.fetch = (url, params) => {
        if (url === "api/stitch" && params?.body instanceof FormData) {
          const form = params.body;
          posted.push({
            mode: form.get("mode"), scoring: form.get("scoring"), projection: form.get("projection"),
            compare: form.get("compare"), files: form.getAll("images").map((file) => [file.name, file.size]),
          });
        }
        return fetchRequest(url, params);
      };
    });
    await page.goto(base);
    await page.waitForFunction(() => document.querySelector("#status").textContent.includes("可以开始"));
    for (const [dataset, scoring, projection] of [
      ["clock", "original", "planar"],
      ["clock", "original", "cylindrical"],
      ["balcony", "improved", "auto"],
      ["balcony", "overlap_grid", "auto"],
      ["balcony", "spatial_entropy", "auto"],
    ]) {
      await choose(page, fixtures[dataset], scoring, projection);
      const reply = await responseFor(page, "#runButton");
      const { result } = reply;
      assert.equal(result.ok, true, JSON.stringify(result));
      assert.equal(result.metrics.imageCount, fixtures[dataset].length);
      assert.equal(result.metrics.scoring, scoring);
      assert.equal(result.requestedProjection, projection);
      assert.equal(result.actualProjection, projection === "auto" ? "cylindrical" : projection);
      for (const stage of ["inputs", "features", "matching", "blending", "saving"]) {
        assert(reply.stages.some((message) => message.stage === stage), stage);
      }
      await checkImage(page, "#panoramaImage");
      await checkImage(page, "#detailImage");
      const jpg = await page.request.get(new URL(result.files.panorama, base).href);
      assert.equal(jpg.status(), 200);
      const bytes = await jpg.body();
      assert.deepEqual([...bytes.subarray(0, 2)], [255, 216]);
      fs.writeFileSync(path.join(evidence, `${dataset}-${scoring}-${projection}.jpg`), bytes);
      uploads.push({ dataset, scoring, projection, inputFiles: fixtures[dataset].map((file) => path.basename(file)) });
      outcomes.push({ ...reply, outputSha256: digest(bytes) });
      if (dataset === "clock" && projection === "planar") {
        const download = page.waitForEvent("download");
        await page.locator("#downloadButton").click();
        assert.equal((await download).suggestedFilename(), "panorama.jpg");
        await screenshot(page, "two-photo-planar");
      }
      if (dataset === "balcony" && scoring === "overlap_grid") await screenshot(page, "six-photo-upload");
      console.log(`PASS genuine upload ${dataset} ${scoring} ${projection} -> ${result.actualProjection}`);
    }
    assert.equal(new Set(outcomes.map(({ result }) => result.jobId)).size, 5);
    const first = outcomes[0];
    assert.equal(digest(await (await page.request.get(new URL(first.result.files.panorama, base).href)).body()), first.outputSha256);
    const stranger = await browser.newContext();
    assert.equal((await stranger.request.get(new URL(first.result.files.panorama, base).href)).status(), 404);
    assert.equal((await stranger.request.get(new URL(first.result.source[0], base).href)).status(), 404);
    await stranger.close();

    await choose(page, fixtures.clock, "improved", "planar");
    const comparison = await responseFor(page, "#compareButton");
    assert.equal(comparison.result.comparison, true);
    assert.deepEqual(comparison.result.runs.map((item) => [item.scoring, item.actualProjection]),
      [["original", "planar"], ["improved", "planar"]]);
    assert(comparison.result.runs.every((run) => run.ok && run.elapsedSeconds > 0));
    await checkImage(page, "#comparisonResults img");
    await screenshot(page, "one-upload-comparison");
    const posted = await page.evaluate(() => window.posted);
    assert.equal(posted.length, 6);
    assert.equal(posted[5].compare, "1");

    const sendFailure = async (name, expected, items) => {
      const test = await page.evaluate(async (files) => {
        const form = new FormData();
        form.append("mode", "upload");
        for (const [name, kind] of files) {
          const bytes = kind === "large" ? new Uint8Array(41 * 1024 * 1024)
            : kind === "corrupt" ? new Uint8Array([255, 216, 255, 0, 88, 0]) : new Uint8Array();
          form.append("images", new File([bytes], name, { type: "image/jpeg" }));
        }
        const reply = await fetch("/api/stitch", { method: "POST", body: form });
        return { status: reply.status, result: await reply.json() };
      }, items);
      assert.equal(test.result.code, expected);
      failures.push({ name, ...test });
    };
    await sendFailure("empty", "upload_not_image", [["empty.jpg", "empty"], ["second.jpg", "corrupt"]]);
    await sendFailure("oversize", "upload_too_large", [["large.jpg", "large"]]);
    await sendFailure("corrupt", "upload_not_image", [["one.jpg", "corrupt"], ["two.jpg", "corrupt"]]);
    await sendFailure("count", "too_few_images", [["one.jpg", "corrupt"]]);
    await sendFailure("count-seven", "too_many_images", Array.from({ length: 7 }, (_, i) => [`img${i}.jpg`, "corrupt"]));

    await choose(page, fixtures.balcony, "original", "planar");
    const rejected = await responseFor(page, "#runButton");
    assert.equal(rejected.result.ok, false);
    assert.equal(rejected.result.code, "degenerate_homography");
    assert.match(await page.locator("#status").textContent(), /宽视角照片可尝试柱面投影/);
    assert.equal(await page.locator("#retryButton").isVisible(), true);
    assert.equal(await page.locator("#downloadButton").isVisible(), false);
    await screenshot(page, "real-planar-failure");
    failures.push({ name: "real planar rejection", ...rejected });

    assert.deepEqual(pageErrors, []);
    fs.writeFileSync(path.join(evidence, "browser-requests.json"), JSON.stringify({ uploads, posted, outcomes, comparison }, null, 2));
    fs.writeFileSync(path.join(evidence, "logs", "browser-failures.json"), JSON.stringify(failures, null, 2));
    console.log("PASS sequential artifacts, owner isolation, single upload comparison, invalid uploads, real browser failure, JPG download.");
  } finally {
    await browser.close();
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
