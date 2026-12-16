const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");

const output = process.env.PANORAMA_MERGED_OUTPUT || "results/merged_web";
const base = process.env.PANORAMA_WEB_URL || "http://127.0.0.1:8793/";
const inputs = ["sol1.jpg", "sag1.jpg"].map((name) => path.resolve("images/Clock", name));

async function open(context) {
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(base);
  await page.getByText("可以开始选择照片", { exact: true }).waitFor();
  await page.locator("#photosInput").setInputFiles(inputs);
  await page.waitForFunction(() => document.querySelectorAll(".photo-thumb").length === 2);
  return { page, errors };
}

async function submit(page, button) {
  const reply = page.waitForResponse((response) => new URL(response.url()).pathname === "/api/stitch");
  await page.locator(button).click();
  const response = await reply;
  const events = (await response.text()).trim().split("\n").map(JSON.parse);
  return { result: events.at(-1), stages: events.filter((event) => event.type === "stage") };
}

async function savePanoramas(page, methods) {
  const cards = page.locator(".comparison-card");
  assert.equal(await cards.count(), methods.length);
  for (const [index, method] of methods.entries()) {
    const card = cards.nth(index);
    await card.locator("img").evaluate((image) => image.decode());
    await card.getByRole("button", { name: "查看大图" }).click();
    await page.locator("#zoomImage").evaluate((image) => image.decode());
    await page.getByRole("button", { name: "关闭大图" }).click();
    const pending = page.waitForEvent("download");
    await card.getByRole("link", { name: "下载 JPG" }).click();
    const target = path.join(output, `panorama-${method}.jpg`);
    await (await pending).saveAs(target);
    assert.equal(fs.readFileSync(target).readUInt16BE(0), 0xffd8);
  }
}

(async () => {
  fs.mkdirSync(output, { recursive: true });
  const browser = await chromium.launch({ channel: "msedge", headless: true });
  try {
    const desktop = await browser.newContext({ viewport: { width: 1430, height: 990 } });
    const { page, errors } = await open(desktop);
    await page.locator("#workflowSelect").selectOption("opencv");
    assert(await page.locator("#matchingSettings").isHidden());
    assert(await page.locator("#opencvSettings").isVisible());
    const seams = await submit(page, "#compareButton");
    assert.deepEqual(seams.result.runs.map((run) => [run.method, run.status, run.actualProjection]), [
      ["baseline", "success", "spherical"],
      ["local-seam", "success", "spherical"],
    ]);
    assert.equal(seams.result.source.length, 2);
    assert(seams.stages.some((event) => event.stage === "opencv" && event.method === "local-seam"));
    await savePanoramas(page, ["baseline", "local-seam"]);
    assert(await page.locator("#resultDetails").isHidden());
    await page.screenshot({ path: path.join(output, "desktop-seams.png"), fullPage: true });
    assert.deepEqual(errors, []);

    const mobile = await browser.newContext({
      viewport: { width: 375, height: 812 }, isMobile: true, hasTouch: true,
    });
    const { page: phone, errors: phoneErrors } = await open(mobile);
    await phone.locator("#workflowSelect").selectOption("both");
    await phone.locator("#projectionSelect").selectOption("planar");
    await phone.locator("#opencvMethod").selectOption("local-seam");
    assert(await phone.locator("#matchingSettings").isVisible());
    assert(await phone.locator("#opencvSettings").isVisible());
    assert(await phone.locator("#compareButton").isHidden());
    assert(await phone.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    const mixed = await submit(phone, "#runButton");
    assert.deepEqual(mixed.result.runs.map((run) => [run.method, run.status, run.actualProjection]), [
      ["improved", "success", "planar"],
      ["local-seam", "success", "spherical"],
    ]);
    await savePanoramas(phone, ["improved", "local-seam-mobile"]);
    assert.deepEqual(
      fs.readFileSync(path.join(output, "panorama-local-seam.jpg")),
      fs.readFileSync(path.join(output, "panorama-local-seam-mobile.jpg")),
    );
    assert.equal(await phone.locator("[data-evidence]").count(), 1);
    await phone.locator("[data-evidence]").click();
    await phone.locator("#detailImage").evaluate((image) => image.decode());
    await phone.screenshot({ path: path.join(output, "mobile-comparison.png"), fullPage: true });
    assert.deepEqual(phoneErrors, []);

    const blank = {
      name: "blank.png",
      mimeType: "image/png",
      buffer: Buffer.from(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jf2kAAAAASUVORK5CYII=",
        "base64",
      ),
    };
    await phone.locator("#clearPhotos").click();
    await phone.locator("#photosInput").setInputFiles([blank, { ...blank, name: "blank2.png" }]);
    await phone.locator("#workflowSelect").selectOption("opencv");
    const failure = await submit(phone, "#runButton");
    assert.equal(failure.result.ok, false);
    assert.equal(failure.result.code, "opencv_stitch_failed");
    await phone.getByText("OpenCV 无法对齐整组照片", { exact: false }).waitFor();
    assert(await phone.locator("#retryButton").isVisible());
    assert.deepEqual(phoneErrors, []);
    fs.writeFileSync(path.join(output, "browser-results.json"), JSON.stringify({ seams, mixed, failure }, null, 2));
    console.log("Edge: API, real uploads, two comparisons, zoom, JPG download, mobile layout and failure passed.");
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
