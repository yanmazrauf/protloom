import { expect, test, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const here = fileURLToPath(new URL(".", import.meta.url));
const appHtml = readFileSync(`${here}../../../src/protloom/mcp/static/analysis.html`, "utf8");
const hostHtml = readFileSync(`${here}dist/host.html`, "utf8");

async function open(page: Page, theme: "light" | "dark" = "light") {
  await page.addInitScript((html) => { (window as unknown as { __APP_HTML: string }).__APP_HTML = html; }, appHtml);
  await page.route("http://host.test/**", (route) => route.fulfill({ contentType: "text/html", body: hostHtml }));
  await page.goto(`http://host.test/host.html?theme=${theme}`);
  const view = page.frameLocator("#app");
  await expect(view.getByRole("heading", { level: 1 })).toContainText("X0S030");
  return view;
}

test("renders the analysis and switches aspects locally", async ({ page }) => {
  const view = await open(page);
  await expect(view.getByRole("note")).toContainText("synthetic fixture");
  await view.getByRole("tab", { name: "Biological process" }).click();
  await expect(view.getByRole("tab", { name: "Biological process" })).toHaveAttribute("aria-selected", "true");
  await view.getByText(/all ranked terms and evidence/i).click();
  const table = view.getByRole("table", { name: /Predicted GO terms for BP/ });
  const term = table.getByRole("row").nth(1).getByRole("button");
  await term.click();
  await expect(view.getByText("Candidate sources:")).toBeVisible();
  expect(await page.evaluate(() => window.__calls.length)).toBe(0);
});

test("applies the host dark theme", async ({ page }) => {
  const view = await open(page, "dark");
  const scheme = await view.locator("html").evaluate((el) => getComputedStyle(el).colorScheme);
  expect(scheme).toContain("dark");
});

test("fits a narrow viewport without horizontal overflow", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 800 });
  const view = await open(page);
  const overflow = await view.locator("body").evaluate((b) => b.scrollWidth - b.clientWidth);
  expect(overflow).toBeLessThanOrEqual(1);
});

test("runs one prediction only after an explicit click", async ({ page }) => {
  const view = await open(page);
  await view.getByText(/compare with an added hypothesis/i).click();
  await view.getByRole("checkbox", { name: /generative enrichment/i }).check();
  expect(await page.evaluate(() => window.__calls.length)).toBe(0);
  await view.getByRole("button", { name: "Predict functions" }).click();
  await expect.poll(() => page.evaluate(() => window.__calls)).toMatchObject([
    { name: "predict_functions", arguments: { accession: "X0S030", limit: 8, generative_enrichment: true } },
  ]);
});

test("runs an explicit comparison through the host bridge", async ({ page }) => {
  const view = await open(page);
  await view.getByText(/compare with an added hypothesis/i).click();
  await view.getByLabel("Assume additional GO terms").fill("GO:9910003");
  await view.getByRole("button", { name: "Recompute" }).click();
  await expect(view.getByRole("table", { name: /Changes after adding assumptions/ })).toBeVisible();
  const calls = await page.evaluate(() => window.__calls as { name: string; arguments: Record<string, unknown> }[]);
  expect(calls).toHaveLength(1);
  expect(calls[0].name).toBe("compare_predictions");
  expect(calls[0].arguments).toMatchObject({ accession: "X0S030", additional_assumptions: ["GO:9910003"], generative_enrichment: false });
});

test("exports TSV via the host download capability and is keyboard reachable", async ({ page }) => {
  const view = await open(page);
  const exportButton = view.getByRole("button", { name: "Export TSV" });
  await exportButton.focus();
  await page.keyboard.press("Enter");
  await expect(view.getByRole("status").filter({ hasText: "Downloaded" })).toBeVisible();
  const text = await page.evaluate(() =>
    (window.__downloads[0] as { contents: { resource: { text: string } }[] }).contents[0].resource.text);
  const meta = await page.evaluate(() =>
    (window.__downloads[0] as { contents: { resource: { text: string } }[] }).contents[1].resource.text);
  expect(JSON.parse(meta).evidence.requested_mode).toBe("generative_enrichment");
  expect(text.startsWith("go_id\tname\taspect\tscore\tprovenance\tsnapshot_id")).toBe(true);
});
