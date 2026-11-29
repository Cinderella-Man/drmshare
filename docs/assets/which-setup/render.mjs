// Render which-setup.html (written by gen.py) to PNG: the #card element at device scale 2.
// Needs Playwright: `npm install playwright && npx playwright install chromium`, then `node render.mjs`.
import { chromium } from "playwright";
import { fileURLToPath } from "url"; import path from "path";
const here = path.dirname(fileURLToPath(import.meta.url));
const b = await chromium.launch();
for (const name of ["which-setup"]) {
  const p = await b.newPage({ deviceScaleFactor: 2, viewport: { width: 1400, height: 1600 } });
  await p.goto("file://" + path.join(here, name + ".html"));
  await p.locator("#card").screenshot({ path: path.join(here, name + ".png") });
  await p.close();
}
await b.close();
