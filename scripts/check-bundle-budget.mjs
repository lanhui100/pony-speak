#!/usr/bin/env node
/**
 * Deterministic zero-jitter frontend bundle size budget gate.
 *
 * Inspects `dist/assets/` produced by `bun run build` and enforces gzip size
 * ceilings on required entry chunk groups and aggregate JS/CSS budgets. Fails
 * closed if any required entry group is missing. Writes a concise size table to
 * `$GITHUB_STEP_SUMMARY` when running on GitHub Actions.
 */
import { appendFileSync, existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

const KB = 1024;

// Baseline measured on v0.12.4 (~15-30% headroom to avoid false positives while
// catching accidental heavy dependencies or broken code-splitting).
const BUDGETS = Object.freeze({
  overlayJsGzip: 15 * KB, // baseline ~2.57 KB
  overlayCssGzip: 10 * KB, // baseline ~2.57 KB
  mainJsGzip: 260 * KB, // baseline ~209.89 KB
  mainCssGzip: 30 * KB, // baseline ~17.90 KB
  totalJsGzip: 880 * KB, // baseline ~743.57 KB
  totalCssGzip: 35 * KB, // baseline ~20.47 KB
});

const repoRoot = fileURLToPath(new URL("..", import.meta.url));
const assetsDir = join(repoRoot, "dist", "assets");

if (!existsSync(assetsDir)) {
  console.error(
    `ERROR: ${assetsDir} not found. Run 'bun run build' before 'bun run check:bundle-budget'.`,
  );
  process.exit(1);
}

const files = readdirSync(assetsDir)
  .filter((name) => name.endsWith(".js") || name.endsWith(".css"))
  .sort();

if (files.length === 0) {
  console.error("ERROR: no .js or .css assets found in dist/assets/");
  process.exit(1);
}

const stats = files.map((name) => {
  const buf = readFileSync(join(assetsDir, name));
  const gz = gzipSync(buf, { level: 9 }).byteLength;
  return { name, raw: buf.byteLength, gzip: gz };
});

const jsStats = stats.filter((s) => s.name.endsWith(".js"));
const cssStats = stats.filter((s) => s.name.endsWith(".css"));

const totalJsGzip = jsStats.reduce((sum, s) => sum + s.gzip, 0);
const totalCssGzip = cssStats.reduce((sum, s) => sum + s.gzip, 0);

const findChunks = (prefix, ext) =>
  stats.filter((s) => s.name.startsWith(prefix) && s.name.endsWith(ext));

const requiredEntries = [
  {
    label: "main-*.js",
    matches: findChunks("main-", ".js"),
    limit: BUDGETS.mainJsGzip,
  },
  {
    label: "main-*.css",
    matches: findChunks("main-", ".css"),
    limit: BUDGETS.mainCssGzip,
  },
  {
    label: "overlay-*.js",
    matches: findChunks("overlay-", ".js"),
    limit: BUDGETS.overlayJsGzip,
  },
  {
    label: "overlay-*.css",
    matches: findChunks("overlay-", ".css"),
    limit: BUDGETS.overlayCssGzip,
  },
];

const missingEntries = requiredEntries.filter((e) => e.matches.length === 0);
if (missingEntries.length > 0) {
  for (const m of missingEntries) {
    console.error(
      `ERROR: required entry chunk group missing in dist/assets/: ${m.label}`,
    );
  }
  process.exit(1);
}

const fmtKb = (bytes) => `${(bytes / KB).toFixed(2)} KB`;

const checks = [
  {
    label: "Total JS (gzip)",
    actual: totalJsGzip,
    limit: BUDGETS.totalJsGzip,
  },
  {
    label: "Total CSS (gzip)",
    actual: totalCssGzip,
    limit: BUDGETS.totalCssGzip,
  },
  ...requiredEntries.map((entry) => ({
    label: `${entry.label} (${entry.matches.length} file${entry.matches.length === 1 ? "" : "s"}, gzip)`,
    actual: entry.matches.reduce((sum, s) => sum + s.gzip, 0),
    limit: entry.limit,
  })),
];

console.log("Frontend Bundle Size Budget:");
let failures = 0;
const summaryRows = [
  "### Frontend Bundle Size Budget",
  "",
  "| Metric | Gzip Size | Budget | Status |",
  "| --- | ---: | ---: | :---: |",
];

for (const c of checks) {
  const ok = c.actual <= c.limit;
  if (!ok) failures += 1;
  const mark = ok ? "PASS" : "FAIL";
  console.log(`  [${mark}] ${c.label}: ${fmtKb(c.actual)} / ${fmtKb(c.limit)}`);
  summaryRows.push(
    `| ${c.label} | ${fmtKb(c.actual)} | ${fmtKb(c.limit)} | ${mark} |`,
  );
}

if (process.env.GITHUB_STEP_SUMMARY) {
  appendFileSync(
    process.env.GITHUB_STEP_SUMMARY,
    `${summaryRows.join("\n")}\n\n`,
    "utf8",
  );
}

if (failures > 0) {
  console.error(`bundle budget check failed: ${failures} ceiling(s) exceeded`);
  process.exit(1);
}

console.log(`bundle budget OK (${checks.length} ceilings verified)`);
