#!/usr/bin/env node
/**
 * Auto-discovers and runs all standalone frontend `*.test.ts` files under `src/`
 * using `bun`. Prevents newly added frontend unit tests from becoming orphans.
 */
import { spawnSync } from "node:child_process";
import { existsSync, readdirSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = fileURLToPath(new URL("..", import.meta.url));
const srcDir = join(repoRoot, "src");

if (!existsSync(srcDir)) {
  console.error(`ERROR: src directory not found at ${srcDir}`);
  process.exit(1);
}

function collectTests(dir, out = []) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      collectTests(full, out);
    } else if (entry.isFile() && entry.name.endsWith(".test.ts")) {
      out.push(full);
    }
  }
  return out;
}

const tests = collectTests(srcDir).sort();
if (tests.length === 0) {
  console.error("ERROR: no *.test.ts files discovered under src/");
  process.exit(1);
}

const bunBin = process.env.BUN_BIN || "bun";
const useShell = /\.(cmd|bat)$/i.test(bunBin);
let failed = 0;

for (const file of tests) {
  const rel = relative(repoRoot, file).replace(/\\/g, "/");
  const result = spawnSync(bunBin, [file], {
    cwd: repoRoot,
    stdio: "inherit",
    shell: useShell,
  });
  if (result.error) {
    console.error(
      `ERROR: failed to launch ${bunBin} for ${rel}: ${result.error.message}`,
    );
    failed += 1;
  } else if (result.status !== 0) {
    console.error(
      `FAIL: ${rel} (exit=${result.status ?? result.signal ?? "unknown"})`,
    );
    failed += 1;
  }
}

if (failed > 0) {
  console.error(`frontend tests failed: ${failed}/${tests.length}`);
  process.exit(1);
}

console.log(`frontend tests OK: ${tests.length}/${tests.length} passed`);
