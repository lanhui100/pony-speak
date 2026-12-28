#!/usr/bin/env node
/**
 * Installs repository-tracked git hooks by pointing `core.hooksPath` at `.githooks`.
 * Safe to invoke inside CI or source tarballs without `.git` (no-op).
 */
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = fileURLToPath(new URL("..", import.meta.url));
const hooksDir = join(repoRoot, ".githooks");

if (!existsSync(join(repoRoot, ".git"))) {
  console.log("hooks:install skipped (no .git directory)");
  process.exit(0);
}

if (!existsSync(hooksDir)) {
  console.error("ERROR: .githooks directory not found");
  process.exit(1);
}

for (const entry of readdirSync(hooksDir)) {
  const full = join(hooksDir, entry);
  if (!statSync(full).isFile()) continue;
  try {
    chmodSync(full, 0o755);
  } catch {
    // Windows filesystems may ignore POSIX mode bits; Git Bash still reads shebang.
  }
}

const res = spawnSync("git", ["config", "core.hooksPath", ".githooks"], {
  cwd: repoRoot,
  stdio: "inherit",
});
if (res.status !== 0) {
  console.error("ERROR: failed to set git core.hooksPath=.githooks");
  process.exit(res.status ?? 1);
}

console.log(
  "Git hooks installed: core.hooksPath = .githooks (pre-commit + pre-push)",
);
