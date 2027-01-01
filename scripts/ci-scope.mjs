#!/usr/bin/env node
/**
 * Fail-safe CI change-scope classifier for Pony Speak.
 *
 * Guarantees:
 * - Non-PR events (`push` to main, `workflow_dispatch`, `schedule`, etc.) ALWAYS
 *   return full scope (`frontend=true`, `rust=true`, `playwright=true`, `windows_check=true`, `needs_review=true`).
 * - On `pull_request`, classifies `git diff --name-only -z --no-renames <base>...<head>`.
 * - `needs_review` determines whether Pony Agent Review (LLM code review) is required:
 *   only pure prose documentation changes (excluding agent-loaded governance files such as
 *   AGENTS.md / CLAUDE.md and `.agents/skills/**`) or empty diffs may skip LLM review.
 * - Any git failure, missing SHA, or unexpected error fails CLOSED to full scope
 *   so required checks and PR review can never silently skip real regressions.
 */
import { execFileSync } from "node:child_process";
import { appendFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

const FULL_SCOPE = Object.freeze({
  frontend: true,
  rust: true,
  playwright: true,
  windows_check: true,
  needs_review: true,
});

const RUST_PATTERNS = [
  /^src-tauri\//,
  /^\.cargo\//,
  /^\.github\/workflows\/test\.yml$/,
  /^\.github\/workflows\/build\.yml$/,
  /^scripts\/ci\//,
  /^scripts\/ci-scope\.mjs$/,
  /^scripts\/check-version-sync\.mjs$/,
  /^package\.json$/,
];

const PLAYWRIGHT_PATTERNS = [
  /^src\//,
  /^public\//,
  /^tests\//,
  /^index\.html$/,
  /^package\.json$/,
  /^bun\.lock$/,
  /^tsconfig.*\.json$/,
  /^vite\.config\.ts$/,
  /^playwright\.config\.ts$/,
  /^\.github\/workflows\/playwright\.yml$/,
  /^scripts\/ci-scope\.mjs$/,
];

const FRONTEND_PATTERNS = [
  /^src\//,
  /^public\//,
  /^tests\//,
  /^index\.html$/,
  /^package\.json$/,
  /^bun\.lock$/,
  /^tsconfig.*\.json$/,
  /^vite\.config\.ts$/,
  /^eslint\.config\.js$/,
  /^\.prettierrc$/,
  /^\.prettierignore$/,
  /^scripts\//,
  /^\.github\/workflows\//,
  /^src-tauri\/tauri\.conf\.json$/,
  /^src-tauri\/Cargo\.(toml|lock)$/,
  /^src-tauri\/src\/catalog\//,
];

// Agent-loaded governance contracts must always be reviewed regardless of directory/extension.
const REVIEW_ALWAYS_BASENAMES = new Set([
  "agents.md",
  "claude.md",
  "agents.local.md",
  "claude.local.md",
]);

const REVIEW_SKIP_EXTENSIONS = [".md", ".markdown", ".txt", ".jsonl"];

function normalizePath(file) {
  return file.replace(/\\/g, "/").replace(/^\.\//, "");
}

function matchesAny(file, patterns) {
  const normalized = normalizePath(file);
  return patterns.some((re) => re.test(normalized));
}

function isReviewSkippableFile(file) {
  const normalized = normalizePath(file);
  const low = normalized.toLowerCase();
  const base = low.slice(low.lastIndexOf("/") + 1);
  if (REVIEW_ALWAYS_BASENAMES.has(base)) return false;
  if (
    matchesAny(normalized, RUST_PATTERNS) ||
    matchesAny(normalized, PLAYWRIGHT_PATTERNS) ||
    matchesAny(normalized, FRONTEND_PATTERNS)
  ) {
    return false;
  }
  if (
    normalized.startsWith(".github/") ||
    normalized.startsWith(".agents/skills/") ||
    normalized.startsWith(".githooks/")
  ) {
    return false;
  }
  const prose = REVIEW_SKIP_EXTENSIONS.some((ext) => low.endsWith(ext));
  if (normalized.startsWith("docs/")) return prose;
  if (!normalized.includes("/") && low.endsWith(".md")) return true;
  return false;
}

export function classifyChangedFiles(files) {
  if (!Array.isArray(files)) {
    return { ...FULL_SCOPE, reason: "invalid-file-list-fail-safe" };
  }
  const clean = files.map((f) => String(f).trim()).filter(Boolean);
  const rust = clean.some((f) => matchesAny(f, RUST_PATTERNS));
  const playwright = clean.some((f) => matchesAny(f, PLAYWRIGHT_PATTERNS));
  const frontend = clean.some((f) => matchesAny(f, FRONTEND_PATTERNS));
  const needs_review =
    clean.length > 0 && clean.some((f) => !isReviewSkippableFile(f));
  return {
    frontend,
    rust,
    playwright,
    windows_check: rust,
    needs_review,
    reason: clean.length === 0 ? "empty-diff" : "pr-diff",
    changed_count: clean.length,
  };
}

export function resolveScope({
  eventName,
  baseSha,
  headSha,
  cwd = process.cwd(),
}) {
  if (eventName !== "pull_request") {
    return {
      ...FULL_SCOPE,
      reason: `non-pr-always-full(${eventName || "unknown"})`,
      changed_count: -1,
    };
  }

  if (!baseSha || !headSha) {
    return {
      ...FULL_SCOPE,
      reason: "missing-pr-sha-fail-safe",
      changed_count: -1,
    };
  }

  try {
    const out = execFileSync(
      "git",
      ["diff", "--name-only", "-z", "--no-renames", `${baseSha}...${headSha}`],
      { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] },
    );
    const files = out.split("\0").filter(Boolean);
    return classifyChangedFiles(files);
  } catch (err) {
    return {
      ...FULL_SCOPE,
      reason: `git-diff-error-fail-safe(${err.message.split("\n")[0]})`,
      changed_count: -1,
    };
  }
}

function parseArgs(argv) {
  const opts = {
    eventName: process.env.GITHUB_EVENT_NAME || "",
    baseSha: process.env.PR_BASE_SHA || "",
    headSha: process.env.PR_HEAD_SHA || "",
    githubOutput: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--event" && argv[i + 1] !== undefined) {
      opts.eventName = argv[++i];
    } else if (arg === "--base" && argv[i + 1] !== undefined) {
      opts.baseSha = argv[++i];
    } else if (arg === "--head" && argv[i + 1] !== undefined) {
      opts.headSha = argv[++i];
    } else if (arg === "--github-output") {
      opts.githubOutput = true;
    }
  }
  return opts;
}

if (
  process.argv[1] &&
  resolve(fileURLToPath(import.meta.url)) === resolve(process.argv[1])
) {
  const opts = parseArgs(process.argv.slice(2));
  const scope = resolveScope(opts);
  console.log(JSON.stringify(scope, null, 2));

  if (opts.githubOutput && process.env.GITHUB_OUTPUT) {
    const safeReason = String(scope.reason).replace(/[\r\n]+/g, " ");
    const lines = [
      `frontend=${scope.frontend}`,
      `rust=${scope.rust}`,
      `playwright=${scope.playwright}`,
      `windows_check=${scope.windows_check}`,
      `needs_review=${scope.needs_review}`,
      `reason=${safeReason}`,
    ];
    appendFileSync(process.env.GITHUB_OUTPUT, `${lines.join("\n")}\n`, "utf8");
  }
}
