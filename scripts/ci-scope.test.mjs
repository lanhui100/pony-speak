#!/usr/bin/env node
/**
 * Unit tests for scripts/ci-scope.mjs (fail-safe PR scope classifier).
 */
import assert from "node:assert/strict";
import { classifyChangedFiles, resolveScope } from "./ci-scope.mjs";

// 1. Docs-only PR skips heavy Rust, Playwright & LLM review suites.
{
  const s = classifyChangedFiles([
    "README.md",
    "docs/architecture/ci-gates.md",
  ]);
  assert.equal(s.frontend, false);
  assert.equal(s.rust, false);
  assert.equal(s.playwright, false);
  assert.equal(s.windows_check, false);
  assert.equal(s.needs_review, false);
}

// 1b. Agent governance files & skills ALWAYS require LLM review even though they are markdown.
{
  for (const file of [
    "AGENTS.md",
    "CLAUDE.md",
    "docs/AGENTS.md",
    "docs/agents.local.md",
    ".agents/skills/pr-review/SKILL.md",
    "docs/config.yaml",
  ]) {
    const s = classifyChangedFiles([file]);
    assert.equal(s.needs_review, true, `${file} must require review`);
  }
}

// 1c. Empty diff does not require LLM review.
{
  const s = classifyChangedFiles([]);
  assert.equal(s.needs_review, false);
}

// 2. Frontend-only PR triggers frontend + playwright + review, skips rust + windows_check.
{
  const s = classifyChangedFiles(["src/App.tsx", "src/styles/theme.css"]);
  assert.equal(s.frontend, true);
  assert.equal(s.rust, false);
  assert.equal(s.playwright, true);
  assert.equal(s.windows_check, false);
  assert.equal(s.needs_review, true);
}

// 3. Rust-only PR (including non-ASCII paths and build.rs) triggers rust + windows_check + review.
{
  const s = classifyChangedFiles([
    "src-tauri/src/actions.rs",
    "src-tauri/build.rs",
    "src-tauri/resources/中文测试.txt",
  ]);
  assert.equal(s.frontend, false);
  assert.equal(s.rust, true);
  assert.equal(s.playwright, false);
  assert.equal(s.windows_check, true);
  assert.equal(s.needs_review, true);
}

// 4. public/ assets and scripts/ci/ trigger respective scopes.
{
  const pub = classifyChangedFiles(["public/release-notes/v0.12.png"]);
  assert.equal(pub.playwright, true);
  assert.equal(pub.rust, false);
  assert.equal(pub.needs_review, true);

  const ciScript = classifyChangedFiles([
    "scripts/ci/stage-transcribe-libs.sh",
  ]);
  assert.equal(ciScript.rust, true);
  assert.equal(ciScript.windows_check, true);
  assert.equal(ciScript.needs_review, true);
}

// 5. Version/manifest change triggers both frontend & rust & review.
{
  const s = classifyChangedFiles(["package.json"]);
  assert.equal(s.frontend, true);
  assert.equal(s.rust, true);
  assert.equal(s.playwright, true);
  assert.equal(s.windows_check, true);
  assert.equal(s.needs_review, true);
}

// 6. Scope script self-modification triggers everything.
{
  const s = classifyChangedFiles(["scripts/ci-scope.mjs"]);
  assert.equal(s.frontend, true);
  assert.equal(s.rust, true);
  assert.equal(s.playwright, true);
  assert.equal(s.windows_check, true);
  assert.equal(s.needs_review, true);
}

// 7. Non-PR events ALWAYS run full scope (critical for push:main & release preflight P8).
for (const ev of ["push", "workflow_dispatch", "schedule", ""]) {
  const s = resolveScope({ eventName: ev, baseSha: "", headSha: "" });
  assert.equal(s.frontend, true, `event=${ev} must enable frontend`);
  assert.equal(s.rust, true, `event=${ev} must enable rust`);
  assert.equal(s.playwright, true, `event=${ev} must enable playwright`);
  assert.equal(s.windows_check, true, `event=${ev} must enable windows_check`);
  assert.equal(s.needs_review, true, `event=${ev} must enable needs_review`);
}

// 8. Missing or invalid SHAs on pull_request fail CLOSED to full scope.
{
  const missing = resolveScope({
    eventName: "pull_request",
    baseSha: "",
    headSha: "",
  });
  assert.equal(missing.rust, true);
  assert.equal(missing.playwright, true);
  assert.equal(missing.windows_check, true);
  assert.equal(missing.needs_review, true);

  const badSha = resolveScope({
    eventName: "pull_request",
    baseSha: "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
    headSha: "0000000000000000000000000000000000000001",
  });
  assert.equal(badSha.rust, true);
  assert.equal(badSha.playwright, true);
  assert.equal(badSha.windows_check, true);
  assert.equal(badSha.needs_review, true);
}

console.log("ci-scope: all assertions passed");
