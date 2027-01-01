#!/usr/bin/env node
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, "..");

const WORKFLOW_DIR = path.join(repoRoot, ".github", "workflows");
const WORKFLOW_FILES = {
  build: "build.yml",
  mainBuild: "main-build.yml",
  release: "release.yml",
  prReview: "pr-review.yml",
};

function readWorkflow(filename) {
  const fullPath = path.join(WORKFLOW_DIR, filename);
  assert.ok(
    fs.existsSync(fullPath),
    `Missing workflow file: .github/workflows/${filename}`,
  );
  return fs.readFileSync(fullPath, "utf8").replace(/\r\n/g, "\n");
}

function isCommentLine(line) {
  return /^\s*#/.test(line);
}

/**
 * Strip full-line YAML comments and trailing inline comments preceded by whitespace.
 * Preserves `#` inside single/double quotes when not followed by unquoted comment text.
 */
function stripComments(text) {
  return text
    .split("\n")
    .filter((line) => !isCommentLine(line))
    .map((line) => {
      let inSingle = false;
      let inDouble = false;
      for (let i = 0; i < line.length; i += 1) {
        const ch = line[i];
        const prev = i > 0 ? line[i - 1] : "";
        if (ch === "'" && !inDouble) {
          inSingle = !inSingle;
        } else if (ch === '"' && !inSingle && prev !== "\\") {
          inDouble = !inDouble;
        } else if (
          ch === "#" &&
          !inSingle &&
          !inDouble &&
          (i === 0 || /\s/.test(prev))
        ) {
          return line.slice(0, i).trimEnd();
        }
      }
      return line;
    })
    .join("\n");
}

function getIndent(line) {
  const match = line.match(/^(\s*)/);
  return match ? match[1].length : 0;
}

/**
 * Extract a top-level YAML block (indent 0) by key name.
 */
function getTopLevelBlock(raw, key) {
  const lines = raw.split("\n");
  const headerRe = new RegExp(`^${escapeRegExp(key)}\\s*:`);
  let start = -1;
  for (let i = 0; i < lines.length; i += 1) {
    if (headerRe.test(lines[i])) {
      start = i;
      break;
    }
  }
  assert.notEqual(start, -1, `Could not find top-level key "${key}:"`);
  let end = lines.length;
  for (let i = start + 1; i < lines.length; i += 1) {
    const line = lines[i];
    if (line.trim() === "" || isCommentLine(line)) continue;
    if (getIndent(line) === 0) {
      end = i;
      break;
    }
  }
  return lines.slice(start, end).join("\n");
}

/**
 * Extract a job block under top-level `jobs:` by job id.
 */
function getJobBlock(raw, jobId) {
  const jobsBlock = getTopLevelBlock(raw, "jobs");
  const lines = jobsBlock.split("\n");
  const headerRe = new RegExp(`^(\\s+)${escapeRegExp(jobId)}\\s*:`);
  let start = -1;
  let jobIndent = -1;
  for (let i = 1; i < lines.length; i += 1) {
    const m = lines[i].match(headerRe);
    if (m) {
      start = i;
      jobIndent = m[1].length;
      break;
    }
  }
  assert.notEqual(start, -1, `Could not find job "${jobId}" under jobs:`);
  let end = lines.length;
  for (let i = start + 1; i < lines.length; i += 1) {
    const line = lines[i];
    if (line.trim() === "" || isCommentLine(line)) continue;
    if (getIndent(line) <= jobIndent) {
      end = i;
      break;
    }
  }
  return lines.slice(start, end).join("\n");
}

/**
 * Extract a nested YAML mapping/scalar block inside an already-sliced block.
 */
function getNestedBlock(block, key) {
  const lines = block.split("\n");
  const headerRe = new RegExp(`^(\\s+)${escapeRegExp(key)}\\s*:`);
  let start = -1;
  let keyIndent = -1;
  for (let i = 0; i < lines.length; i += 1) {
    const m = lines[i].match(headerRe);
    if (m) {
      start = i;
      keyIndent = m[1].length;
      break;
    }
  }
  if (start === -1) return null;
  let end = lines.length;
  for (let i = start + 1; i < lines.length; i += 1) {
    const line = lines[i];
    if (line.trim() === "" || isCommentLine(line)) continue;
    if (getIndent(line) <= keyIndent) {
      end = i;
      break;
    }
  }
  return lines.slice(start, end).join("\n");
}

/**
 * Split a job's `steps:` block into individual step strings.
 */
function getSteps(jobBlock) {
  const stepsBlock = getNestedBlock(jobBlock, "steps");
  if (!stepsBlock) return [];
  const lines = stepsBlock.split("\n");
  let stepIndent = -1;
  const starts = [];
  for (let i = 1; i < lines.length; i += 1) {
    const line = lines[i];
    if (line.trim() === "" || isCommentLine(line)) continue;
    const m = line.match(/^(\s+)-\s/);
    if (m) {
      const indent = m[1].length;
      if (stepIndent === -1) stepIndent = indent;
      if (indent === stepIndent) {
        starts.push(i);
      }
    }
  }
  const steps = [];
  for (let s = 0; s < starts.length; s += 1) {
    const from = starts[s];
    const to = s + 1 < starts.length ? starts[s + 1] : lines.length;
    steps.push(lines.slice(from, to).join("\n"));
  }
  return steps;
}

function getStepName(stepBlock) {
  const m =
    stepBlock.match(/^\s*-\s*name\s*:\s*['"]?(.+?)['"]?\s*$/m) ||
    stepBlock.match(/^\s+name\s*:\s*['"]?(.+?)['"]?\s*$/m);
  return m ? m[1].trim() : "";
}

function escapeRegExp(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function assertYamlBoolKey(block, key, expectedBool, context) {
  const cleaned = stripComments(block);
  const re = new RegExp(
    `^\\s*${escapeRegExp(key)}\\s*:\\s*(true|false)\\s*$`,
    "im",
  );
  const match = cleaned.match(re);
  assert.ok(match, `${context}: missing "${key}: ${expectedBool}"`);
  assert.equal(
    match[1].toLowerCase(),
    String(expectedBool),
    `${context}: expected "${key}: ${expectedBool}", got "${match[1]}"`,
  );
}

function assertPermission(permissionsBlock, scope, level, context) {
  assert.ok(permissionsBlock, `${context}: missing permissions: block`);
  const cleaned = stripComments(permissionsBlock);
  const re = new RegExp(
    `^\\s*${escapeRegExp(scope)}\\s*:\\s*${escapeRegExp(level)}\\s*$`,
    "m",
  );
  assert.match(
    cleaned,
    re,
    `${context}: permissions must include "${scope}: ${level}"`,
  );
}

function runTest(name, fn) {
  fn();
  console.log(`PASS: ${name}`);
}

const workflows = {
  build: readWorkflow(WORKFLOW_FILES.build),
  mainBuild: readWorkflow(WORKFLOW_FILES.mainBuild),
  release: readWorkflow(WORKFLOW_FILES.release),
  prReview: readWorkflow(WORKFLOW_FILES.prReview),
};

// ============================================================================
// 5. Security & YAML baseline checks (run first to guarantee structural sanity)
// ============================================================================

runTest("All 4 workflows have no tab indentation", () => {
  for (const [label, content] of Object.entries(workflows)) {
    assert.equal(
      /^\t/m.test(content),
      false,
      `${WORKFLOW_FILES[label]} must not contain leading tab indentation`,
    );
  }
});

runTest("pr-review.yml auto-merge job does not use actions/checkout", () => {
  const autoMergeJob = getJobBlock(workflows.prReview, "auto-merge");
  const cleaned = stripComments(autoMergeJob);
  assert.doesNotMatch(
    cleaned,
    /actions\/checkout\b/,
    "pr-review.yml auto-merge job must NOT contain actions/checkout",
  );
});

runTest(
  "release.yml publish-release retains draft check and public/latest verification step",
  () => {
    const publishReleaseJob = getJobBlock(workflows.release, "publish-release");
    const cleaned = stripComments(publishReleaseJob);
    assert.match(
      cleaned,
      /draft["']?\s*!=\s*["']?true["']?/,
      'release.yml publish-release must reject when draft != "true"',
    );
    const steps = getSteps(publishReleaseJob);
    const verifyStep = steps.find(
      (s) =>
        getStepName(s) ===
        "Verify published release is public and points latest at this tag",
    );
    assert.ok(
      verifyStep,
      'release.yml publish-release must retain step "Verify published release is public and points latest at this tag"',
    );
  },
);

// ============================================================================
// 1. Optimization 1: Fix sccache cross-tag cache invalidation
// ============================================================================

runTest(
  "main-build.yml build job calls build.yml with use-sccache: true and no-cache: true",
  () => {
    const buildJob = getJobBlock(workflows.mainBuild, "build");
    const cleanedJob = stripComments(buildJob);
    assert.match(
      cleanedJob,
      /^\s+uses\s*:\s*\.\/\.github\/workflows\/build\.yml\s*$/m,
      "main-build.yml build job must call ./.github/workflows/build.yml",
    );
    const withBlock = getNestedBlock(buildJob, "with");
    assert.ok(withBlock, "main-build.yml build job must define a with: block");
    assertYamlBoolKey(
      withBlock,
      "use-sccache",
      true,
      "main-build.yml build.with",
    );
    assertYamlBoolKey(withBlock, "no-cache", true, "main-build.yml build.with");
  },
);

runTest(
  "release.yml publish-tauri job calls build.yml with no-cache: true and use-sccache: true",
  () => {
    const publishTauriJob = getJobBlock(workflows.release, "publish-tauri");
    const cleanedJob = stripComments(publishTauriJob);
    assert.match(
      cleanedJob,
      /^\s+uses\s*:\s*\.\/\.github\/workflows\/build\.yml\s*$/m,
      "release.yml publish-tauri job must call ./.github/workflows/build.yml",
    );
    const withBlock = getNestedBlock(publishTauriJob, "with");
    assert.ok(
      withBlock,
      "release.yml publish-tauri job must define a with: block",
    );
    assertYamlBoolKey(
      withBlock,
      "no-cache",
      true,
      "release.yml publish-tauri.with",
    );
    assertYamlBoolKey(
      withBlock,
      "use-sccache",
      true,
      "release.yml publish-tauri.with",
    );
  },
);

runTest(
  "build.yml sccache enable step sets required sccache and rustc env vars",
  () => {
    const jobsBlock = getTopLevelBlock(workflows.build, "jobs");
    const allSteps = [];
    for (const match of jobsBlock.matchAll(/^  ([A-Za-z0-9_-]+)\s*:/gm)) {
      const job = getJobBlock(workflows.build, match[1]);
      allSteps.push(...getSteps(job));
    }
    const sccacheStep =
      allSteps.find((s) =>
        /Enable sccache for Rust compilation/i.test(getStepName(s)),
      ) || allSteps.find((s) => /SCCACHE_GHA_ENABLED/.test(stripComments(s)));
    assert.ok(
      sccacheStep,
      'build.yml must contain an "Enable sccache for Rust compilation" step',
    );
    const cleaned = stripComments(sccacheStep);
    const requiredEnv = [
      /SCCACHE_GHA_ENABLED=true\b/,
      /SCCACHE_SKIP_CACHE_CHECK=1\b/,
      /SCCACHE_IGNORE_SERVER_IO_ERROR=1\b/,
      /RUSTC_WRAPPER=sccache\b/,
      /CARGO_INCREMENTAL=0\b/,
    ];
    for (const re of requiredEnv) {
      assert.match(cleaned, re, `build.yml sccache step must set ${re}`);
    }
  },
);

// ============================================================================
// 2. Optimization 2: Native C/C++ and Windows build tool caching
// ============================================================================

runTest(
  "build.yml configures CMake sccache launcher and parallel level when use-sccache is enabled",
  () => {
    const jobsBlock = getTopLevelBlock(workflows.build, "jobs");
    const allSteps = [];
    for (const match of jobsBlock.matchAll(/^  ([A-Za-z0-9_-]+)\s*:/gm)) {
      const job = getJobBlock(workflows.build, match[1]);
      allSteps.push(...getSteps(job));
    }
    const sccacheSteps = allSteps.filter(
      (s) =>
        /use-sccache/.test(stripComments(s)) ||
        /Enable sccache for Rust compilation/i.test(getStepName(s)) ||
        /SCCACHE_GHA_ENABLED/.test(stripComments(s)),
    );
    assert.ok(
      sccacheSteps.length > 0,
      "build.yml must have a step gated on use-sccache",
    );
    const combined = sccacheSteps.map(stripComments).join("\n");
    assert.match(
      combined,
      /CMAKE_C_COMPILER_LAUNCHER=sccache\b/,
      "build.yml must set CMAKE_C_COMPILER_LAUNCHER=sccache when use-sccache is enabled",
    );
    assert.match(
      combined,
      /CMAKE_CXX_COMPILER_LAUNCHER=sccache\b/,
      "build.yml must set CMAKE_CXX_COMPILER_LAUNCHER=sccache when use-sccache is enabled",
    );
    assert.match(
      combined,
      /CMAKE_BUILD_PARALLEL_LEVEL=\S+/,
      "build.yml must set CMAKE_BUILD_PARALLEL_LEVEL=<value> when use-sccache is enabled",
    );
  },
);

runTest(
  "build.yml caches vcpkg SPIRV-Headers on Windows x64 and skips install on cache hit",
  () => {
    const jobsBlock = getTopLevelBlock(workflows.build, "jobs");
    const allSteps = [];
    for (const match of jobsBlock.matchAll(/^  ([A-Za-z0-9_-]+)\s*:/gm)) {
      const job = getJobBlock(workflows.build, match[1]);
      allSteps.push(...getSteps(job));
    }

    const cacheStep = allSteps.find((s) => {
      const cleaned = stripComments(s);
      return (
        /uses\s*:\s*actions\/cache@v4\b/.test(cleaned) &&
        /vcpkg-spirv-headers-x64-windows/.test(cleaned)
      );
    });
    assert.ok(
      cacheStep,
      "build.yml must use actions/cache@v4 with key containing vcpkg-spirv-headers-x64-windows",
    );

    const installStep = allSteps.find((s) =>
      /vcpkg\s+install\s+spirv-headers:x64-windows\b/i.test(stripComments(s)),
    );
    assert.ok(
      installStep,
      "build.yml must have a step running vcpkg install spirv-headers:x64-windows",
    );

    const installCleaned = stripComments(installStep);
    const installIdx = installCleaned.search(
      /vcpkg\s+install\s+spirv-headers:x64-windows\b/i,
    );
    const preInstall = installCleaned.slice(0, installIdx);

    assert.match(
      preInstall,
      /cache-hit/i,
      "SPIRV-Headers install step must check cache-hit before running vcpkg install",
    );
    assert.match(
      preInstall,
      /(spirv\.h|SPIRV-HeadersConfig\.cmake|\.h\b|\.cmake\b)/i,
      "SPIRV-Headers install step must verify header or CMake config existence before skipping/installing",
    );
    assert.match(
      preInstall,
      /(Test-Path|test\s+-[ef]|if\s)/i,
      "SPIRV-Headers install step must guard vcpkg install with a conditional check",
    );
  },
);

runTest(
  "build.yml caches Tauri bundling tools directory on Windows only",
  () => {
    const jobsBlock = getTopLevelBlock(workflows.build, "jobs");
    const allSteps = [];
    for (const match of jobsBlock.matchAll(/^  ([A-Za-z0-9_-]+)\s*:/gm)) {
      const job = getJobBlock(workflows.build, match[1]);
      allSteps.push(...getSteps(job));
    }

    const tauriToolsCacheStep = allSteps.find((s) => {
      const cleaned = stripComments(s);
      const hasCacheV4 = /uses\s*:\s*actions\/cache@v4\b/.test(cleaned);
      const pathBlock = getNestedBlock(s, "with") || s;
      const pathCleaned = stripComments(pathBlock);
      return (
        hasCacheV4 && /AppData/i.test(pathCleaned) && /tauri/i.test(pathCleaned)
      );
    });
    assert.ok(
      tauriToolsCacheStep,
      "build.yml must use actions/cache@v4 to cache the Windows Tauri tools directory (path containing AppData and tauri)",
    );

    const ifLineMatch = stripComments(tauriToolsCacheStep).match(
      /^\s*(?:-\s*)?if\s*:\s*(.+)$/m,
    );
    assert.ok(
      ifLineMatch,
      "Windows Tauri tools cache step must define an if: condition",
    );
    const cond = ifLineMatch[1];
    assert.match(
      cond,
      /!inputs\.no-cache\s*\|\|\s*inputs\.use-sccache/,
      'Windows Tauri tools cache step if: condition must include "!inputs.no-cache || inputs.use-sccache"',
    );
    assert.match(
      cond,
      /(runner\.os\s*==\s*['"]Windows['"]|windows)/i,
      "Windows Tauri tools cache step if: condition must be restricted to Windows",
    );
  },
);

// ============================================================================
// 3. Optimization 3: Eliminate Wait required checks idle wait
// ============================================================================

runTest("main-build.yml top-level on: includes workflow_dispatch:", () => {
  const onBlock = stripComments(getTopLevelBlock(workflows.mainBuild, "on"));
  assert.match(
    onBlock,
    /^\s+workflow_dispatch\s*:/m,
    "main-build.yml top-level on: must include workflow_dispatch:",
  );
});

runTest(
  "pr-review.yml auto-merge has permissions, token fallback, and best-effort workflow dispatch",
  () => {
    const autoMergeJob = getJobBlock(workflows.prReview, "auto-merge");
    const permissions = getNestedBlock(autoMergeJob, "permissions");
    assertPermission(
      permissions,
      "actions",
      "write",
      "pr-review.yml auto-merge",
    );
    assertPermission(
      permissions,
      "contents",
      "write",
      "pr-review.yml auto-merge",
    );
    assertPermission(
      permissions,
      "pull-requests",
      "write",
      "pr-review.yml auto-merge",
    );

    const cleanedJob = stripComments(autoMergeJob);
    assert.match(
      cleanedJob,
      /\$\{\{\s*secrets\.AUTO_MERGE_TOKEN\s*\|\|\s*github\.token\s*\}\}/,
      "pr-review.yml auto-merge must support ${{ secrets.AUTO_MERGE_TOKEN || github.token }}",
    );

    for (const wf of [
      "code-quality.yml",
      "test.yml",
      "playwright.yml",
      "main-build.yml",
    ]) {
      const wfRe = new RegExp(
        `gh\\s+workflow\\s+run[^\\n]*${escapeRegExp(wf)}[^\\n]*--ref\\s+main\\b|${escapeRegExp(wf)}`,
      );
      assert.match(
        cleanedJob,
        wfRe,
        `pr-review.yml auto-merge must dispatch ${wf} with --ref main`,
      );
    }
    assert.match(
      cleanedJob,
      /gh\s+workflow\s+run/,
      "pr-review.yml auto-merge must call gh workflow run after direct merge",
    );
    assert.match(
      cleanedJob,
      /--ref\s+main\b/,
      "pr-review.yml auto-merge gh workflow run calls must pass --ref main",
    );
    assert.match(
      cleanedJob,
      /AUTO_MERGE_TOKEN/,
      "pr-review.yml auto-merge must guard fallback dispatch when custom AUTO_MERGE_TOKEN is not used",
    );
    assert.match(
      cleanedJob,
      /::warning::/,
      "pr-review.yml auto-merge must emit ::warning:: on individual workflow dispatch failure without failing the merge",
    );
  },
);

runTest(
  "release.yml wait-required-checks verifies main HEAD and idempotently dispatches missing workflows",
  () => {
    const waitJob = getJobBlock(workflows.release, "wait-required-checks");
    const permissions = getNestedBlock(waitJob, "permissions");
    assertPermission(
      permissions,
      "actions",
      "write",
      "release.yml wait-required-checks",
    );
    assertPermission(
      permissions,
      "contents",
      "read",
      "release.yml wait-required-checks",
    );
    assertPermission(
      permissions,
      "checks",
      "read",
      "release.yml wait-required-checks",
    );

    const cleaned = stripComments(waitJob);
    for (const checkName of ["code-quality", "rust-tests", "playwright"]) {
      assert.match(
        cleaned,
        new RegExp(escapeRegExp(checkName)),
        `release.yml wait-required-checks must reference required check "${checkName}"`,
      );
    }
    assert.match(
      cleaned,
      /not reported yet/i,
      'release.yml wait-required-checks must handle "not reported yet" checks',
    );
    assert.match(
      cleaned,
      /git\/ref\/heads\/main/,
      "release.yml wait-required-checks must query GitHub API git/ref/heads/main to verify TARGET_SHA equals main HEAD",
    );
    assert.match(
      cleaned,
      /TARGET_SHA/,
      "release.yml wait-required-checks must compare TARGET_SHA against main HEAD",
    );
    for (const wf of ["code-quality.yml", "test.yml", "playwright.yml"]) {
      assert.match(
        cleaned,
        new RegExp(escapeRegExp(wf)),
        `release.yml wait-required-checks must map missing check to ${wf}`,
      );
    }
    assert.match(
      cleaned,
      /gh\s+workflow\s+run[^\n]*--ref\s+main\b|gh\s+workflow\s+run[\s\S]*?--ref\s+main\b/,
      "release.yml wait-required-checks must call gh workflow run with --ref main",
    );
    // Idempotency guard: track dispatched workflows so each is triggered at most once.
    assert.match(
      cleaned,
      /(dispatched|DISPATCHED|already.*dispatch|trigger.*once|declare\s+-A)/i,
      "release.yml wait-required-checks must have an idempotency guard ensuring each workflow is dispatched at most once",
    );
  },
);

// ============================================================================
// 4. Optimization 4: MinIO mirror parallelization & atomic cutover
// ============================================================================

runTest(
  "release.yml Mirror release assets to MinIO uploads 4 assets in parallel and uploads latest.json after wait",
  () => {
    const publishReleaseJob = getJobBlock(workflows.release, "publish-release");
    const steps = getSteps(publishReleaseJob);
    const mirrorStep = steps.find((s) =>
      /Mirror release assets and manifest to MinIO/i.test(getStepName(s)),
    );
    assert.ok(
      mirrorStep,
      'release.yml must contain step "Mirror release assets and manifest to MinIO"',
    );

    const cleaned = stripComments(mirrorStep);
    const lines = cleaned.split("\n");

    // 4 binary/signature assets must be uploaded in background parallel subshells/commands
    const requiredAssets = [
      { label: "$exe", re: /"\$exe"|\$exe(?![.\w{])/ },
      { label: "${exe}.sig", re: /\$\{exe\}\.sig|\$exe\.sig/ },
      { label: "$msi", re: /"\$msi"|\$msi(?![.\w{])/ },
      { label: "${msi}.sig", re: /\$\{msi\}\.sig|\$msi\.sig/ },
    ];

    // Look for background `&` lines (excluding `&&` and redirections like `2>&1`)
    const hasTrailingBackgroundAmp = (line) => /(^|[^&>])&\s*$/.test(line);

    let lastAssetLineIdx = -1;
    for (const asset of requiredAssets) {
      const idx = lines.findIndex((line, i) => {
        if (!asset.re.test(line)) return false;
        // Either the line itself ends with `&`, or it is part of a block ending with `&` within 4 lines
        for (let j = i; j < Math.min(i + 5, lines.length); j += 1) {
          if (hasTrailingBackgroundAmp(lines[j])) return true;
          if (/^\s*(wait|fi|done)\b/.test(lines[j])) break;
        }
        return false;
      });
      assert.notEqual(
        idx,
        -1,
        `Mirror step must upload ${asset.label} in parallel (background '&')`,
      );
      if (idx > lastAssetLineIdx) lastAssetLineIdx = idx;
    }

    // Must collect PIDs and `wait` on them, aggregating exit codes
    assert.match(
      cleaned,
      /\$!/,
      "Mirror step must capture background upload PIDs using $!",
    );
    const waitLineIdx = lines.findIndex((line) => /\bwait\b/.test(line));
    assert.ok(
      waitLineIdx > lastAssetLineIdx,
      "Mirror step must call `wait` after launching parallel uploads",
    );
    assert.match(
      cleaned,
      /\b(failed|FAILED|status|rc|exit_code|upload_failed)\b/,
      "Mirror step must aggregate exit status from parallel wait calls",
    );

    // `latest.json` upload must appear strictly AFTER the wait + failure check
    const latestUploadIdx = lines.findIndex(
      (line, i) =>
        i > waitLineIdx &&
        /latest\.json/.test(line) &&
        /\b(mc\s+cp|aws\s+s3\s+cp|curl|put|upload|cp)\b/i.test(line),
    );
    assert.ok(
      latestUploadIdx > waitLineIdx,
      "Mirror step must upload latest.json strictly AFTER parallel uploads have finished `wait`",
    );

    // Fail-closed: ensure no latest.json upload happens BEFORE wait
    const earlyLatestUploadIdx = lines.findIndex(
      (line, i) =>
        i <= waitLineIdx &&
        /latest\.json/.test(line) &&
        /\b(mc\s+cp|aws\s+s3\s+cp|cp)\b/i.test(line),
    );
    assert.equal(
      earlyLatestUploadIdx,
      -1,
      "Mirror step must NOT upload latest.json before parallel binary/signature uploads complete",
    );

    // Ensure there is an exit/failure guard between wait and latest.json upload
    const betweenWaitAndLatest = lines
      .slice(waitLineIdx, latestUploadIdx)
      .join("\n");
    assert.match(
      betweenWaitAndLatest,
      /\bexit\s+[1-9]|\bexit\s+"?\$/i,
      "Mirror step must abort (exit non-zero) on any parallel upload failure before uploading latest.json",
    );
  },
);

console.log("release-pipeline: all assertions passed");
