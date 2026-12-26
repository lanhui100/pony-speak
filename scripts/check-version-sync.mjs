#!/usr/bin/env node
// Single source of truth for the app version across the four version files.
// Usage: node scripts/check-version-sync.mjs [--tag vX.Y.Z]
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "..",
);

function fail(errors) {
  for (const error of errors) {
    console.error(`::error::${error}`);
  }
  process.exit(1);
}

function readRequired(relPath) {
  const absPath = path.join(repoRoot, relPath);
  if (!fs.existsSync(absPath)) {
    fail([`版本文件缺失: ${relPath}`]);
  }
  return fs.readFileSync(absPath, "utf8");
}

function parseJsonVersion(relPath) {
  const text = readRequired(relPath);
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch (error) {
    fail([`无法解析 ${relPath}: ${error.message}`]);
  }
  const version = parsed?.version;
  if (typeof version !== "string" || version.trim() === "") {
    fail([`${relPath} 缺少字符串类型的 version 字段`]);
  }
  return version.trim();
}

function parseCargoPackageVersion() {
  const relPath = "src-tauri/Cargo.toml";
  const lines = readRequired(relPath).split(/\r?\n/);
  let inPackage = false;
  for (const raw of lines) {
    const line = raw.trim();
    if (/^\[.*\]$/.test(line)) {
      inPackage = line === "[package]";
      continue;
    }
    if (!inPackage) continue;
    const match = line.match(/^version\s*=\s*"([^"]+)"/);
    if (match) return match[1].trim();
  }
  fail([`无法从 ${relPath} 的 [package] 块解析 version`]);
}

function parseCargoLockRootVersion() {
  const relPath = "src-tauri/Cargo.lock";
  const lines = readRequired(relPath).split(/\r?\n/);
  const entries = [];
  let current = null;
  for (const raw of lines) {
    const line = raw.trim();
    if (line === "[[package]]") {
      if (current) entries.push(current);
      current = { name: null, version: null };
      continue;
    }
    if (line.startsWith("[")) {
      if (current) {
        entries.push(current);
        current = null;
      }
      continue;
    }
    if (!current) continue;
    const nameMatch = line.match(/^name\s*=\s*"([^"]*)"$/);
    if (nameMatch) current.name = nameMatch[1];
    const versionMatch = line.match(/^version\s*=\s*"([^"]*)"$/);
    if (versionMatch) current.version = versionMatch[1];
  }
  if (current) entries.push(current);

  const roots = entries.filter((entry) => entry.name === "pony-speak");
  if (roots.length !== 1) {
    fail([
      `无法从 ${relPath} 唯一定位 name = "pony-speak" 的根包条目（找到 ${roots.length} 个）`,
    ]);
  }
  const version = roots[0].version;
  if (typeof version !== "string" || version.trim() === "") {
    fail([`${relPath} 中 pony-speak 条目缺少 version`]);
  }
  return version.trim();
}

function parseArgs(argv) {
  let tag = null;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--tag") {
      const value = argv[++i];
      if (!value) fail(["--tag 需要一个 vX.Y.Z 参数"]);
      tag = value;
      continue;
    }
    fail([`未知参数: ${arg}`]);
  }
  return { tag };
}

const { tag } = parseArgs(process.argv.slice(2));

const versions = {
  "package.json": parseJsonVersion("package.json"),
  "src-tauri/tauri.conf.json": parseJsonVersion("src-tauri/tauri.conf.json"),
  "src-tauri/Cargo.toml": parseCargoPackageVersion(),
  "src-tauri/Cargo.lock": parseCargoLockRootVersion(),
};

const errors = [];
const expected = versions["package.json"];
for (const [name, version] of Object.entries(versions)) {
  if (version !== expected) {
    errors.push(
      `版本不一致: package.json=${expected} 但与 ${name}=${version} 不同`,
    );
  }
}

if (tag !== null) {
  if (!/^v[0-9]+\.[0-9]+\.[0-9]+$/.test(tag)) {
    errors.push(`tag '${tag}' 不是合法的 vX.Y.Z 形式`);
  } else if (tag !== `v${expected}`) {
    errors.push(`tag ${tag} 与版本 v${expected} 不一致`);
  }
}

if (errors.length > 0) {
  fail(errors);
}

console.log(
  `version sync OK: package.json=${versions["package.json"]} tauri.conf.json=${versions["src-tauri/tauri.conf.json"]} Cargo.toml=${versions["src-tauri/Cargo.toml"]} Cargo.lock=${versions["src-tauri/Cargo.lock"]}`,
);
if (tag !== null) {
  console.log(`tag verified: ${tag}`);
}
