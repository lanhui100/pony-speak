// Standalone assert check (no JS unit-test runner in this repo). Run with:
//   bun src/lib/update/updateCheck.test.ts
import assert from "node:assert";
import {
  buildReleasePageUrl,
  isNewerVersion,
  loadUpdateCache,
  normalizeTagName,
  parseVersionTag,
  saveUpdateCache,
  UPDATE_CHECK_STORAGE_KEY,
} from "./updateCheck";

class MemoryStorage implements Storage {
  private map = new Map<string, string>();
  get length(): number {
    return this.map.size;
  }
  clear(): void {
    this.map.clear();
  }
  getItem(key: string): string | null {
    return this.map.get(key) ?? null;
  }
  key(index: number): string | null {
    return Array.from(this.map.keys())[index] ?? null;
  }
  removeItem(key: string): void {
    this.map.delete(key);
  }
  setItem(key: string, value: string): void {
    this.map.set(key, value);
  }
}

// 1. Semver parsing (strict vX.Y.Z / X.Y.Z, fail-closed on prerelease/malformed)
assert.deepStrictEqual(parseVersionTag("v0.10.7"), [0, 10, 7]);
assert.deepStrictEqual(parseVersionTag("0.10.7"), [0, 10, 7]);
assert.strictEqual(parseVersionTag("v0.10.7-beta.1"), null);
assert.strictEqual(parseVersionTag("not-a-version"), null);
assert.strictEqual(parseVersionTag(null), null);

// 2. Version comparison
assert.strictEqual(isNewerVersion("v0.10.7", "0.10.6"), true);
assert.strictEqual(isNewerVersion("v1.0.0", "0.10.6"), true);
assert.strictEqual(isNewerVersion("v0.10.6", "0.10.6"), false);
assert.strictEqual(isNewerVersion("v0.10.5", "0.10.6"), false);
assert.strictEqual(isNewerVersion("v0.10.7-rc.1", "0.10.6"), false);

// 3. Constructive release URL
assert.strictEqual(
  buildReleasePageUrl("v0.10.7"),
  "https://github.com/lanhui100/pony-speak/releases/tag/v0.10.7",
);
assert.strictEqual(buildReleasePageUrl("https://evil.example/v1"), null);

// 3b. Updater manifest versions (bare X.Y.Z) normalize to the v-prefixed tag
assert.strictEqual(normalizeTagName("0.12.4"), "v0.12.4");
assert.strictEqual(normalizeTagName("v0.12.4"), "v0.12.4");
assert.strictEqual(normalizeTagName("0.12.4-beta.1"), null);
assert.strictEqual(normalizeTagName(undefined), null);

// 4. Cache round-trip and defensive rejection
const storage = new MemoryStorage();
saveUpdateCache(
  {
    checkedAtMs: 1700000000000,
    release: {
      tagName: "v0.10.7",
      name: "v0.10.7",
      publishedAtMs: 1700000000000,
    },
  },
  storage,
);
assert.strictEqual(loadUpdateCache(storage)?.release?.tagName, "v0.10.7");

storage.setItem(
  UPDATE_CHECK_STORAGE_KEY,
  JSON.stringify({ checkedAtMs: 123, release: { tagName: "bad" } }),
);
assert.strictEqual(loadUpdateCache(storage), null);

console.log("updateCheck: all assertions passed");
