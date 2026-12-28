/**
 * GitHub Releases latest version check & local cache layer.
 * Modeled after pony-agent's update-check module:
 * - Reads the updater manifest (`latest.json`) through Rust: GitHub serves
 *   release assets without CORS headers, so the webview cannot fetch it.
 * - Treats the manifest and localStorage cache as untrusted input.
 * - Always constructs release URLs from validated semver tags (never trusts remote html_url).
 * - Transient manifest failures are retried in Rust; auto-check runs once per 24h on startup.
 */

import { commands } from "@/bindings";

export const GITHUB_OWNER = "lanhui100";
export const GITHUB_REPO = "pony-speak";

/** Minimum interval between automatic background update checks (24 hours). */
export const UPDATE_CHECK_MIN_INTERVAL_MS = 24 * 60 * 60 * 1000;

export const UPDATE_CHECK_STORAGE_KEY = "pony-speak.update-check.v1";

const VERSION_TAG_PATTERN = /^[vV]?(\d+)\.(\d+)\.(\d+)$/;

export type UpdateStatus =
  | "idle"
  | "checking"
  | "up-to-date"
  | "available"
  | "unpublished"
  | "error";

export type SignedUpdateStatus =
  | "disabled"
  | "idle"
  | "checking"
  | "available"
  | "downloading"
  | "installing"
  | "pending-restart"
  | "relaunch-failed"
  | "error";

export interface AppReleaseInfo {
  tagName: string;
  name: string | null;
  publishedAtMs: number | null;
}

export interface UpdateCacheFile {
  checkedAtMs: number;
  release: AppReleaseInfo | null;
}

export type UpdateCheckErrorCode =
  | "unpublished"
  | "rate-limited"
  | "http-error"
  | "malformed"
  | "timeout"
  | "network";

export class UpdateCheckError extends Error {
  readonly code: UpdateCheckErrorCode;

  constructor(code: UpdateCheckErrorCode, message: string) {
    super(message);
    this.name = "UpdateCheckError";
    this.code = code;
  }
}

/** Parse a `vX.Y.Z` or `X.Y.Z` tag. Prereleases or malformed tags return null (fail-closed). */
export function parseVersionTag(tag: unknown): [number, number, number] | null {
  if (typeof tag !== "string") {
    return null;
  }
  const match = VERSION_TAG_PATTERN.exec(tag.trim());
  if (!match) {
    return null;
  }
  return [Number(match[1]), Number(match[2]), Number(match[3])];
}

/** Numeric triple semver comparison; returns false if either side cannot be parsed. */
export function isNewerVersion(candidate: string, current: string): boolean {
  const candidateTriple = parseVersionTag(candidate);
  const currentTriple = parseVersionTag(current);
  if (!candidateTriple || !currentTriple) {
    return false;
  }
  for (let i = 0; i < 3; i += 1) {
    if (candidateTriple[i] !== currentTriple[i]) {
      return candidateTriple[i] > currentTriple[i];
    }
  }
  return false;
}

/** Construct a canonical GitHub Release URL from a validated tag name. */
export function buildReleasePageUrl(tagName: unknown): string | null {
  if (parseVersionTag(tagName) === null) {
    return null;
  }
  const encodedTag = encodeURIComponent(String(tagName).trim());
  return `https://github.com/${GITHUB_OWNER}/${GITHUB_REPO}/releases/tag/${encodedTag}`;
}

interface UpdaterManifestPayload {
  version?: unknown;
  pub_date?: unknown;
}

function toFiniteMs(value: unknown): number | null {
  if (typeof value !== "string") {
    return null;
  }
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) ? parsed : null;
}

/** Normalize the manifest's bare `X.Y.Z` into the `vX.Y.Z` release tag. */
export function normalizeTagName(version: unknown): string | null {
  if (typeof version !== "string") {
    return null;
  }
  const trimmed = version.trim();
  if (parseVersionTag(trimmed) === null) {
    return null;
  }
  return /^[vV]/.test(trimmed) ? `v${trimmed.slice(1)}` : `v${trimmed}`;
}

const UPDATE_CHECK_ERROR_CODES: readonly UpdateCheckErrorCode[] = [
  "unpublished",
  "rate-limited",
  "http-error",
  "malformed",
  "timeout",
  "network",
];

/** Map a Rust manifest error (`code: detail`) onto a check error code. */
function toCheckError(message: string): UpdateCheckError {
  const [rawCode] = message.split(":", 1);
  const code =
    UPDATE_CHECK_ERROR_CODES.find(
      (candidate) => candidate === rawCode?.trim(),
    ) ?? "network";
  return new UpdateCheckError(code, `update manifest fetch failed: ${message}`);
}

/** Fetch and validate the latest release from the updater manifest (`latest.json`). */
export async function fetchLatestRelease(): Promise<AppReleaseInfo> {
  let result: Awaited<ReturnType<typeof commands.fetchLatestReleaseManifest>>;
  try {
    result = await commands.fetchLatestReleaseManifest();
  } catch (error) {
    throw new UpdateCheckError(
      "network",
      `update manifest fetch failed: ${String(error)}`,
    );
  }
  if (result.status === "error") {
    throw toCheckError(result.error);
  }

  let payload: UpdaterManifestPayload;
  try {
    payload = JSON.parse(result.data) as UpdaterManifestPayload;
  } catch (error) {
    throw new UpdateCheckError(
      "malformed",
      `update manifest is not json: ${String(error)}`,
    );
  }

  if (payload === null || typeof payload !== "object") {
    throw new UpdateCheckError(
      "malformed",
      "update manifest payload is not an object",
    );
  }

  const tagName = normalizeTagName(payload.version);
  if (tagName === null) {
    throw new UpdateCheckError(
      "malformed",
      `update manifest version is missing or malformed: ${String(payload.version)}`,
    );
  }

  return {
    tagName,
    name: null,
    publishedAtMs: toFiniteMs(payload.pub_date),
  };
}

function resolveStorage(explicit?: Storage | null): Storage | null {
  if (explicit !== undefined) {
    return explicit;
  }
  if (typeof window === "undefined") {
    return null;
  }
  try {
    return window.localStorage ?? null;
  } catch {
    return null;
  }
}

function sanitizeRelease(raw: unknown): AppReleaseInfo | null {
  if (typeof raw !== "object" || raw === null) {
    return null;
  }
  const record = raw as Record<string, unknown>;
  const tagName = record.tagName;
  if (parseVersionTag(tagName) === null) {
    return null;
  }
  return {
    tagName: String(tagName),
    name:
      typeof record.name === "string" && record.name.trim().length > 0
        ? record.name
        : null,
    publishedAtMs:
      typeof record.publishedAtMs === "number" &&
      Number.isFinite(record.publishedAtMs)
        ? record.publishedAtMs
        : null,
  };
}

export function loadUpdateCache(
  explicitStorage?: Storage | null,
): UpdateCacheFile | null {
  const storage = resolveStorage(explicitStorage);
  if (!storage) {
    return null;
  }
  let raw: string | null = null;
  try {
    raw = storage.getItem(UPDATE_CHECK_STORAGE_KEY);
  } catch {
    return null;
  }
  if (!raw) {
    return null;
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return null;
  }

  if (typeof parsed !== "object" || parsed === null) {
    return null;
  }

  const record = parsed as Record<string, unknown>;
  if (
    typeof record.checkedAtMs !== "number" ||
    !Number.isFinite(record.checkedAtMs)
  ) {
    return null;
  }

  const release =
    record.release === null ? null : sanitizeRelease(record.release);
  if (record.release !== null && release === null) {
    return null;
  }

  return { checkedAtMs: record.checkedAtMs, release };
}

export function saveUpdateCache(
  cache: UpdateCacheFile,
  explicitStorage?: Storage | null,
): void {
  const storage = resolveStorage(explicitStorage);
  if (!storage) {
    return;
  }
  try {
    storage.setItem(UPDATE_CHECK_STORAGE_KEY, JSON.stringify(cache));
  } catch {
    // Ignore storage quota / private mode failures.
  }
}
