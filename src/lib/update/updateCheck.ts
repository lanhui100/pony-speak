/**
 * GitHub Releases latest version check & local cache layer.
 * Modeled after pony-agent's update-check module:
 * - Treats network responses and localStorage cache as untrusted input.
 * - Always constructs release URLs from validated semver tags (never trusts remote html_url).
 * - Uses an 8s AbortController timeout covering both fetch and JSON body parsing.
 * - No automatic retries or setInterval timers; auto-check runs once per 24h on startup.
 */

export const GITHUB_OWNER = "lanhui100";
export const GITHUB_REPO = "pony-speak";
export const RELEASES_LATEST_URL = `https://api.github.com/repos/${GITHUB_OWNER}/${GITHUB_REPO}/releases/latest`;

/** Minimum interval between automatic background update checks (24 hours). */
export const UPDATE_CHECK_MIN_INTERVAL_MS = 24 * 60 * 60 * 1000;
/** Timeout covering both network fetch and JSON body read. */
export const UPDATE_CHECK_TIMEOUT_MS = 8_000;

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

interface GitHubLatestReleasePayload {
  tag_name?: unknown;
  name?: unknown;
  published_at?: unknown;
}

function toFiniteMs(value: unknown): number | null {
  if (typeof value !== "string") {
    return null;
  }
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) ? parsed : null;
}

/** Fetch and validate the latest GitHub release metadata. */
export async function fetchLatestRelease(
  fetchImpl: typeof fetch = fetch,
): Promise<AppReleaseInfo> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), UPDATE_CHECK_TIMEOUT_MS);

  try {
    let response: Response;
    try {
      response = await fetchImpl(RELEASES_LATEST_URL, {
        method: "GET",
        headers: { Accept: "application/vnd.github+json" },
        credentials: "omit",
        cache: "no-store",
        signal: controller.signal,
      });
    } catch (error) {
      if (controller.signal.aborted) {
        throw new UpdateCheckError(
          "timeout",
          "update check aborted by timeout",
        );
      }
      throw new UpdateCheckError(
        "network",
        `update check fetch failed: ${String(error)}`,
      );
    }

    if (response.status === 404) {
      throw new UpdateCheckError("unpublished", "repository has no releases");
    }
    if (response.status === 403) {
      throw new UpdateCheckError(
        "rate-limited",
        `github api rate limited (${response.status})`,
      );
    }
    if (!response.ok) {
      throw new UpdateCheckError(
        "http-error",
        `unexpected status ${response.status}`,
      );
    }

    let payload: GitHubLatestReleasePayload;
    try {
      payload = (await response.json()) as GitHubLatestReleasePayload;
    } catch (error) {
      if (controller.signal.aborted) {
        throw new UpdateCheckError(
          "timeout",
          "release body read aborted by timeout",
        );
      }
      if (error instanceof TypeError) {
        throw new UpdateCheckError(
          "network",
          `release body read failed: ${String(error)}`,
        );
      }
      throw new UpdateCheckError(
        "malformed",
        `release payload is not json: ${String(error)}`,
      );
    }

    if (payload === null || typeof payload !== "object") {
      throw new UpdateCheckError(
        "malformed",
        "release payload is not an object",
      );
    }

    const tagName =
      typeof payload.tag_name === "string" ? payload.tag_name : null;
    if (!tagName || parseVersionTag(tagName) === null) {
      throw new UpdateCheckError(
        "malformed",
        `release tag is missing or malformed: ${String(payload.tag_name)}`,
      );
    }

    return {
      tagName,
      name:
        typeof payload.name === "string" && payload.name.trim().length > 0
          ? payload.name
          : null,
      publishedAtMs: toFiniteMs(payload.published_at),
    };
  } finally {
    clearTimeout(timer);
  }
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
