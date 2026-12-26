import { GITHUB_OWNER, GITHUB_REPO } from "../../lib/update/updateCheck";

// Picks the NSIS installer URL out of Tauri's updater manifest (`latest.json`)
// so portable installs can send the user straight to the file they need to
// download rather than dumping them on the releases index.
//
// Because `latest.json` itself is unsigned (Tauri verifies the minisign
// signature only on the binary during `downloadAndInstall`), every URL from
// `rawJson` is validated against the canonical GitHub release download prefix
// before being handed to `openUrl()`.

export const PORTABLE_RELEASES_URL = `https://github.com/${GITHUB_OWNER}/${GITHUB_REPO}/releases/latest`;

const ALLOWED_DOWNLOAD_PREFIX = `/${GITHUB_OWNER}/${GITHUB_REPO}/releases/download/`;

function sanitizeDownloadUrl(raw: unknown): string | null {
  if (typeof raw !== "string" || raw.trim().length === 0) {
    return null;
  }
  try {
    const parsed = new URL(raw);
    if (
      parsed.protocol === "https:" &&
      parsed.hostname === "github.com" &&
      parsed.pathname.startsWith(ALLOWED_DOWNLOAD_PREFIX)
    ) {
      return parsed.toString();
    }
    return null;
  } catch {
    return null;
  }
}

export function resolvePortableInstallerUrl(
  rawJson: Record<string, unknown> | undefined,
  osPlatform: string,
  osArch: string,
): string {
  if (osPlatform !== "windows") return PORTABLE_RELEASES_URL;

  const platforms = rawJson?.platforms;
  if (!platforms || typeof platforms !== "object") return PORTABLE_RELEASES_URL;

  const entry = (platforms as Record<string, unknown>)[
    `windows-${osArch}-nsis`
  ];
  if (!entry || typeof entry !== "object") return PORTABLE_RELEASES_URL;

  const url = (entry as Record<string, unknown>).url;
  return sanitizeDownloadUrl(url) ?? PORTABLE_RELEASES_URL;
}
