import type { ErrorLogEntry, NoticeLevel } from "@/bindings";

export interface NoticeDiagnosticInput {
  version?: string | null;
  level: NoticeLevel;
  title: string;
  explanation?: string;
  detail?: string | null;
  timestamp?: string;
}

export function formatNoticeDiagnostic({
  version,
  level,
  title,
  explanation,
  detail,
  timestamp = new Date().toISOString(),
}: NoticeDiagnosticInput): string {
  const versionTag = version ? `v${version}` : "unknown";
  const lines = [
    `Pony Speak ${versionTag} | ${level.toUpperCase()} | ${timestamp}`,
    `Title: ${title}`,
  ];
  if (explanation?.trim()) {
    lines.push(`Explanation: ${explanation.trim()}`);
  }
  if (detail?.trim()) {
    lines.push(`Detail: ${detail.trim()}`);
  }
  return lines.join("\n");
}

export function formatErrorLogsDiagnostic({
  version,
  entries,
  timestamp = new Date().toISOString(),
}: {
  version?: string | null;
  entries: Pick<ErrorLogEntry, "timestamp" | "level" | "target" | "message">[];
  timestamp?: string;
}): string {
  const versionTag = version ? `v${version}` : "unknown";
  const header = `Pony Speak ${versionTag} | Error Logs (${entries.length}) | ${timestamp}`;
  if (entries.length === 0) {
    return header;
  }
  const body = entries.map(
    (entry) =>
      `[${entry.timestamp}] [${entry.level}] [${entry.target}] ${entry.message}`,
  );
  return [header, ...body].join("\n");
}

export function shortLogTarget(target: string): string {
  const trimmed = target.trim();
  if (!trimmed) return "";
  const parts = trimmed.split("::");
  return parts[parts.length - 1] || trimmed;
}
