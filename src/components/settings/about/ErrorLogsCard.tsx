import React, {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { useTranslation } from "react-i18next";
import { Check, Copy, FolderOpen, RefreshCw, Search } from "lucide-react";
import { commands, type ErrorLogEntry } from "@/bindings";
import {
  formatErrorLogsDiagnostic,
  shortLogTarget,
} from "@/components/notices/formatDiagnostic";
import { copyToClipboard } from "@/components/settings/history/clipboard";
import { notify } from "@/stores/noticeStore";
import { useUpdateStore } from "@/stores/updateStore";
import { SettingsGroup } from "../../ui/SettingsGroup";
import { SettingContainer } from "../../ui/SettingContainer";
import { Button } from "../../ui/Button";

type LevelFilter = "ALL" | "ERROR" | "WARN";

const FETCH_LIMIT = 100;

const getEntryKey = (entry: ErrorLogEntry): string =>
  `${entry.timestamp}|${entry.level}|${entry.target}|${entry.message}`;

export const ErrorLogsCard: React.FC = () => {
  const { t } = useTranslation();
  const currentVersion = useUpdateStore((s) => s.currentVersion);
  const [entries, setEntries] = useState<ErrorLogEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [levelFilter, setLevelFilter] = useState<LevelFilter>("ALL");
  const [query, setQuery] = useState("");
  const [copiedAll, setCopiedAll] = useState(false);
  const [copiedEntryKey, setCopiedEntryKey] = useState<string | null>(null);
  const mountedRef = useRef(true);
  const loadRequestIdRef = useRef(0);
  const copyAllTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const copyRowTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const loadLogs = useCallback(async () => {
    const requestId = ++loadRequestIdRef.current;
    setLoading(true);
    setError(null);
    try {
      const result = await commands.getRecentErrorLogs(FETCH_LIMIT, null);
      if (!mountedRef.current || requestId !== loadRequestIdRef.current) return;
      if (result.status === "ok") {
        setEntries(result.data);
      } else {
        setError(result.error);
      }
    } catch (err) {
      if (!mountedRef.current || requestId !== loadRequestIdRef.current) return;
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (mountedRef.current && requestId === loadRequestIdRef.current) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void loadLogs();
    return () => {
      mountedRef.current = false;
      if (copyAllTimerRef.current) clearTimeout(copyAllTimerRef.current);
      if (copyRowTimerRef.current) clearTimeout(copyRowTimerRef.current);
    };
  }, [loadLogs]);

  const filteredEntries = useMemo(() => {
    const normalizedQuery = query.trim().toLowerCase();
    return entries.filter((entry) => {
      if (levelFilter !== "ALL" && entry.level !== levelFilter) {
        return false;
      }
      if (!normalizedQuery) return true;
      return (
        entry.target.toLowerCase().includes(normalizedQuery) ||
        entry.message.toLowerCase().includes(normalizedQuery) ||
        entry.timestamp.toLowerCase().includes(normalizedQuery)
      );
    });
  }, [entries, levelFilter, query]);

  const handleCopyAll = async () => {
    if (filteredEntries.length === 0) return;
    const text = formatErrorLogsDiagnostic({
      version: currentVersion,
      entries: filteredEntries,
    });
    const ok = await copyToClipboard(text);
    if (!mountedRef.current) return;
    if (!ok) {
      notify({ title: t("settings.history.copyError") });
      return;
    }
    setCopiedAll(true);
    if (copyAllTimerRef.current) clearTimeout(copyAllTimerRef.current);
    copyAllTimerRef.current = setTimeout(() => {
      if (mountedRef.current) setCopiedAll(false);
    }, 2000);
  };

  const handleCopyEntry = async (entry: ErrorLogEntry) => {
    const key = getEntryKey(entry);
    const text = formatErrorLogsDiagnostic({
      version: currentVersion,
      entries: [entry],
    });
    const ok = await copyToClipboard(text);
    if (!mountedRef.current) return;
    if (!ok) {
      notify({ title: t("settings.history.copyError") });
      return;
    }
    setCopiedEntryKey(key);
    if (copyRowTimerRef.current) clearTimeout(copyRowTimerRef.current);
    copyRowTimerRef.current = setTimeout(() => {
      if (mountedRef.current) setCopiedEntryKey(null);
    }, 2000);
  };

  const handleOpenLogDir = async () => {
    try {
      const result = await commands.openLogDir();
      if (!mountedRef.current) return;
      if (result.status === "error") {
        setError(result.error);
      }
    } catch (err) {
      if (!mountedRef.current) return;
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const levelOptions: { id: LevelFilter; label: string }[] = [
    { id: "ALL", label: t("settings.diagnostics.filterAll") },
    { id: "ERROR", label: t("settings.diagnostics.filterError") },
    { id: "WARN", label: t("settings.diagnostics.filterWarn") },
  ];

  return (
    <SettingsGroup title={t("settings.diagnostics.title")}>
      <SettingContainer
        title={t("settings.diagnostics.errorLogsTitle")}
        description={t("settings.diagnostics.errorLogsDescription")}
        grouped={true}
        layout="stacked"
      >
        <div className="flex flex-col gap-2.5">
          {/* Controls bar */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div
              role="group"
              aria-label={t("settings.diagnostics.errorLogsTitle")}
              className="flex items-center gap-1 rounded-md border border-line bg-surface p-0.5"
            >
              {levelOptions.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setLevelFilter(opt.id)}
                  aria-pressed={levelFilter === opt.id}
                  className={`cursor-pointer rounded px-2 py-0.5 text-[11px] font-medium transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-logo-primary ${
                    levelFilter === opt.id
                      ? "bg-surface-control text-text"
                      : "text-ink-3 hover:text-ink-2"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <Button
                variant="secondary"
                size="sm"
                onClick={() => void loadLogs()}
                disabled={loading}
              >
                <span className="inline-flex items-center gap-1.5">
                  <RefreshCw
                    className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
                  />
                  {t("settings.diagnostics.refresh")}
                </span>
              </Button>

              <Button
                variant="secondary"
                size="sm"
                onClick={() => void handleCopyAll()}
                disabled={filteredEntries.length === 0}
              >
                <span className="inline-flex items-center gap-1.5">
                  {copiedAll ? (
                    <Check className="h-3.5 w-3.5" />
                  ) : (
                    <Copy className="h-3.5 w-3.5" />
                  )}
                  {copiedAll
                    ? t("settings.diagnostics.copied")
                    : t("settings.diagnostics.copyAll")}
                </span>
              </Button>

              <Button
                variant="ghost"
                size="sm"
                onClick={() => void handleOpenLogDir()}
              >
                <span className="inline-flex items-center gap-1.5">
                  <FolderOpen className="h-3.5 w-3.5" />
                  {t("settings.diagnostics.openFolder")}
                </span>
              </Button>
            </div>
          </div>

          {/* Search input */}
          <div className="relative">
            <Search
              aria-hidden="true"
              className="pointer-events-none absolute start-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-ink-3"
            />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={t("settings.diagnostics.searchPlaceholder")}
              aria-label={t("settings.diagnostics.searchPlaceholder")}
              className="h-8 w-full rounded-md border border-line bg-surface ps-8 pe-3 text-xs text-text placeholder:text-ink-3 focus:border-logo-primary focus:outline-none"
            />
          </div>

          {/* Log entries list */}
          {error ? (
            <div className="rounded-lg bg-error-wash px-3 py-2 text-xs text-error">
              {t("settings.diagnostics.loadError", { error })}
            </div>
          ) : loading && entries.length === 0 ? (
            <div className="rounded-lg border border-line bg-surface px-3 py-4 text-center text-xs text-ink-3">
              {t("settings.diagnostics.loading")}
            </div>
          ) : filteredEntries.length === 0 ? (
            <div className="rounded-lg border border-line bg-surface px-3 py-4 text-center text-xs text-ink-3">
              {entries.length === 0
                ? t("settings.diagnostics.empty")
                : t("settings.diagnostics.noMatches")}
            </div>
          ) : (
            <div className="max-h-64 divide-y divide-line overflow-y-auto rounded-lg border border-line bg-surface">
              {filteredEntries.map((entry, index) => {
                const isError = entry.level === "ERROR";
                const shortTarget = shortLogTarget(entry.target);
                const key = getEntryKey(entry);
                const isCopied = copiedEntryKey === key;
                return (
                  <div
                    key={`${entry.timestamp}-${entry.target}-${index}`}
                    className="space-y-1 px-3 py-2"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                        <span
                          className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                            isError
                              ? "bg-error-wash text-error"
                              : "bg-warning-wash text-warning"
                          }`}
                        >
                          {entry.level}
                        </span>
                        <span className="shrink-0 font-mono text-[10.5px] tabular-nums text-ink-3">
                          {entry.timestamp}
                        </span>
                        {shortTarget && (
                          <span
                            title={entry.target}
                            className="truncate font-mono text-[10.5px] text-ink-2"
                          >
                            {shortTarget}
                          </span>
                        )}
                      </div>
                      <button
                        type="button"
                        onClick={() => void handleCopyEntry(entry)}
                        aria-label={
                          isCopied
                            ? t("notices.copied")
                            : t("notices.copyDiagnostic")
                        }
                        title={
                          isCopied
                            ? t("notices.copied")
                            : t("notices.copyDiagnostic")
                        }
                        className="shrink-0 cursor-pointer rounded p-1 text-ink-3 transition-colors hover:bg-surface-control hover:text-text focus:outline-none focus-visible:ring-1 focus-visible:ring-logo-primary"
                      >
                        {isCopied ? (
                          <Check className="h-3 w-3 text-text" />
                        ) : (
                          <Copy className="h-3 w-3" />
                        )}
                      </button>
                    </div>
                    <p className="select-text whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed text-ink-2">
                      {entry.message}
                    </p>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </SettingContainer>
    </SettingsGroup>
  );
};
