import React, { useCallback, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Check, ChevronRight, Copy } from "lucide-react";
import {
  commands,
  events,
  type HistoryEntry,
  type HistoryUpdatePayload,
} from "@/bindings";
import { useOsType } from "@/hooks/useOsType";
import { useSettings } from "@/hooks/useSettings";
import { useModelStore } from "@/stores/modelStore";
import { notify } from "@/stores/noticeStore";
import {
  isRemoteAsrActive,
  resolveRemoteAsrModelName,
} from "@/lib/models/activeAsr";
import { useModelEntries } from "./settings/models/modelEntries";
import { GradeChip } from "./shared/GradeChip";
import { SettingsGroup } from "./ui/SettingsGroup";
import { HandsFreeMode } from "./settings/HandsFreeMode";
import { ShortcutInput } from "./settings/ShortcutInput";
import { AutoSendPace } from "./settings/AutoSendPace";
import { copyToClipboard } from "./settings/history/clipboard";
import { NoticeBadgeIcon } from "@/components/icons/NoticeBadgeIcon";
import { isPostProcessDegraded } from "@/components/settings/history/status";
import { formatDateTime } from "@/utils/dateFormat";

interface DictationHomeProps {
  onOpenHistory: () => void;
  onGoVoice: () => void;
}

const RECENT_LIMIT = 3;

export const DictationHome: React.FC<DictationHomeProps> = ({
  onOpenHistory,
  onGoVoice,
}) => {
  const { t, i18n } = useTranslation();
  const osType = useOsType();
  const { settings, getSetting } = useSettings();
  const currentModelId = useModelStore((s) => s.currentModel);
  const { facts, lists } = useModelEntries();

  const isLinux = osType === "linux";
  const handsFreeMode = Boolean(getSetting("hands_free_mode"));
  const remoteAsrEnabled = isRemoteAsrActive(settings);
  const remoteAsrModelName = resolveRemoteAsrModelName(
    settings?.remote_asr_model,
  );

  // Match strictly against currentModelId so a stale/unset selection never looks active.
  const activeEntry = remoteAsrEnabled
    ? null
    : (lists.yours.find((e) => e.id === currentModelId) ?? null);
  const activeGrade = activeEntry ? facts.overall(activeEntry.model) : null;
  const isModelReady = remoteAsrEnabled || Boolean(activeEntry);

  const [recentEntries, setRecentEntries] = useState<HistoryEntry[]>([]);
  const [showOriginal, setShowOriginal] = useState(false);
  const [copiedId, setCopiedId] = useState<number | null>(null);

  const mountedRef = useRef(true);
  const requestIdRef = useRef(0);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (copyTimerRef.current) {
        clearTimeout(copyTimerRef.current);
        copyTimerRef.current = null;
      }
    };
  }, []);

  const fetchRecent = useCallback(async () => {
    const reqId = ++requestIdRef.current;
    try {
      const result = await commands.getHistoryEntries(null, RECENT_LIMIT);
      if (
        !mountedRef.current ||
        reqId !== requestIdRef.current ||
        result.status !== "ok"
      ) {
        return;
      }
      setRecentEntries(result.data.entries.slice(0, RECENT_LIMIT));
    } catch (error) {
      console.error("Failed to fetch recent history entries:", error);
    }
  }, []);

  useEffect(() => {
    void fetchRecent();
  }, [fetchRecent]);

  useEffect(() => {
    let active = true;
    const unlistenPromise = events.historyUpdatePayload.listen((event) => {
      if (!active) return;
      const payload: HistoryUpdatePayload = event.payload;
      if (payload.action === "added") {
        setShowOriginal(false);
        setRecentEntries((prev) =>
          [
            payload.entry,
            ...prev.filter((e) => e.id !== payload.entry.id),
          ].slice(0, RECENT_LIMIT),
        );
      } else if (payload.action === "updated") {
        setRecentEntries((prev) =>
          prev.map((e) => (e.id === payload.entry.id ? payload.entry : e)),
        );
      } else if (payload.action === "deleted") {
        void fetchRecent();
      }
    });

    return () => {
      active = false;
      void unlistenPromise.then((fn) => fn());
    };
  }, [fetchRecent]);

  const handleCopy = async (id: number, text: string) => {
    if (!text) return;
    const ok = await copyToClipboard(text);
    if (!ok) {
      notify({ title: t("settings.history.copyError") });
      return;
    }
    if (!mountedRef.current) return;
    setCopiedId(id);
    if (copyTimerRef.current) {
      clearTimeout(copyTimerRef.current);
    }
    copyTimerRef.current = setTimeout(() => {
      if (mountedRef.current) {
        setCopiedId(null);
      }
      copyTimerRef.current = null;
    }, 1800);
  };

  return (
    <div className="space-y-8">
      {/* Studio readiness card */}
      <div className="rounded-xl bg-surface px-4 py-3.5 flex items-center justify-between gap-4">
        <div className="space-y-1 min-w-0">
          <div className="flex items-center gap-2 min-w-0">
            <span
              className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                isModelReady ? "bg-moss" : "bg-ink-3"
              }`}
            />
            <span className="text-[13.5px] font-medium text-text truncate">
              {remoteAsrEnabled
                ? remoteAsrModelName
                : (activeEntry?.name ?? t("minimal.home.noModelSelected"))}
            </span>
            {remoteAsrEnabled ? (
              <span className="text-[10px] font-medium text-moss uppercase shrink-0">
                {t("modelSelector.cloud")}
              </span>
            ) : (
              activeGrade &&
              activeGrade.letter !== "none" && (
                <GradeChip
                  letter={activeGrade.letter}
                  label={activeGrade.label}
                  dense
                />
              )
            )}
          </div>
          <p className="text-xs text-ink-3 truncate">
            {remoteAsrEnabled
              ? t("minimal.home.remoteAsrSummary")
              : activeEntry
                ? t("minimal.home.autoSummary")
                : t("minimal.home.noModelHint")}
          </p>
        </div>

        <button
          type="button"
          onClick={onGoVoice}
          className="inline-flex items-center justify-center h-7 px-3 rounded-lg bg-surface-control hover:bg-surface-control-hover text-xs font-medium leading-none text-ink-2 hover:text-text cursor-pointer transition-colors shrink-0"
        >
          {t("minimal.home.switchModel")}
        </button>
      </div>

      {/* Primary dictation trigger settings */}
      <SettingsGroup title={t("settings.general.title")}>
        <HandsFreeMode descriptionMode="tooltip" grouped={true} />
        {handsFreeMode ? (
          <>
            <ShortcutInput shortcutId="transcribe" grouped={true} />
            <AutoSendPace descriptionMode="tooltip" grouped={true} />
          </>
        ) : (
          <ShortcutInput shortcutId="push_to_talk" grouped={true} />
        )}
        {!isLinux && (
          <ShortcutInput shortcutId="commit_preview" grouped={true} />
        )}
        {!isLinux && <ShortcutInput shortcutId="cancel" grouped={true} />}
      </SettingsGroup>

      {/* Recent transcripts card */}
      <section className="space-y-2.5">
        <div className="flex items-center justify-between pb-2 border-b border-line">
          <h2 className="text-[11px] font-medium text-ink-3 uppercase tracking-[0.09em]">
            {t("minimal.home.lastTranscript")}
          </h2>
          <button
            type="button"
            onClick={onOpenHistory}
            className="flex items-center gap-0.5 text-xs text-ink-3 hover:text-text cursor-pointer transition-colors"
          >
            <span>{t("minimal.home.allHistory")}</span>
            <ChevronRight size={13} aria-hidden="true" />
          </button>
        </div>

        <div className="space-y-2">
          {recentEntries.length === 0 ? (
            <div className="py-2">
              <p className="text-xs text-ink-3">
                {t("minimal.home.noTranscriptYet")}
              </p>
            </div>
          ) : (
            recentEntries.map((entry, idx) => {
              const isLatest = idx === 0;
              const hasPostProcessed =
                Boolean(entry.post_processed_text) &&
                entry.post_processed_text !== entry.transcription_text;
              const text =
                isLatest && showOriginal
                  ? entry.transcription_text
                  : entry.post_processed_text || entry.transcription_text;
              const isCopied = copiedId === entry.id;

              return (
                <div
                  key={entry.id}
                  className="-mx-3 px-3 py-2.5 rounded-xl space-y-1.5 transition-colors duration-150 hover:bg-white/[0.025]"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className="text-[11px] text-ink-3 tabular-nums shrink-0">
                        {formatDateTime(String(entry.timestamp), i18n.language)}
                      </span>
                      {isPostProcessDegraded(entry) && (
                        <span
                          className="inline-flex items-center gap-1 min-w-0 rounded-md border border-warning/30 bg-warning-wash px-1.5 py-0.5 text-[10.5px] font-medium text-warning"
                          title={t("settings.history.polishFailedTooltip")}
                        >
                          <NoticeBadgeIcon className="h-2.5 w-2.5 shrink-0" />
                          <span className="truncate">
                            {t("settings.history.polishFailed")}
                          </span>
                        </span>
                      )}
                    </div>

                    <div className="flex items-center gap-1.5 shrink-0">
                      {isLatest && hasPostProcessed && (
                        <button
                          type="button"
                          onClick={() => setShowOriginal((v) => !v)}
                          className="inline-flex items-center justify-center h-6 px-2 rounded-md bg-surface-control hover:bg-surface-control-hover text-[11px] leading-none text-ink-2 hover:text-text cursor-pointer transition-colors"
                        >
                          {showOriginal
                            ? t("minimal.home.viewPolished")
                            : t("minimal.home.viewOriginal")}
                        </button>
                      )}
                      {text && (
                        <button
                          type="button"
                          onClick={() => handleCopy(entry.id, text)}
                          className="inline-flex items-center justify-center gap-1 h-6 px-2 rounded-md bg-surface-control hover:bg-surface-control-hover text-[11px] leading-none text-ink-2 hover:text-text cursor-pointer transition-colors"
                        >
                          {isCopied ? (
                            <Check size={11} aria-hidden="true" />
                          ) : (
                            <Copy size={11} aria-hidden="true" />
                          )}
                          <span>
                            {isCopied
                              ? t("minimal.home.copied")
                              : t("common.copy")}
                          </span>
                        </button>
                      )}
                    </div>
                  </div>

                  {text ? (
                    <p
                      className={`text-[13px] text-text leading-relaxed whitespace-pre-wrap select-text ${
                        isLatest ? "line-clamp-3" : "line-clamp-2 text-ink-2"
                      }`}
                    >
                      {text}
                    </p>
                  ) : (
                    <p className="text-xs text-ink-3">
                      {t("minimal.home.emptyTranscript")}
                    </p>
                  )}
                </div>
              );
            })
          )}
        </div>
      </section>
    </div>
  );
};
