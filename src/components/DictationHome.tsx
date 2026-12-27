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
import { useModelEntries } from "./settings/models/modelEntries";
import { GradeChip } from "./shared/GradeChip";
import { SettingsGroup } from "./ui/SettingsGroup";
import { HandsFreeMode } from "./settings/HandsFreeMode";
import { ShortcutInput } from "./settings/ShortcutInput";
import { AutoSendPace } from "./settings/AutoSendPace";
import { copyToClipboard } from "./settings/history/clipboard";
import { formatDateTime } from "@/utils/dateFormat";

interface DictationHomeProps {
  onOpenHistory: () => void;
  onGoPreferences: () => void;
}

export const DictationHome: React.FC<DictationHomeProps> = ({
  onOpenHistory,
  onGoPreferences,
}) => {
  const { t, i18n } = useTranslation();
  const osType = useOsType();
  const { getSetting } = useSettings();
  const currentModelId = useModelStore((s) => s.currentModel);
  const { facts, lists } = useModelEntries();

  const isLinux = osType === "linux";
  const handsFreeMode = Boolean(getSetting("hands_free_mode"));

  // Match strictly against currentModelId so a stale/unset selection never looks active.
  const activeEntry = lists.yours.find((e) => e.id === currentModelId) ?? null;
  const activeGrade = activeEntry ? facts.overall(activeEntry.model) : null;

  const [latestEntry, setLatestEntry] = useState<HistoryEntry | null>(null);
  const [showOriginal, setShowOriginal] = useState(false);
  const [copied, setCopied] = useState(false);

  const mountedRef = useRef(true);
  const requestIdRef = useRef(0);
  const latestEntryIdRef = useRef<number | null>(null);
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

  // Keep ref in sync and reset view/copy transient state whenever the displayed entry changes.
  useEffect(() => {
    latestEntryIdRef.current = latestEntry?.id ?? null;
    setShowOriginal(false);
    setCopied(false);
    if (copyTimerRef.current) {
      clearTimeout(copyTimerRef.current);
      copyTimerRef.current = null;
    }
  }, [latestEntry?.id]);

  const fetchLatest = useCallback(async () => {
    const reqId = ++requestIdRef.current;
    try {
      const result = await commands.getHistoryEntries(null, 1);
      if (
        !mountedRef.current ||
        reqId !== requestIdRef.current ||
        result.status !== "ok"
      ) {
        return;
      }
      setLatestEntry(result.data.entries[0] ?? null);
    } catch (error) {
      console.error("Failed to fetch latest history entry:", error);
    }
  }, []);

  useEffect(() => {
    void fetchLatest();
  }, [fetchLatest]);

  useEffect(() => {
    let active = true;
    const unlistenPromise = events.historyUpdatePayload.listen((event) => {
      if (!active) return;
      const payload: HistoryUpdatePayload = event.payload;
      if (payload.action === "added") {
        requestIdRef.current += 1;
        latestEntryIdRef.current = payload.entry.id;
        setLatestEntry(payload.entry);
      } else if (payload.action === "updated") {
        if (latestEntryIdRef.current === payload.entry.id) {
          requestIdRef.current += 1;
          latestEntryIdRef.current = payload.entry.id;
          setLatestEntry(payload.entry);
        }
      } else if (payload.action === "deleted") {
        if (latestEntryIdRef.current === payload.id) {
          void fetchLatest();
        }
      }
    });

    return () => {
      active = false;
      void unlistenPromise.then((fn) => fn());
    };
  }, [fetchLatest]);

  const hasPostProcessed =
    Boolean(latestEntry?.post_processed_text) &&
    latestEntry?.post_processed_text !== latestEntry?.transcription_text;

  const displayedText = latestEntry
    ? showOriginal || !latestEntry.post_processed_text
      ? latestEntry.transcription_text
      : latestEntry.post_processed_text
    : "";

  const handleCopyLatest = async () => {
    if (!displayedText) return;
    const ok = await copyToClipboard(displayedText);
    if (!ok) {
      notify({ title: t("settings.history.copyError") });
      return;
    }
    if (!mountedRef.current) return;
    setCopied(true);
    if (copyTimerRef.current) {
      clearTimeout(copyTimerRef.current);
    }
    copyTimerRef.current = setTimeout(() => {
      if (mountedRef.current) {
        setCopied(false);
      }
      copyTimerRef.current = null;
    }, 1800);
  };

  return (
    <div className="max-w-2xl w-full mx-auto space-y-5 py-2">
      {/* Readiness summary strip */}
      <div className="rounded-2xl bg-surface border border-line p-5 flex items-center justify-between gap-4 flex-wrap">
        <div className="space-y-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <span
              className={`w-2 h-2 rounded-full shrink-0 ${
                activeEntry ? "bg-moss" : "bg-ink-3"
              }`}
            />
            <span className="text-sm font-semibold text-text truncate">
              {activeEntry?.name ?? t("minimal.home.noModelSelected")}
            </span>
            {activeGrade && activeGrade.letter !== "none" && (
              <GradeChip
                letter={activeGrade.letter}
                label={activeGrade.label}
              />
            )}
          </div>
          <p className="text-xs text-ink-3">
            {activeEntry
              ? t("minimal.home.autoSummary")
              : t("minimal.home.noModelHint")}
          </p>
        </div>

        <button
          type="button"
          onClick={onGoPreferences}
          className="px-3 py-1.5 rounded-lg bg-surface-control hover:bg-surface-control-hover border border-line text-xs font-medium text-ink-2 hover:text-text cursor-pointer transition-colors shrink-0"
        >
          {t("minimal.home.adjustPreferences")}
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
        {!isLinux && <ShortcutInput shortcutId="cancel" grouped={true} />}
      </SettingsGroup>

      {/* Safety-net strip: only the latest transcript */}
      <div className="rounded-2xl bg-surface border border-line p-4 space-y-3">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <div className="flex items-center gap-2 text-xs">
            <span className="font-semibold text-ink-2">
              {t("minimal.home.lastTranscript")}
            </span>
            {latestEntry && (
              <span className="text-ink-3">
                {formatDateTime(String(latestEntry.timestamp), i18n.language)}
              </span>
            )}
          </div>

          <div className="flex items-center gap-1.5">
            {hasPostProcessed && (
              <button
                type="button"
                onClick={() => setShowOriginal((v) => !v)}
                className="px-2 py-1 rounded-md bg-surface-control hover:bg-surface-control-hover border border-line text-xs text-ink-2 hover:text-text cursor-pointer transition-colors"
              >
                {showOriginal
                  ? t("minimal.home.viewPolished")
                  : t("minimal.home.viewOriginal")}
              </button>
            )}
            {latestEntry && displayedText && (
              <button
                type="button"
                onClick={handleCopyLatest}
                className="flex items-center gap-1 px-2.5 py-1 rounded-md bg-surface-control hover:bg-surface-control-hover border border-line text-xs font-medium text-text cursor-pointer transition-colors"
              >
                {copied ? (
                  <Check size={12} aria-hidden="true" />
                ) : (
                  <Copy size={12} aria-hidden="true" />
                )}
                <span>
                  {copied ? t("minimal.home.copied") : t("common.copy")}
                </span>
              </button>
            )}
            <button
              type="button"
              onClick={onOpenHistory}
              className="flex items-center gap-0.5 px-2 py-1 rounded-md text-xs text-ink-3 hover:text-text cursor-pointer transition-colors"
            >
              <span>{t("minimal.home.allHistory")}</span>
              <ChevronRight size={13} aria-hidden="true" />
            </button>
          </div>
        </div>

        {latestEntry ? (
          displayedText ? (
            <p className="text-sm text-text leading-relaxed whitespace-pre-wrap line-clamp-4 select-text">
              {displayedText}
            </p>
          ) : (
            <p className="text-xs text-ink-3">
              {t("minimal.home.emptyTranscript")}
            </p>
          )
        ) : (
          <p className="text-xs text-ink-3">
            {t("minimal.home.noTranscriptYet")}
          </p>
        )}
      </div>
    </div>
  );
};
