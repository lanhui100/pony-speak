import React, { useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { ArrowLeft, ChevronRight } from "lucide-react";
import { useSettings } from "@/hooks/useSettings";
import { useModelStore } from "@/stores/modelStore";
import { isChinese } from "@/lib/utils/languageSuggestions";
import {
  isRemoteAsrActive,
  resolveRemoteAsrModelName,
} from "@/lib/models/activeAsr";
import { SettingsGroup } from "./ui/SettingsGroup";
import { PreferredLanguages } from "./settings/PreferredLanguages";
import { ChineseScriptSetting } from "./settings/ChineseScript";
import { RemoteAsrSettings } from "./settings/RemoteAsrSettings";
import { VoiceprintSettings } from "./settings/VoiceprintSettings";
import { ModelsSettings } from "./settings/models/ModelsSettings";
import {
  cancelDownload,
  pickModel,
  useModelEntries,
  usePlace,
  type Entry,
} from "./settings/models/modelEntries";
import { GradeChip } from "./shared/GradeChip";

const ModelPresetButton: React.FC<{
  label: string;
  entry: Entry;
  gradeLetter: "A" | "B" | "C" | "D" | "F" | "none";
  gradeLabel: string;
}> = ({ label, entry, gradeLetter, gradeLabel }) => {
  const { t } = useTranslation();
  const place = usePlace(entry.id);
  const progress = useModelStore((s) => s.downloadProgress[entry.id]);

  const isActive = place === "active";
  const isBusy =
    place === "downloading" || place === "checking" || place === "loading";

  const handleClick = () => {
    if (place === "downloading") {
      cancelDownload(entry.id);
    } else if (!isActive) {
      pickModel(entry.id);
    }
  };

  let statusText = t("minimal.prefs.modelReady");
  if (isActive) statusText = t("minimal.prefs.modelInUse");
  else if (place === "loading") statusText = t("minimal.prefs.modelLoading");
  else if (place === "checking") statusText = t("minimal.prefs.modelChecking");
  else if (place === "downloading") {
    statusText = progress
      ? t("footer.downloading", { progress: Math.round(progress.percentage) })
      : t("minimal.prefs.modelDownloading");
  } else if (place === "remote") {
    statusText = t("minimal.prefs.modelDownloadAndUse");
  }

  return (
    <button
      type="button"
      onClick={handleClick}
      className={`flex-1 min-w-[200px] text-start p-3.5 rounded-xl cursor-pointer transition-all duration-150 ${
        isActive
          ? "bg-surface-elevated ring-1 ring-inset ring-logo-primary/50 text-text"
          : "bg-surface hover:bg-surface-elevated/80 text-ink-2 hover:text-text"
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-medium text-ink-3 uppercase tracking-[0.06em]">
          {label}
        </span>
        {gradeLetter !== "none" && (
          <GradeChip letter={gradeLetter} label={gradeLabel} dense />
        )}
      </div>
      <div className="mt-1.5 text-[13.5px] font-medium text-text truncate">
        {entry.name}
      </div>
      <div
        className={`mt-1 text-xs ${
          isActive
            ? "text-moss font-medium"
            : isBusy
              ? "text-logo-primary"
              : "text-ink-3"
        }`}
      >
        {statusText}
      </div>
    </button>
  );
};

export const VoiceTab: React.FC = () => {
  const { t } = useTranslation();
  const { settings, getSetting } = useSettings();
  const currentModelId = useModelStore((s) => s.currentModel);
  const { facts, lists } = useModelEntries();

  const [showAllModels, setShowAllModels] = useState(false);
  const languagesRef = useRef<HTMLDivElement>(null);

  const remoteAsrEnabled = isRemoteAsrActive(settings);
  const remoteAsrModelName = resolveRemoteAsrModelName(
    settings?.remote_asr_model,
  );

  const speaksChinese =
    (getSetting("spoken_languages") ?? []).some(isChinese) ||
    (getSetting("chinese_script") ?? "as_transcribed") !== "as_transcribed";

  // Strictly keep B-grade and above (A / B) for the default simplified tier picker.
  const { balancedPreset, fastPreset, activeOtherEntry } = useMemo(() => {
    const pool = [...lists.yours, ...lists.fits];
    const bPlus = pool.filter((entry) => {
      const letter = facts.overall(entry.model).letter;
      return letter === "A" || letter === "B";
    });

    const waitScore = (entry: Entry) =>
      facts.wait(entry.model) ?? Number.POSITIVE_INFINITY;
    const gradeRank = (entry: Entry) =>
      facts.overall(entry.model).letter === "A" ? 0 : 1;

    const bySpeed = [...bPlus].sort((a, b) => {
      const dw = waitScore(a) - waitScore(b);
      if (dw !== 0) return dw;
      return gradeRank(a) - gradeRank(b);
    });

    const byQuality = [...bPlus].sort((a, b) => gradeRank(a) - gradeRank(b));

    const balanced = byQuality[0] ?? null;
    const fastCandidate = bySpeed.find((e) => e.id !== balanced?.id) ?? null;

    const activeEntry = remoteAsrEnabled
      ? null
      : (lists.yours.find((e) => e.id === currentModelId) ?? null);
    const activeOutside =
      activeEntry &&
      activeEntry.id !== balanced?.id &&
      activeEntry.id !== fastCandidate?.id
        ? activeEntry
        : null;

    return {
      balancedPreset: balanced,
      fastPreset: fastCandidate,
      activeOtherEntry: activeOutside,
    };
  }, [facts, lists, currentModelId, remoteAsrEnabled]);

  // Dedicated full-height sub-view for "All Models" — avoids nested double-scrolling.
  if (showAllModels) {
    return (
      <div className="flex flex-col h-full min-h-[420px] space-y-4">
        <div className="flex items-center justify-between">
          <button
            type="button"
            onClick={() => setShowAllModels(false)}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-ink-2 hover:text-text cursor-pointer transition-colors"
          >
            <ArrowLeft size={14} aria-hidden="true" />
            <span>{t("minimal.tabs.voice")}</span>
          </button>
          <span className="text-xs text-ink-3">
            {t("minimal.prefs.allModels")}
          </span>
        </div>

        <div className="flex-1 min-h-0 rounded-xl bg-surface p-3 flex flex-col">
          <ModelsSettings
            onChangeLanguages={() => {
              setShowAllModels(false);
              requestAnimationFrame(() => {
                languagesRef.current?.scrollIntoView({
                  behavior: "smooth",
                  block: "start",
                });
              });
            }}
          />
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-8">
      {/* 1. Spoken Languages */}
      <div ref={languagesRef}>
        <SettingsGroup title={t("settings.languages.title")}>
          <PreferredLanguages descriptionMode="tooltip" grouped={true} />
          {speaksChinese && (
            <ChineseScriptSetting descriptionMode="tooltip" grouped={true} />
          )}
        </SettingsGroup>
      </div>

      {/* 2. Speech Model (B+ only by default) + dedicated sub-view for all models */}
      <section className="space-y-3">
        <div className="space-y-0.5 pb-2 border-b border-line">
          <h2 className="text-[11px] font-medium text-ink-3 uppercase tracking-[0.09em]">
            {t("minimal.prefs.modelTitle")}
          </h2>
          <p className="text-xs text-ink-3">
            {t("minimal.prefs.modelSubtitle")}
          </p>
        </div>

        <div className="space-y-2.5">
          {remoteAsrEnabled && (
            <div className="rounded-xl bg-surface-elevated ring-1 ring-inset ring-moss/40 px-4 py-3 space-y-1">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <span
                    aria-hidden="true"
                    className="w-2 h-2 rounded-full bg-moss shrink-0"
                  />
                  <span className="text-xs font-medium text-text truncate">
                    {t("minimal.prefs.remoteAsrActive", {
                      model: remoteAsrModelName,
                    })}
                  </span>
                </div>
                <span className="text-[10px] font-medium text-moss uppercase shrink-0">
                  {t("modelSelector.cloud")}
                </span>
              </div>
              <p className="text-[11px] text-ink-3 ps-4">
                {t("minimal.prefs.remoteAsrLocalHint")}
              </p>
            </div>
          )}

          {balancedPreset || fastPreset ? (
            <div className="flex flex-wrap gap-2.5">
              {balancedPreset && (
                <ModelPresetButton
                  label={t("minimal.prefs.tierBalanced")}
                  entry={balancedPreset}
                  gradeLetter={facts.overall(balancedPreset.model).letter}
                  gradeLabel={facts.overall(balancedPreset.model).label}
                />
              )}
              {fastPreset && (
                <ModelPresetButton
                  label={t("minimal.prefs.tierFast")}
                  entry={fastPreset}
                  gradeLetter={facts.overall(fastPreset.model).letter}
                  gradeLabel={facts.overall(fastPreset.model).label}
                />
              )}
            </div>
          ) : (
            <div className="rounded-xl bg-surface px-4 py-3">
              <p className="text-xs text-ink-2">
                {t("minimal.prefs.noBPlusModels")}
              </p>
            </div>
          )}

          {activeOtherEntry && (
            <div className="flex items-center justify-between gap-2 px-4 py-2.5 rounded-xl bg-surface text-xs">
              <span className="text-ink-2 truncate">
                {t("minimal.prefs.customModelActive", {
                  name: activeOtherEntry.name,
                })}
              </span>
              {facts.overall(activeOtherEntry.model).letter !== "none" && (
                <GradeChip
                  letter={facts.overall(activeOtherEntry.model).letter}
                  label={facts.overall(activeOtherEntry.model).label}
                  dense
                />
              )}
            </div>
          )}

          <button
            type="button"
            onClick={() => setShowAllModels(true)}
            className="w-full flex items-center justify-between px-4 py-3 rounded-xl bg-surface hover:bg-surface-elevated/80 text-[13px] font-medium text-ink-2 hover:text-text cursor-pointer transition-colors"
          >
            <span>{t("minimal.prefs.allModels")}</span>
            <span className="flex items-center gap-1.5 text-xs font-normal text-ink-3">
              <span>{t("minimal.prefs.allModelsHint")}</span>
              <ChevronRight size={14} aria-hidden="true" />
            </span>
          </button>
        </div>
      </section>

      {/* 3. Remote ASR (Qwen-Audio-4) */}
      <RemoteAsrSettings />

      {/* 4. Voiceprint Speaker Verification */}
      <VoiceprintSettings />
    </div>
  );
};
