import React, { useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { ChevronDown, ChevronRight, SlidersHorizontal } from "lucide-react";
import { useSettings } from "@/hooks/useSettings";
import { useModelStore } from "@/stores/modelStore";
import { isChinese } from "@/lib/utils/languageSuggestions";
import { SettingsGroup } from "./ui/SettingsGroup";
import { SettingContainer } from "./ui/SettingContainer";
import { Dialog } from "./ui/Dialog";
import { PreferredLanguages } from "./settings/PreferredLanguages";
import { ChineseScriptSetting } from "./settings/ChineseScript";
import { VoiceprintSettings } from "./settings/VoiceprintSettings";
import { MicrophoneSelector } from "./settings/MicrophoneSelector";
import { NoiseSuppression } from "./settings/NoiseSuppression";
import { AudioFeedback } from "./settings/AudioFeedback";
import { OutputDeviceSelector } from "./settings/OutputDeviceSelector";
import { VolumeSlider } from "./settings/VolumeSlider";
import { PostProcessingToggle } from "./settings/PostProcessingToggle";
import { CustomWords } from "./settings/CustomWords";
import { ClipboardHandlingSetting } from "./settings/ClipboardHandling";
import { AutoSubmit } from "./settings/AutoSubmit";
import { AutostartToggle } from "./settings/AutostartToggle";
import { AppLanguageSelector } from "./settings/AppLanguageSelector";
import { SoftwareUpdateCard } from "./settings/about/SoftwareUpdateCard";
import {
  PostProcessingSettingsApi,
  PostProcessingSettingsPrompts,
} from "./settings/post-processing/PostProcessingSettings";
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
      className={`flex-1 min-w-[200px] text-start p-3.5 rounded-xl border cursor-pointer transition-all ${
        isActive
          ? "bg-surface-elevated border-logo-primary/60 text-text"
          : "bg-surface-control hover:bg-surface-control-hover border-line text-ink-2 hover:text-text"
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold text-text">{label}</span>
        {gradeLetter !== "none" && (
          <GradeChip letter={gradeLetter} label={gradeLabel} dense />
        )}
      </div>
      <div className="mt-1.5 text-sm font-medium text-text truncate">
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

export const MinimalPreferences: React.FC = () => {
  const { t } = useTranslation();
  const { audioFeedbackEnabled, getSetting } = useSettings();
  const currentModelId = useModelStore((s) => s.currentModel);
  const { facts, lists } = useModelEntries();

  const [showAllModels, setShowAllModels] = useState(false);
  const [polishModalOpen, setPolishModalOpen] = useState(false);
  const languagesRef = useRef<HTMLDivElement>(null);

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

    // Pick fastest B+ model first (lowest wait, tie-break by higher grade).
    const bySpeed = [...bPlus].sort((a, b) => {
      const dw = waitScore(a) - waitScore(b);
      if (dw !== 0) return dw;
      return gradeRank(a) - gradeRank(b);
    });

    // Pick balanced B+ model (prefer A over B, preserving catalog/installed priority).
    const byQuality = [...bPlus].sort((a, b) => gradeRank(a) - gradeRank(b));

    const balanced = byQuality[0] ?? null;
    const fastCandidate = bySpeed.find((e) => e.id !== balanced?.id) ?? null;

    // If the currently active model is outside the two B+ presets (e.g., user picked a C-grade model
    // from "全部模型"), surface it explicitly so the active choice is never hidden.
    const activeEntry =
      lists.yours.find((e) => e.id === currentModelId) ?? null;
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
  }, [facts, lists, currentModelId]);

  const handleOpenPolishModal = () => {
    // Collapse ModelTable before opening modal so capture-phase Escape handlers never compete.
    setShowAllModels(false);
    setPolishModalOpen(true);
  };

  return (
    <div className="max-w-2xl w-full mx-auto space-y-5 py-2">
      {/* 1. Spoken Languages */}
      <div ref={languagesRef}>
        <SettingsGroup title={t("settings.languages.title")}>
          <PreferredLanguages descriptionMode="tooltip" grouped={true} />
          {speaksChinese && (
            <ChineseScriptSetting descriptionMode="tooltip" grouped={true} />
          )}
        </SettingsGroup>
      </div>

      {/* 2. Model Tier (B+ only by default) + collapsible "全部模型" */}
      <SettingsGroup title={t("minimal.prefs.modelTitle")}>
        <div className="p-4 space-y-3">
          <p className="text-xs text-ink-3">
            {t("minimal.prefs.modelSubtitle")}
          </p>

          {balancedPreset || fastPreset ? (
            <div className="flex flex-wrap gap-3">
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
            <p className="text-xs text-ink-2 py-1">
              {t("minimal.prefs.noBPlusModels")}
            </p>
          )}

          {activeOtherEntry && (
            <div className="flex items-center justify-between gap-2 px-3 py-2 rounded-xl bg-surface-elevated border border-line text-xs">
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

          {/* Collapsible "全部模型" advanced entry */}
          <div className="pt-1">
            <button
              type="button"
              onClick={() => setShowAllModels((open) => !open)}
              aria-expanded={showAllModels}
              className="w-full flex items-center justify-between px-3 py-2 rounded-xl bg-surface-control hover:bg-surface-control-hover border border-line text-xs font-medium text-ink-2 hover:text-text cursor-pointer transition-colors"
            >
              <span className="flex items-center gap-1.5">
                {showAllModels ? (
                  <ChevronDown size={14} aria-hidden="true" />
                ) : (
                  <ChevronRight size={14} aria-hidden="true" />
                )}
                <span>{t("minimal.prefs.allModels")}</span>
              </span>
              <span className="text-[11px] text-ink-3">
                {t("minimal.prefs.allModelsHint")}
              </span>
            </button>

            {showAllModels && (
              <div className="mt-3 pt-3 border-t border-line flex flex-col h-[480px] min-h-0">
                <ModelsSettings
                  onChangeLanguages={() =>
                    languagesRef.current?.scrollIntoView({
                      behavior: "smooth",
                      block: "start",
                    })
                  }
                />
              </div>
            )}
          </div>
        </div>
      </SettingsGroup>

      {/* Voiceprint Speaker Verification */}
      <VoiceprintSettings />

      {/* 3. Microphone & Sound Feedback */}
      <SettingsGroup title={t("settings.sound.title")}>
        <MicrophoneSelector descriptionMode="tooltip" grouped={true} />
        <NoiseSuppression descriptionMode="tooltip" grouped={true} />
        <AudioFeedback descriptionMode="tooltip" grouped={true} />
        {audioFeedbackEnabled && (
          <>
            <OutputDeviceSelector descriptionMode="tooltip" grouped={true} />
            <VolumeSlider />
          </>
        )}
      </SettingsGroup>

      {/* 4. Text Polish & Custom Words */}
      <SettingsGroup title={t("minimal.prefs.polishTitle")}>
        <PostProcessingToggle descriptionMode="tooltip" grouped={true} />
        <SettingContainer
          title={t("minimal.prefs.polishApiTitle")}
          description={t("minimal.prefs.polishApiDescription")}
          descriptionMode="tooltip"
          grouped={true}
        >
          <button
            type="button"
            onClick={handleOpenPolishModal}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-surface-control hover:bg-surface-control-hover border border-line text-xs font-medium text-text cursor-pointer transition-colors"
          >
            <SlidersHorizontal size={13} aria-hidden="true" />
            <span>{t("minimal.prefs.configurePolish")}</span>
          </button>
        </SettingContainer>
        <CustomWords descriptionMode="tooltip" grouped={true} />
      </SettingsGroup>

      {/* 5. Output */}
      <SettingsGroup title={t("settings.advanced.groups.output")}>
        <ClipboardHandlingSetting descriptionMode="tooltip" grouped={true} />
        <AutoSubmit descriptionMode="tooltip" grouped={true} />
      </SettingsGroup>

      {/* 6. App & Updates */}
      <SettingsGroup title={t("settings.advanced.groups.app")}>
        <AutostartToggle descriptionMode="tooltip" grouped={true} />
        <AppLanguageSelector descriptionMode="tooltip" grouped={true} />
      </SettingsGroup>

      <SoftwareUpdateCard />

      {/* Modal for LLM Post-Processing API & Prompts */}
      <Dialog
        open={polishModalOpen}
        onOpenChange={setPolishModalOpen}
        title={t("minimal.prefs.polishApiTitle")}
        closeLabel={t("common.close")}
        className="max-w-2xl"
      >
        <div className="space-y-5">
          <SettingsGroup title={t("settings.postProcessing.api.title")}>
            <PostProcessingSettingsApi />
          </SettingsGroup>
          <SettingsGroup title={t("settings.postProcessing.prompts.title")}>
            <PostProcessingSettingsPrompts />
          </SettingsGroup>
        </div>
      </Dialog>
    </div>
  );
};
