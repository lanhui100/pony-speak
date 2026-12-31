import React from "react";
import { useTranslation } from "react-i18next";
import { useSettings } from "@/hooks/useSettings";
import { SettingsGroup } from "./ui/SettingsGroup";
import { PostProcessingToggle } from "./settings/PostProcessingToggle";
import {
  PostProcessingSettingsApi,
  PostProcessingSettingsPrompts,
} from "./settings/post-processing/PostProcessingSettings";
import { CustomWords } from "./settings/CustomWords";
import { ClipboardHandlingSetting } from "./settings/ClipboardHandling";
import { AutoSubmit } from "./settings/AutoSubmit";
import { ContextAwarenessSettings } from "./settings/ContextAwarenessSettings";

export const PolishTab: React.FC = () => {
  const { t } = useTranslation();
  const { getSetting } = useSettings();
  const polishEnabled = Boolean(getSetting("post_process_enabled"));

  return (
    <div className="space-y-8">
      {/* 1. Text Polish & Custom Vocabulary */}
      <SettingsGroup title={t("minimal.prefs.polishTitle")}>
        <PostProcessingToggle descriptionMode="tooltip" grouped={true} />
        <CustomWords descriptionMode="tooltip" grouped={true} />
      </SettingsGroup>

      {/* 2. LLM API & Prompts rendered flat inline when enabled */}
      {polishEnabled && (
        <>
          <SettingsGroup title={t("settings.postProcessing.api.title")}>
            <PostProcessingSettingsApi />
          </SettingsGroup>
          <SettingsGroup title={t("settings.postProcessing.context.title")}>
            <ContextAwarenessSettings
              descriptionMode="tooltip"
              grouped={true}
            />
          </SettingsGroup>
          <SettingsGroup title={t("settings.postProcessing.prompts.title")}>
            <PostProcessingSettingsPrompts />
          </SettingsGroup>
        </>
      )}

      {/* 3. Output */}
      <SettingsGroup title={t("settings.advanced.groups.output")}>
        <ClipboardHandlingSetting descriptionMode="tooltip" grouped={true} />
        <AutoSubmit descriptionMode="tooltip" grouped={true} />
      </SettingsGroup>
    </div>
  );
};
