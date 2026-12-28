import React from "react";
import { useTranslation } from "react-i18next";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { useSettings } from "../../hooks/useSettings";

interface ContextAwarenessSettingsProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

export const ContextAwarenessSettings: React.FC<ContextAwarenessSettingsProps> =
  React.memo(({ descriptionMode = "tooltip", grouped = true }) => {
    const { t } = useTranslation();
    const { getSetting, updateSetting, isUpdating } = useSettings();

    const providerId = getSetting("post_process_provider_id") || "";
    const isAppleIntelligence = providerId === "apple_intelligence";

    const editorEnabled = getSetting("context_editor_enabled") ?? true;
    const sessionMemoryEnabled =
      getSetting("context_session_memory_enabled") ?? true;
    const screenOcrEnabled = getSetting("context_screen_ocr_enabled") ?? false;
    const multimodalEnabled =
      getSetting("context_multimodal_screenshot_enabled") ?? false;

    return (
      <>
        <ToggleSwitch
          checked={editorEnabled}
          onChange={(value) => updateSetting("context_editor_enabled", value)}
          isUpdating={isUpdating("context_editor_enabled")}
          label={t("settings.postProcessing.context.editor.label")}
          description={t("settings.postProcessing.context.editor.description")}
          descriptionMode={descriptionMode}
          grouped={grouped}
        />
        <ToggleSwitch
          checked={sessionMemoryEnabled}
          onChange={(value) =>
            updateSetting("context_session_memory_enabled", value)
          }
          isUpdating={isUpdating("context_session_memory_enabled")}
          label={t("settings.postProcessing.context.sessionMemory.label")}
          description={t(
            "settings.postProcessing.context.sessionMemory.description",
          )}
          descriptionMode={descriptionMode}
          grouped={grouped}
        />
        {!isAppleIntelligence && (
          <>
            <ToggleSwitch
              checked={screenOcrEnabled}
              onChange={(value) =>
                updateSetting("context_screen_ocr_enabled", value)
              }
              isUpdating={isUpdating("context_screen_ocr_enabled")}
              label={t("settings.postProcessing.context.screenOcr.label")}
              description={t(
                "settings.postProcessing.context.screenOcr.description",
              )}
              descriptionMode={descriptionMode}
              grouped={grouped}
            />
            <ToggleSwitch
              checked={multimodalEnabled}
              onChange={(value) =>
                updateSetting("context_multimodal_screenshot_enabled", value)
              }
              isUpdating={isUpdating("context_multimodal_screenshot_enabled")}
              label={t("settings.postProcessing.context.multimodal.label")}
              description={t(
                "settings.postProcessing.context.multimodal.description",
              )}
              descriptionMode={descriptionMode}
              grouped={grouped}
            />
          </>
        )}
      </>
    );
  });

ContextAwarenessSettings.displayName = "ContextAwarenessSettings";
