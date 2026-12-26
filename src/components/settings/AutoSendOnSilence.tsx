import React from "react";
import { useTranslation } from "react-i18next";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { useSettings } from "../../hooks/useSettings";

interface AutoSendOnSilenceProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

export const AutoSendOnSilence: React.FC<AutoSendOnSilenceProps> = React.memo(
  ({ descriptionMode = "tooltip", grouped = false }) => {
    const { t } = useTranslation();
    const { getSetting, updateSetting, isUpdating } = useSettings();

    const enabled = getSetting("auto_send_on_silence") ?? false;

    return (
      <ToggleSwitch
        checked={enabled}
        onChange={(next) => updateSetting("auto_send_on_silence", next)}
        isUpdating={isUpdating("auto_send_on_silence")}
        label={t("settings.general.autoSendOnSilence.label")}
        description={t("settings.general.autoSendOnSilence.description")}
        descriptionMode={descriptionMode}
        grouped={grouped}
      />
    );
  },
);
