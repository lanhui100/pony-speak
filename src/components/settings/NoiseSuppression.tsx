import React from "react";
import { useTranslation } from "react-i18next";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { useSettings } from "../../hooks/useSettings";

interface NoiseSuppressionProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

export const NoiseSuppression: React.FC<NoiseSuppressionProps> = React.memo(
  ({ descriptionMode = "tooltip", grouped = false }) => {
    const { t } = useTranslation();
    const { getSetting, updateSetting, isUpdating } = useSettings();

    const enabled = getSetting("noise_suppression_enabled") ?? true;

    return (
      <ToggleSwitch
        checked={enabled}
        onChange={(next) => updateSetting("noise_suppression_enabled", next)}
        isUpdating={isUpdating("noise_suppression_enabled")}
        label={t("settings.sound.noiseSuppression.label")}
        description={t("settings.sound.noiseSuppression.description")}
        descriptionMode={descriptionMode}
        grouped={grouped}
      />
    );
  },
);
