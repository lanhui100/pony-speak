import React from "react";
import { useTranslation } from "react-i18next";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { useSettings } from "../../hooks/useSettings";

interface HandsFreeModeProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

export const HandsFreeMode: React.FC<HandsFreeModeProps> = React.memo(
  ({ descriptionMode = "tooltip", grouped = false }) => {
    const { t } = useTranslation();
    const { getSetting, updateSetting, isUpdating } = useSettings();

    const handsFreeMode = getSetting("hands_free_mode") || false;

    return (
      <ToggleSwitch
        checked={handsFreeMode}
        onChange={(enabled) => updateSetting("hands_free_mode", enabled)}
        isUpdating={isUpdating("hands_free_mode")}
        label={t("settings.general.handsFree.label")}
        description={t("settings.general.handsFree.description")}
        descriptionMode={descriptionMode}
        grouped={grouped}
      />
    );
  },
);
