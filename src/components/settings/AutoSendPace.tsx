import React from "react";
import { useTranslation } from "react-i18next";
import { Dropdown } from "../ui/Dropdown";
import { SettingContainer } from "../ui/SettingContainer";
import { useSettings } from "../../hooks/useSettings";
import type { AutoSendPace as AutoSendPaceValue } from "@/bindings";

interface AutoSendPaceProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

export const AutoSendPace: React.FC<AutoSendPaceProps> = React.memo(
  ({ descriptionMode = "tooltip", grouped = false }) => {
    const { t } = useTranslation();
    const { getSetting, updateSetting, isUpdating } = useSettings();

    const options = [
      {
        value: "compact",
        label: t("settings.general.autoSendPace.options.compact"),
        description: t("settings.general.autoSendPace.descriptions.compact"),
      },
      {
        value: "natural",
        label: t("settings.general.autoSendPace.options.natural"),
        description: t("settings.general.autoSendPace.descriptions.natural"),
      },
      {
        value: "relaxed",
        label: t("settings.general.autoSendPace.options.relaxed"),
        description: t("settings.general.autoSendPace.descriptions.relaxed"),
      },
    ];

    const selected = (getSetting("auto_send_pace") ||
      "natural") as AutoSendPaceValue;

    return (
      <SettingContainer
        title={t("settings.general.autoSendPace.title")}
        description={t("settings.general.autoSendPace.description")}
        descriptionMode={descriptionMode}
        grouped={grouped}
      >
        <Dropdown
          options={options}
          menuClassName="right-0 w-80 max-w-[calc(100vw-2rem)]"
          selectedValue={selected}
          onSelect={(value) =>
            updateSetting("auto_send_pace", value as AutoSendPaceValue)
          }
          disabled={isUpdating("auto_send_pace")}
        />
      </SettingContainer>
    );
  },
);
