import React from "react";
import { useTranslation } from "react-i18next";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { useSettings } from "../../hooks/useSettings";

interface TraceReportingToggleProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

export const TraceReportingToggle: React.FC<TraceReportingToggleProps> =
  React.memo(({ descriptionMode = "tooltip", grouped = false }) => {
    const { t } = useTranslation();
    const { getSetting, updateSetting, isUpdating } = useSettings();

    const enabled = getSetting("trace_reporting_enabled") || false;

    return (
      <ToggleSwitch
        checked={enabled}
        onChange={(value) => updateSetting("trace_reporting_enabled", value)}
        isUpdating={isUpdating("trace_reporting_enabled")}
        label={t("settings.advanced.traceReporting.label")}
        description={t("settings.advanced.traceReporting.description")}
        descriptionMode={descriptionMode}
        grouped={grouped}
      />
    );
  });
