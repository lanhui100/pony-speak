import React from "react";
import { useTranslation } from "react-i18next";
import { useSettings } from "@/hooks/useSettings";
import { SettingsGroup } from "./ui/SettingsGroup";
import { ShowOverlay } from "./settings/ShowOverlay";
import { MicrophoneSelector } from "./settings/MicrophoneSelector";
import { NoiseSuppression } from "./settings/NoiseSuppression";
import { NearFieldGate } from "./settings/NearFieldGate";
import { AudioFeedback } from "./settings/AudioFeedback";
import { OutputDeviceSelector } from "./settings/OutputDeviceSelector";
import { VolumeSlider } from "./settings/VolumeSlider";
import { AutostartToggle } from "./settings/AutostartToggle";
import { AppLanguageSelector } from "./settings/AppLanguageSelector";
import { SoftwareUpdateCard } from "./settings/about/SoftwareUpdateCard";
import { ErrorLogsCard } from "./settings/about/ErrorLogsCard";

export const SystemTab: React.FC = () => {
  const { t } = useTranslation();
  const { audioFeedbackEnabled } = useSettings();

  return (
    <div className="space-y-8">
      {/* 1. Floating Capsule Overlay & 6-Grid Dock Position */}
      <SettingsGroup title={t("settings.advanced.overlay.style.title")}>
        <ShowOverlay descriptionMode="tooltip" grouped={true} />
      </SettingsGroup>

      {/* 2. Microphone & Sound Feedback */}
      <SettingsGroup title={t("settings.sound.title")}>
        <MicrophoneSelector descriptionMode="tooltip" grouped={true} />
        <NoiseSuppression descriptionMode="tooltip" grouped={true} />
        <NearFieldGate descriptionMode="tooltip" grouped={true} />
        <AudioFeedback descriptionMode="tooltip" grouped={true} />
        {audioFeedbackEnabled && (
          <>
            <OutputDeviceSelector descriptionMode="tooltip" grouped={true} />
            <VolumeSlider />
          </>
        )}
      </SettingsGroup>

      {/* 3. App Preferences */}
      <SettingsGroup title={t("settings.advanced.groups.app")}>
        <AutostartToggle descriptionMode="tooltip" grouped={true} />
        <AppLanguageSelector descriptionMode="tooltip" grouped={true} />
      </SettingsGroup>

      {/* 4. Updates */}
      <SoftwareUpdateCard />

      {/* 5. Diagnostics & Error Logs */}
      <ErrorLogsCard />
    </div>
  );
};
