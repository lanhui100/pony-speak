import React, { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { RotateCcw } from "lucide-react";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { Dropdown } from "../ui/Dropdown";
import { SettingContainer } from "../ui/SettingContainer";
import { Button } from "../ui/Button";
import { useSettings } from "../../hooks/useSettings";
import { notify } from "@/stores/noticeStore";
import { commands, type NearFieldSensitivity } from "@/bindings";

interface NearFieldGateProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

export const NearFieldGate: React.FC<NearFieldGateProps> = React.memo(
  ({ descriptionMode = "tooltip", grouped = false }) => {
    const { t } = useTranslation();
    const { getSetting, updateSetting, isUpdating, refreshSettings } =
      useSettings();
    const [resetting, setResetting] = useState(false);
    const [resetDone, setResetDone] = useState(false);
    const resetTimerRef = useRef<number | null>(null);

    useEffect(() => {
      return () => {
        if (resetTimerRef.current !== null) {
          window.clearTimeout(resetTimerRef.current);
        }
      };
    }, []);

    const enabled = getSetting("near_field_gate_enabled") ?? true;
    const sensitivity = (getSetting("near_field_gate_sensitivity") ??
      "balanced") as NearFieldSensitivity;

    const sensitivityOptions = [
      {
        value: "relaxed",
        label: t("settings.sound.nearFieldGate.sensitivity.options.relaxed"),
        description: t(
          "settings.sound.nearFieldGate.sensitivity.descriptions.relaxed",
        ),
      },
      {
        value: "balanced",
        label: t("settings.sound.nearFieldGate.sensitivity.options.balanced"),
        description: t(
          "settings.sound.nearFieldGate.sensitivity.descriptions.balanced",
        ),
      },
      {
        value: "strict",
        label: t("settings.sound.nearFieldGate.sensitivity.options.strict"),
        description: t(
          "settings.sound.nearFieldGate.sensitivity.descriptions.strict",
        ),
      },
    ];

    const handleResetBaseline = async () => {
      if (resetting) return;
      setResetting(true);
      setResetDone(false);
      if (resetTimerRef.current !== null) {
        window.clearTimeout(resetTimerRef.current);
        resetTimerRef.current = null;
      }
      try {
        const res = await commands.resetNearFieldBaseline();
        if (res.status === "ok") {
          await refreshSettings();
          setResetDone(true);
          resetTimerRef.current = window.setTimeout(() => {
            setResetDone(false);
            resetTimerRef.current = null;
          }, 2500);
        } else {
          console.error("Failed to reset near-field baseline:", res.error);
          notify({ title: res.error });
        }
      } catch (error) {
        console.error("Failed to reset near-field baseline:", error);
        notify({
          title: error instanceof Error ? error.message : String(error),
        });
      } finally {
        setResetting(false);
      }
    };

    return (
      <>
        <ToggleSwitch
          checked={enabled}
          onChange={(next) => updateSetting("near_field_gate_enabled", next)}
          isUpdating={isUpdating("near_field_gate_enabled")}
          label={t("settings.sound.nearFieldGate.label")}
          description={t("settings.sound.nearFieldGate.description")}
          descriptionMode={descriptionMode}
          grouped={grouped}
        />
        {enabled && (
          <>
            <SettingContainer
              title={t("settings.sound.nearFieldGate.sensitivity.title")}
              description={t(
                "settings.sound.nearFieldGate.sensitivity.description",
              )}
              descriptionMode={descriptionMode}
              grouped={grouped}
            >
              <Dropdown
                options={sensitivityOptions}
                menuClassName="right-0 w-80 max-w-[calc(100vw-2rem)]"
                selectedValue={sensitivity}
                onSelect={(value) =>
                  updateSetting(
                    "near_field_gate_sensitivity",
                    value as NearFieldSensitivity,
                  )
                }
                disabled={isUpdating("near_field_gate_sensitivity")}
              />
            </SettingContainer>
            <SettingContainer
              title={t("settings.sound.nearFieldGate.resetBaseline.title")}
              description={t(
                "settings.sound.nearFieldGate.resetBaseline.description",
              )}
              descriptionMode={descriptionMode}
              grouped={grouped}
            >
              <Button
                variant="secondary"
                size="sm"
                onClick={handleResetBaseline}
                disabled={resetting}
                className="inline-flex items-center gap-1.5"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                {resetDone
                  ? t("settings.sound.nearFieldGate.resetBaseline.done")
                  : t("settings.sound.nearFieldGate.resetBaseline.button")}
              </Button>
            </SettingContainer>
          </>
        )}
      </>
    );
  },
);
