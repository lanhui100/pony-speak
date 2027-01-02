import React from "react";
import { useTranslation } from "react-i18next";
import { useSettings } from "@/hooks/useSettings";
import { useModelsLocked } from "@/stores/transcriptionJobsStore";
import {
  DEFAULT_REMOTE_ASR_MODEL,
  resolveRemoteAsrModelName,
} from "@/lib/models/activeAsr";
import { SettingsGroup } from "../ui/SettingsGroup";
import { SettingContainer } from "../ui/SettingContainer";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { Input } from "../ui/Input";

const REGIONS = [
  { value: "beijing", labelKey: "settings.remoteAsr.regions.beijing" },
  { value: "singapore", labelKey: "settings.remoteAsr.regions.singapore" },
  { value: "frankfurt", labelKey: "settings.remoteAsr.regions.frankfurt" },
  { value: "custom", labelKey: "settings.remoteAsr.regions.custom" },
] as const;

export const RemoteAsrSettings: React.FC = () => {
  const { t } = useTranslation();
  const { getSetting, updateSetting, isUpdating } = useSettings();
  const modelsLocked = useModelsLocked();

  const enabled = Boolean(getSetting("remote_asr_enabled"));
  const region = getSetting("remote_asr_region") ?? "beijing";
  const workspaceId = getSetting("remote_asr_workspace_id") ?? "";
  const customUrl = getSetting("remote_asr_custom_url") ?? "";
  const apiKey = getSetting("remote_asr_api_key") ?? "";
  const rawModel = getSetting("remote_asr_model");
  // Keep empty string editable so clearing the input does not snap back;
  // effectiveModelName handles default fallback for status & runtime display.
  const modelInputValue = rawModel ?? "";
  const effectiveModelName = resolveRemoteAsrModelName(rawModel);
  const disfluencyRemoval = Boolean(
    getSetting("remote_asr_disfluency_removal"),
  );

  return (
    <SettingsGroup title={t("settings.remoteAsr.title")}>
      <ToggleSwitch
        checked={enabled}
        onChange={(next) => {
          if (modelsLocked) return;
          void updateSetting("remote_asr_enabled", next);
        }}
        disabled={modelsLocked}
        isUpdating={isUpdating("remote_asr_enabled")}
        label={t("settings.remoteAsr.enable.label")}
        description={
          modelsLocked
            ? t("modelSelector.lockedWhileTranscribing")
            : t("settings.remoteAsr.enable.description")
        }
        descriptionMode="tooltip"
        grouped={true}
      />

      {enabled && (
        <>
          <div className="px-4 py-2.5 flex items-center justify-between gap-2 bg-moss/[0.08] text-xs">
            <div className="flex items-center gap-2 min-w-0">
              <span
                aria-hidden="true"
                className="w-1.5 h-1.5 rounded-full bg-moss shrink-0"
              />
              <span className="text-text font-medium truncate">
                {t("settings.remoteAsr.activeStatus", {
                  model: effectiveModelName,
                })}
              </span>
            </div>
            <span className="text-[10px] font-medium text-moss uppercase shrink-0">
              {t("modelSelector.cloud")}
            </span>
          </div>

          <SettingContainer
            title={t("settings.remoteAsr.region.title")}
            description={t("settings.remoteAsr.region.description")}
            descriptionMode="tooltip"
            grouped={true}
          >
            <select
              value={region}
              onChange={(e) =>
                updateSetting("remote_asr_region", e.target.value)
              }
              disabled={isUpdating("remote_asr_region")}
              className="w-56 rounded-lg bg-surface-elevated border border-line px-2.5 py-1.5 text-xs text-text focus:outline-none focus:ring-1 focus:ring-logo-primary"
            >
              {REGIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {t(opt.labelKey)}
                </option>
              ))}
            </select>
          </SettingContainer>

          {region === "custom" ? (
            <SettingContainer
              title={t("settings.remoteAsr.customUrl.title")}
              description={t("settings.remoteAsr.customUrl.description")}
              descriptionMode="tooltip"
              grouped={true}
            >
              <Input
                type="text"
                value={customUrl}
                onChange={(e) =>
                  updateSetting("remote_asr_custom_url", e.target.value || null)
                }
                placeholder={t("settings.remoteAsr.customUrl.placeholder")}
                className="w-64 text-xs"
              />
            </SettingContainer>
          ) : (
            <SettingContainer
              title={t("settings.remoteAsr.workspaceId.title")}
              description={t("settings.remoteAsr.workspaceId.description")}
              descriptionMode="tooltip"
              grouped={true}
            >
              <Input
                type="text"
                value={workspaceId}
                onChange={(e) =>
                  updateSetting(
                    "remote_asr_workspace_id",
                    e.target.value || null,
                  )
                }
                placeholder={t("settings.remoteAsr.workspaceId.placeholder")}
                className="w-56 text-xs"
              />
            </SettingContainer>
          )}

          <SettingContainer
            title={t("settings.remoteAsr.apiKey.title")}
            description={t("settings.remoteAsr.apiKey.description")}
            descriptionMode="tooltip"
            grouped={true}
          >
            <Input
              type="password"
              value={apiKey}
              onChange={(e) =>
                updateSetting("remote_asr_api_key", e.target.value || null)
              }
              placeholder={t("settings.remoteAsr.apiKey.placeholder")}
              className="w-64 text-xs"
            />
          </SettingContainer>

          <SettingContainer
            title={t("settings.remoteAsr.model.title")}
            description={t("settings.remoteAsr.model.description")}
            descriptionMode="tooltip"
            grouped={true}
          >
            <Input
              type="text"
              value={modelInputValue}
              onChange={(e) =>
                updateSetting("remote_asr_model", e.target.value || null)
              }
              placeholder={DEFAULT_REMOTE_ASR_MODEL}
              className="w-56 text-xs"
            />
          </SettingContainer>

          <ToggleSwitch
            checked={disfluencyRemoval}
            onChange={(next) =>
              updateSetting("remote_asr_disfluency_removal", next)
            }
            isUpdating={isUpdating("remote_asr_disfluency_removal")}
            label={t("settings.remoteAsr.disfluencyRemoval.label")}
            description={t("settings.remoteAsr.disfluencyRemoval.description")}
            descriptionMode="tooltip"
            grouped={true}
          />
        </>
      )}
    </SettingsGroup>
  );
};
