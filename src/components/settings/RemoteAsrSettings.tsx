import React from "react";
import { useSettings } from "@/hooks/useSettings";
import { SettingsGroup } from "../ui/SettingsGroup";
import { SettingContainer } from "../ui/SettingContainer";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { Input } from "../ui/Input";

const DEFAULT_MODEL = "qwen-audio-4-asr-streaming";

const REGIONS = [
  { value: "beijing", label: "Beijing (cn-beijing)" },
  { value: "singapore", label: "Singapore (ap-southeast-1)" },
  { value: "frankfurt", label: "Frankfurt (eu-central-1)" },
  { value: "custom", label: "Custom WebSocket URL" },
] as const;

export const RemoteAsrSettings: React.FC = () => {
  const { getSetting, updateSetting, isUpdating } = useSettings();

  const enabled = Boolean(getSetting("remote_asr_enabled"));
  const region = getSetting("remote_asr_region") ?? "beijing";
  const workspaceId = getSetting("remote_asr_workspace_id") ?? "";
  const customUrl = getSetting("remote_asr_custom_url") ?? "";
  const apiKey = getSetting("remote_asr_api_key") ?? "";
  const model = getSetting("remote_asr_model") ?? DEFAULT_MODEL;
  const disfluencyRemoval = Boolean(
    getSetting("remote_asr_disfluency_removal"),
  );

  return (
    <SettingsGroup title="Remote ASR (Qwen-Audio-4)">
      <ToggleSwitch
        checked={enabled}
        onChange={(next) => updateSetting("remote_asr_enabled", next)}
        isUpdating={isUpdating("remote_asr_enabled")}
        label="Qwen-Audio-4 Streaming ASR"
        description="Use Alibaba Cloud Model Studio qwen-audio-4-asr-streaming over WebSocket instead of the local model for side-by-side quality and latency testing."
        descriptionMode="tooltip"
        grouped={true}
      />

      {enabled && (
        <>
          <SettingContainer
            title="Region / Endpoint"
            description="Choose the Alibaba Cloud Model Studio region or a custom WebSocket URL."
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
                  {opt.label}
                </option>
              ))}
            </select>
          </SettingContainer>

          {region === "custom" ? (
            <SettingContainer
              title="WebSocket URL"
              description="Full wss:// endpoint or base host (defaults to /api-ws/v1/inference)."
              descriptionMode="tooltip"
              grouped={true}
            >
              <Input
                type="text"
                value={customUrl}
                onChange={(e) =>
                  updateSetting("remote_asr_custom_url", e.target.value || null)
                }
                placeholder="wss://.../api-ws/v1/inference"
                className="w-64 text-xs"
              />
            </SettingContainer>
          ) : (
            <SettingContainer
              title="Workspace ID (Optional)"
              description="Alibaba Cloud Model Studio Workspace ID for wss://{WorkspaceId}.{region}.maas.aliyuncs.com. Leave blank to use the default DashScope host or DASHSCOPE_WORKSPACE_ID."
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
                placeholder="ws-xxxxxxxx (optional)"
                className="w-56 text-xs"
              />
            </SettingContainer>
          )}

          <SettingContainer
            title="DashScope API Key"
            description="Bearer token for Alibaba Cloud Model Studio. Falls back to DASHSCOPE_API_KEY env var when empty."
            descriptionMode="tooltip"
            grouped={true}
          >
            <Input
              type="password"
              value={apiKey}
              onChange={(e) =>
                updateSetting("remote_asr_api_key", e.target.value || null)
              }
              placeholder="sk-... (or DASHSCOPE_API_KEY)"
              className="w-64 text-xs"
            />
          </SettingContainer>

          <SettingContainer
            title="Model ID"
            description="DashScope streaming ASR model identifier."
            descriptionMode="tooltip"
            grouped={true}
          >
            <Input
              type="text"
              value={model}
              onChange={(e) =>
                updateSetting("remote_asr_model", e.target.value || null)
              }
              placeholder={DEFAULT_MODEL}
              className="w-56 text-xs"
            />
          </SettingContainer>

          <ToggleSwitch
            checked={disfluencyRemoval}
            onChange={(next) =>
              updateSetting("remote_asr_disfluency_removal", next)
            }
            isUpdating={isUpdating("remote_asr_disfluency_removal")}
            label="Built-in Text Refinement"
            description="Enable Qwen-Audio-4 disfluency_removal_enabled to remove fillers and self-corrections on the server."
            descriptionMode="tooltip"
            grouped={true}
          />
        </>
      )}
    </SettingsGroup>
  );
};
