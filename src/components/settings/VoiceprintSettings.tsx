import React, { useCallback, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { listen } from "@tauri-apps/api/event";
import {
  CheckCircle2,
  Download,
  Mic,
  ShieldCheck,
  Square,
  Trash2,
  XCircle,
} from "lucide-react";
import {
  commands,
  type VoiceprintDownloadProgress,
  type VoiceprintEnrollResult,
  type VoiceprintScope,
  type VoiceprintSensitivity,
  type VoiceprintStatus,
  type VoiceprintTestResult,
} from "@/bindings";
import { useSettings } from "../../hooks/useSettings";
import { SettingsGroup } from "../ui/SettingsGroup";
import { SettingContainer } from "../ui/SettingContainer";
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { Dropdown } from "../ui/Dropdown";
import { Button } from "../ui/Button";

type CaptureMode = "idle" | "enrolling" | "testing";

export const VoiceprintSettings: React.FC = React.memo(() => {
  const { t } = useTranslation();
  const { getSetting, updateSetting, isUpdating, refreshSettings } =
    useSettings();

  const [status, setStatus] = useState<VoiceprintStatus | null>(null);
  const [downloadProgress, setDownloadProgress] =
    useState<VoiceprintDownloadProgress | null>(null);
  const [downloading, setDownloading] = useState(false);
  const [captureMode, setCaptureMode] = useState<CaptureMode>("idle");
  const captureModeRef = useRef<CaptureMode>("idle");
  const downloadInFlightRef = useRef(false);
  const [busy, setBusy] = useState(false);

  const updateCaptureMode = useCallback((mode: CaptureMode) => {
    captureModeRef.current = mode;
    setCaptureMode(mode);
  }, []);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [lastEnroll, setLastEnroll] = useState<VoiceprintEnrollResult | null>(
    null,
  );
  const [lastTest, setLastTest] = useState<VoiceprintTestResult | null>(null);

  const enabled = Boolean(getSetting("voiceprint_enabled"));
  const scope = (getSetting("voiceprint_scope") ||
    "hands_free_only") as VoiceprintScope;
  const sensitivity = (getSetting("voiceprint_sensitivity") ||
    "balanced") as VoiceprintSensitivity;
  const segmentFilter = getSetting("voiceprint_segment_filter") ?? true;

  const refreshStatus = useCallback(async () => {
    try {
      const next = await commands.getVoiceprintStatus();
      setStatus(next);
      setDownloading(next.model_downloading);
    } catch (err) {
      setErrorMessage(String(err));
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
  }, [refreshStatus]);

  useEffect(() => {
    const unlistenPromise = listen<VoiceprintDownloadProgress>(
      "voiceprint-download-progress",
      (event) => {
        setDownloadProgress(event.payload);
      },
    );
    return () => {
      void unlistenPromise.then((unlisten) => unlisten());
    };
  }, []);

  useEffect(() => {
    return () => {
      if (captureModeRef.current !== "idle") {
        void commands.cancelVoiceprintCapture();
      }
    };
  }, []);

  const handleDownloadModel = async () => {
    if (downloadInFlightRef.current) return;
    downloadInFlightRef.current = true;
    setErrorMessage(null);
    setDownloading(true);
    setDownloadProgress(null);
    try {
      const res = await commands.downloadVoiceprintModel();
      if (res.status === "ok") {
        setStatus(res.data);
      } else {
        setErrorMessage(res.error);
      }
    } catch (err) {
      setErrorMessage(String(err));
    } finally {
      downloadInFlightRef.current = false;
      setDownloading(false);
      setDownloadProgress(null);
    }
  };

  const handleDeleteModel = async () => {
    setErrorMessage(null);
    setBusy(true);
    try {
      const res = await commands.deleteVoiceprintModel();
      if (res.status === "ok") {
        setStatus(res.data);
        setLastTest(null);
        await refreshSettings();
      } else {
        setErrorMessage(res.error);
      }
    } catch (err) {
      setErrorMessage(String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleStartCapture = async (mode: Exclude<CaptureMode, "idle">) => {
    setErrorMessage(null);
    setBusy(true);
    try {
      const res = await commands.startVoiceprintCapture();
      if (res.status === "ok") {
        updateCaptureMode(mode);
      } else {
        setErrorMessage(res.error);
      }
    } catch (err) {
      setErrorMessage(String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleStopEnroll = async () => {
    setErrorMessage(null);
    setBusy(true);
    try {
      const res = await commands.stopAndEnrollVoiceprintSample();
      if (res.status === "ok") {
        setLastEnroll(res.data);
        await refreshStatus();
      } else {
        setErrorMessage(res.error);
      }
    } catch (err) {
      setErrorMessage(String(err));
    } finally {
      updateCaptureMode("idle");
      setBusy(false);
    }
  };

  const handleStopTest = async () => {
    setErrorMessage(null);
    setBusy(true);
    try {
      const res = await commands.stopAndVerifyVoiceprintTest();
      if (res.status === "ok") {
        setLastTest(res.data);
      } else {
        setErrorMessage(res.error);
      }
    } catch (err) {
      setErrorMessage(String(err));
    } finally {
      updateCaptureMode("idle");
      setBusy(false);
    }
  };

  const handleCancelCapture = async () => {
    updateCaptureMode("idle");
    try {
      await commands.cancelVoiceprintCapture();
    } catch (err) {
      setErrorMessage(String(err));
    }
  };

  const handleDeleteProfile = async () => {
    setErrorMessage(null);
    setBusy(true);
    try {
      const res = await commands.deleteVoiceprintProfile();
      if (res.status === "ok") {
        setStatus(res.data);
        setLastEnroll(null);
        setLastTest(null);
        await refreshSettings();
      } else {
        setErrorMessage(res.error);
      }
    } catch (err) {
      setErrorMessage(String(err));
    } finally {
      setBusy(false);
    }
  };

  const scopeOptions = [
    {
      value: "hands_free_only",
      label: t("settings.voiceprint.scope.options.handsFreeOnly"),
      description: t("settings.voiceprint.scope.descriptions.handsFreeOnly"),
    },
    {
      value: "always",
      label: t("settings.voiceprint.scope.options.always"),
      description: t("settings.voiceprint.scope.descriptions.always"),
    },
  ];

  const sensitivityOptions = [
    {
      value: "relaxed",
      label: t("settings.voiceprint.sensitivity.options.relaxed"),
      description: t("settings.voiceprint.sensitivity.descriptions.relaxed"),
    },
    {
      value: "balanced",
      label: t("settings.voiceprint.sensitivity.options.balanced"),
      description: t("settings.voiceprint.sensitivity.descriptions.balanced"),
    },
    {
      value: "strict",
      label: t("settings.voiceprint.sensitivity.options.strict"),
      description: t("settings.voiceprint.sensitivity.descriptions.strict"),
    },
  ];

  const modelReady = Boolean(status?.model_downloaded);
  const profileReady = Boolean(status?.profile_enrolled);
  const sampleCount = status?.sample_count ?? 0;
  const recommendedSamples = status?.recommended_samples ?? 3;
  const canEnable = modelReady && profileReady;
  const promptIndex = sampleCount % 3;
  const enrollPromptKey =
    promptIndex === 0
      ? "settings.voiceprint.enrollment.prompts.first"
      : promptIndex === 1
        ? "settings.voiceprint.enrollment.prompts.second"
        : "settings.voiceprint.enrollment.prompts.third";

  const testAccepted = lastTest ? lastTest.decision !== "reject" : false;

  return (
    <SettingsGroup title={t("settings.voiceprint.title")}>
      <ToggleSwitch
        checked={enabled && canEnable}
        onChange={(next) => updateSetting("voiceprint_enabled", next)}
        isUpdating={isUpdating("voiceprint_enabled")}
        disabled={!canEnable}
        label={t("settings.voiceprint.enabled.label")}
        description={t("settings.voiceprint.enabled.description")}
        descriptionMode="tooltip"
        grouped={true}
      />

      <SettingContainer
        title={t("settings.voiceprint.model.title")}
        description={t("settings.voiceprint.model.description", {
          sizeMb: status?.model_size_mb ?? 25,
        })}
        descriptionMode="inline"
        grouped={true}
      >
        <div className="flex items-center gap-2">
          {modelReady ? (
            <>
              <span className="inline-flex items-center gap-1 text-xs text-text/80">
                <ShieldCheck className="w-4 h-4 text-logo-primary" />
                {t("settings.voiceprint.model.ready")}
              </span>
              <Button
                variant="danger-ghost"
                size="sm"
                onClick={handleDeleteModel}
                disabled={busy || captureMode !== "idle"}
                aria-label={t("settings.voiceprint.model.delete")}
                title={t("settings.voiceprint.model.delete")}
              >
                <Trash2 className="w-3.5 h-3.5" />
              </Button>
            </>
          ) : (
            <Button
              variant="primary-soft"
              size="sm"
              onClick={handleDownloadModel}
              disabled={downloading}
            >
              <span className="inline-flex items-center gap-1.5">
                <Download className="w-3.5 h-3.5" />
                {downloading
                  ? t("settings.voiceprint.model.downloading", {
                      percent: Math.round(downloadProgress?.percentage ?? 0),
                    })
                  : t("settings.voiceprint.model.download")}
              </span>
            </Button>
          )}
        </div>
      </SettingContainer>

      {modelReady && (
        <div className="px-4 py-3 space-y-3 border-t border-mid-gray/15">
          <div className="flex items-center justify-between gap-3">
            <div>
              <p className="text-sm font-medium text-text">
                {t("settings.voiceprint.enrollment.title")}
              </p>
              <p className="text-xs text-mid-gray">
                {t("settings.voiceprint.enrollment.progress", {
                  count: sampleCount,
                  recommended: recommendedSamples,
                })}
              </p>
            </div>
            <div className="flex items-center gap-2">
              {captureMode === "enrolling" ? (
                <>
                  <Button
                    variant="primary"
                    size="sm"
                    onClick={handleStopEnroll}
                    disabled={busy}
                  >
                    <span className="inline-flex items-center gap-1.5">
                      <Square className="w-3.5 h-3.5" />
                      {t("settings.voiceprint.enrollment.stopAndSave")}
                    </span>
                  </Button>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={handleCancelCapture}
                    disabled={busy}
                  >
                    {t("settings.voiceprint.enrollment.cancel")}
                  </Button>
                </>
              ) : (
                <Button
                  variant="primary-soft"
                  size="sm"
                  onClick={() => handleStartCapture("enrolling")}
                  disabled={busy || captureMode !== "idle"}
                >
                  <span className="inline-flex items-center gap-1.5">
                    <Mic className="w-3.5 h-3.5" />
                    {t("settings.voiceprint.enrollment.recordSample")}
                  </span>
                </Button>
              )}

              {profileReady && captureMode === "idle" && (
                <Button
                  variant="danger-ghost"
                  size="sm"
                  onClick={handleDeleteProfile}
                  disabled={busy}
                >
                  {t("settings.voiceprint.enrollment.clear")}
                </Button>
              )}
            </div>
          </div>

          <div className="rounded-lg bg-surface-control px-3 py-2 text-xs text-text/85">
            <span className="text-mid-gray mr-1.5">
              {t("settings.voiceprint.enrollment.promptLabel")}
            </span>
            <span>{t(enrollPromptKey)}</span>
          </div>

          {lastEnroll && (
            <p className="text-xs text-text/75">
              {t("settings.voiceprint.enrollment.savedSummary", {
                count: lastEnroll.sample_count,
                durationMs: lastEnroll.quality.duration_ms,
                consistency: Math.round(lastEnroll.consistency * 100),
              })}
            </p>
          )}

          {profileReady && (
            <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-mid-gray/10">
              <div className="flex items-center gap-2">
                {captureMode === "testing" ? (
                  <>
                    <Button
                      variant="primary"
                      size="sm"
                      onClick={handleStopTest}
                      disabled={busy}
                    >
                      <span className="inline-flex items-center gap-1.5">
                        <Square className="w-3.5 h-3.5" />
                        {t("settings.voiceprint.test.stopAndCheck")}
                      </span>
                    </Button>
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={handleCancelCapture}
                      disabled={busy}
                    >
                      {t("settings.voiceprint.enrollment.cancel")}
                    </Button>
                  </>
                ) : (
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => handleStartCapture("testing")}
                    disabled={busy || captureMode !== "idle"}
                  >
                    <span className="inline-flex items-center gap-1.5">
                      <Mic className="w-3.5 h-3.5" />
                      {t("settings.voiceprint.test.start")}
                    </span>
                  </Button>
                )}
              </div>

              {lastTest && (
                <div className="inline-flex items-center gap-1.5 text-xs">
                  {testAccepted ? (
                    <CheckCircle2 className="w-4 h-4 text-logo-primary" />
                  ) : (
                    <XCircle className="w-4 h-4 text-error" />
                  )}
                  <span>
                    {testAccepted
                      ? t("settings.voiceprint.test.matched", {
                          score: Math.round(lastTest.score * 100),
                          inferMs: lastTest.infer_ms,
                        })
                      : t("settings.voiceprint.test.rejected", {
                          score: Math.round(lastTest.score * 100),
                          inferMs: lastTest.infer_ms,
                        })}
                  </span>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {errorMessage && (
        <div className="px-4 py-2 border-t border-mid-gray/15">
          <p className="text-xs text-error break-words">{errorMessage}</p>
        </div>
      )}

      {canEnable && (
        <>
          <SettingContainer
            title={t("settings.voiceprint.scope.title")}
            description={t("settings.voiceprint.scope.description")}
            descriptionMode="tooltip"
            grouped={true}
          >
            <Dropdown
              options={scopeOptions}
              menuClassName="right-0 w-80 max-w-[calc(100vw-2rem)]"
              selectedValue={scope}
              onSelect={(value) =>
                updateSetting("voiceprint_scope", value as VoiceprintScope)
              }
              disabled={isUpdating("voiceprint_scope")}
            />
          </SettingContainer>

          <SettingContainer
            title={t("settings.voiceprint.sensitivity.title")}
            description={t("settings.voiceprint.sensitivity.description")}
            descriptionMode="tooltip"
            grouped={true}
          >
            <Dropdown
              options={sensitivityOptions}
              menuClassName="right-0 w-80 max-w-[calc(100vw-2rem)]"
              selectedValue={sensitivity}
              onSelect={(value) =>
                updateSetting(
                  "voiceprint_sensitivity",
                  value as VoiceprintSensitivity,
                )
              }
              disabled={isUpdating("voiceprint_sensitivity")}
            />
          </SettingContainer>

          <ToggleSwitch
            checked={segmentFilter}
            onChange={(next) =>
              updateSetting("voiceprint_segment_filter", next)
            }
            isUpdating={isUpdating("voiceprint_segment_filter")}
            label={t("settings.voiceprint.segmentFilter.label")}
            description={t("settings.voiceprint.segmentFilter.description")}
            descriptionMode="tooltip"
            grouped={true}
          />
        </>
      )}
    </SettingsGroup>
  );
});
