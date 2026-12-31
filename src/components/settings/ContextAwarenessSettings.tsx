import React, { useCallback, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { listen } from "@tauri-apps/api/event";
import { CheckCircle2, Download, Trash2, X } from "lucide-react";
import { commands, type OcrModelStatus } from "@/bindings";

interface OcrModelDownloadProgress {
  downloaded: number;
  total: number;
  percentage: number;
}
import { ToggleSwitch } from "../ui/ToggleSwitch";
import { SettingContainer } from "../ui/SettingContainer";
import { Button } from "../ui/Button";
import { Input } from "../ui/Input";
import { ApiKeyField } from "./PostProcessingSettingsApi/ApiKeyField";
import { useSettings } from "../../hooks/useSettings";

interface ContextAwarenessSettingsProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

export const ContextAwarenessSettings: React.FC<ContextAwarenessSettingsProps> =
  React.memo(({ descriptionMode = "tooltip", grouped = true }) => {
    const { t } = useTranslation();
    const { getSetting, updateSetting, isUpdating } = useSettings();

    const providerId = getSetting("post_process_provider_id") || "";
    const isAppleIntelligence = providerId === "apple_intelligence";

    const editorEnabled = getSetting("context_editor_enabled") ?? true;
    const sessionMemoryEnabled =
      getSetting("context_session_memory_enabled") ?? true;
    const screenOcrEnabled = getSetting("context_screen_ocr_enabled") ?? true;
    const multimodalEnabled =
      getSetting("context_multimodal_screenshot_enabled") ?? false;
    const decisionEnabled = getSetting("decision_enabled") ?? false;
    const decisionApiKey = getSetting("decision_api_key") ?? "";
    const decisionBaseUrl = getSetting("decision_base_url") ?? "";

    const [decisionBaseUrlDraft, setDecisionBaseUrlDraft] =
      useState(decisionBaseUrl);

    useEffect(() => {
      setDecisionBaseUrlDraft(decisionBaseUrl);
    }, [decisionBaseUrl]);

    const [ocrStatus, setOcrStatus] = useState<OcrModelStatus | null>(null);
    const [downloadProgress, setDownloadProgress] =
      useState<OcrModelDownloadProgress | null>(null);
    const [cancelling, setCancelling] = useState(false);
    const [busy, setBusy] = useState(false);
    const [errorMessage, setErrorMessage] = useState<string | null>(null);
    const mountedRef = useRef(true);
    const downloadInFlightRef = useRef(false);
    const cancelledLocalRef = useRef(false);

    useEffect(() => {
      mountedRef.current = true;
      return () => {
        mountedRef.current = false;
      };
    }, []);

    const refreshOcrStatus = useCallback(async () => {
      try {
        const next = await commands.getOcrModelStatus();
        if (mountedRef.current) {
          setOcrStatus(next);
          if (!next.downloading) {
            setDownloadProgress(null);
            setCancelling(false);
            cancelledLocalRef.current = false;
          }
        }
      } catch {
        // Ignore in non-Tauri preview/test environments without OCR backend command.
      }
    }, []);

    useEffect(() => {
      if (!isAppleIntelligence) {
        void refreshOcrStatus();
      }
    }, [isAppleIntelligence, refreshOcrStatus]);

    useEffect(() => {
      if (isAppleIntelligence) return;
      let active = true;

      const unlistenProgressPromise = listen<OcrModelDownloadProgress>(
        "ocr-model-download-progress",
        (event) => {
          if (!active || !mountedRef.current || cancelledLocalRef.current) {
            return;
          }
          if (event.payload.percentage >= 100) {
            setDownloadProgress(null);
            void refreshOcrStatus();
          } else {
            setDownloadProgress(event.payload);
          }
        },
      ).catch(() => null);

      const unlistenStatusPromise = listen<OcrModelStatus>(
        "ocr-model-status-changed",
        (event) => {
          if (!active || !mountedRef.current) return;
          setOcrStatus(event.payload);
          if (!event.payload.downloading) {
            setDownloadProgress(null);
            setCancelling(false);
            cancelledLocalRef.current = false;
          }
        },
      ).catch(() => null);

      return () => {
        active = false;
        void unlistenProgressPromise.then((unlisten) => unlisten?.());
        void unlistenStatusPromise.then((unlisten) => unlisten?.());
      };
    }, [isAppleIntelligence, refreshOcrStatus]);

    const handleDownloadOcrModel = async () => {
      if (downloadInFlightRef.current) return;
      downloadInFlightRef.current = true;
      cancelledLocalRef.current = false;
      setCancelling(false);
      setErrorMessage(null);
      setDownloadProgress(null);
      setOcrStatus((prev) => (prev ? { ...prev, downloading: true } : prev));
      try {
        const res = await commands.downloadOcrModel();
        if (!mountedRef.current) return;
        if (res.status === "ok") {
          setOcrStatus(res.data);
        } else {
          setErrorMessage(res.error);
          await refreshOcrStatus();
        }
      } catch (err) {
        if (mountedRef.current) {
          setErrorMessage(String(err));
          await refreshOcrStatus();
        }
      } finally {
        downloadInFlightRef.current = false;
        if (mountedRef.current) {
          setDownloadProgress(null);
          setCancelling(false);
        }
      }
    };

    const handleCancelOcrDownload = async () => {
      if (cancelling) return;
      cancelledLocalRef.current = true;
      setCancelling(true);
      setErrorMessage(null);
      setDownloadProgress(null);
      try {
        const next = await commands.cancelOcrModelDownload();
        if (mountedRef.current) {
          setOcrStatus(next);
          if (!next.downloading) {
            setCancelling(false);
            cancelledLocalRef.current = false;
          }
        }
      } catch (err) {
        if (mountedRef.current) {
          setCancelling(false);
          cancelledLocalRef.current = false;
          setErrorMessage(String(err));
        }
      }
    };

    const handleDeleteOcrModel = async () => {
      setErrorMessage(null);
      setBusy(true);
      try {
        const res = await commands.deleteOcrModel();
        if (!mountedRef.current) return;
        if (res.status === "ok") {
          setOcrStatus(res.data);
        } else {
          setErrorMessage(res.error);
        }
      } catch (err) {
        if (mountedRef.current) {
          setErrorMessage(String(err));
        }
      } finally {
        if (mountedRef.current) {
          setBusy(false);
        }
      }
    };

    const showOcrModelCard =
      !isAppleIntelligence &&
      screenOcrEnabled &&
      ocrStatus !== null &&
      (ocrStatus.recommended || ocrStatus.downloaded || ocrStatus.downloading);

    const isDownloading = Boolean(ocrStatus?.downloading && !cancelling);
    const pct = Math.round(downloadProgress?.percentage ?? 0);
    const sizeMb = ocrStatus?.size_mb ?? 15;

    const backendLabel =
      ocrStatus?.active_backend === "paddle_ocr"
        ? t("settings.postProcessing.context.ocrModel.backendPaddle")
        : ocrStatus?.active_backend === "macos_vision"
          ? t("settings.postProcessing.context.ocrModel.backendVision")
          : t("settings.postProcessing.context.ocrModel.backendWinrt");

    return (
      <>
        <ToggleSwitch
          checked={editorEnabled}
          onChange={(value) => updateSetting("context_editor_enabled", value)}
          isUpdating={isUpdating("context_editor_enabled")}
          label={t("settings.postProcessing.context.editor.label")}
          description={t("settings.postProcessing.context.editor.description")}
          descriptionMode={descriptionMode}
          grouped={grouped}
        />
        <ToggleSwitch
          checked={sessionMemoryEnabled}
          onChange={(value) =>
            updateSetting("context_session_memory_enabled", value)
          }
          isUpdating={isUpdating("context_session_memory_enabled")}
          label={t("settings.postProcessing.context.sessionMemory.label")}
          description={t(
            "settings.postProcessing.context.sessionMemory.description",
          )}
          descriptionMode={descriptionMode}
          grouped={grouped}
        />
        {!isAppleIntelligence && (
          <>
            <ToggleSwitch
              checked={multimodalEnabled}
              onChange={(value) =>
                updateSetting("context_multimodal_screenshot_enabled", value)
              }
              isUpdating={isUpdating("context_multimodal_screenshot_enabled")}
              label={t("settings.postProcessing.context.multimodal.label")}
              description={t(
                "settings.postProcessing.context.multimodal.description",
              )}
              descriptionMode={descriptionMode}
              grouped={grouped}
            />
            <ToggleSwitch
              checked={decisionEnabled}
              onChange={(value) => updateSetting("decision_enabled", value)}
              isUpdating={isUpdating("decision_enabled")}
              label={t("settings.postProcessing.context.decision.label")}
              description={t(
                "settings.postProcessing.context.decision.description",
              )}
              descriptionMode={descriptionMode}
              grouped={grouped}
            />
            {decisionEnabled && (
              <>
                <SettingContainer
                  title={t(
                    "settings.postProcessing.context.decision.apiKey.label",
                  )}
                  description={t(
                    "settings.postProcessing.context.decision.apiKey.description",
                  )}
                  descriptionMode={descriptionMode}
                  layout="horizontal"
                  grouped={grouped}
                >
                  <div className="flex items-center gap-2">
                    <ApiKeyField
                      value={decisionApiKey}
                      onBlur={(value) => {
                        const next = value.trim() || null;
                        if (next !== (decisionApiKey.trim() || null)) {
                          void updateSetting("decision_api_key", next);
                        }
                      }}
                      placeholder={t(
                        "settings.postProcessing.context.decision.apiKey.placeholder",
                      )}
                      disabled={isUpdating("decision_api_key")}
                      className="w-full min-w-0 sm:min-w-[240px]"
                    />
                  </div>
                </SettingContainer>
                <SettingContainer
                  title={t(
                    "settings.postProcessing.context.decision.baseUrl.label",
                  )}
                  description={t(
                    "settings.postProcessing.context.decision.baseUrl.description",
                  )}
                  descriptionMode={descriptionMode}
                  layout="horizontal"
                  grouped={grouped}
                >
                  <div className="flex items-center gap-2">
                    <Input
                      type="text"
                      value={decisionBaseUrlDraft}
                      onChange={(event) =>
                        setDecisionBaseUrlDraft(event.target.value)
                      }
                      onBlur={() => {
                        const next = decisionBaseUrlDraft.trim() || null;
                        if (next !== (decisionBaseUrl.trim() || null)) {
                          void updateSetting("decision_base_url", next);
                        }
                      }}
                      placeholder={t(
                        "settings.postProcessing.context.decision.baseUrl.placeholder",
                      )}
                      variant="compact"
                      disabled={isUpdating("decision_base_url")}
                      className="flex-1 w-full min-w-0 sm:min-w-[240px]"
                    />
                  </div>
                </SettingContainer>
              </>
            )}
            <ToggleSwitch
              checked={screenOcrEnabled}
              onChange={(value) =>
                updateSetting("context_screen_ocr_enabled", value)
              }
              isUpdating={isUpdating("context_screen_ocr_enabled")}
              label={t("settings.postProcessing.context.screenOcr.label")}
              description={
                multimodalEnabled && screenOcrEnabled
                  ? `${t("settings.postProcessing.context.screenOcr.description")} ${t("settings.postProcessing.context.ocrModel.standbyNote")}`
                  : t("settings.postProcessing.context.screenOcr.description")
              }
              descriptionMode={descriptionMode}
              grouped={grouped}
            />
            {showOcrModelCard && ocrStatus && (
              <SettingContainer
                title={
                  <span className="inline-flex items-center gap-1.5">
                    <span>
                      {t("settings.postProcessing.context.ocrModel.label")}
                    </span>
                    <span className="text-xs font-normal text-mid-gray tabular-nums">
                      ~{sizeMb} MB
                    </span>
                  </span>
                }
                description={t(
                  "settings.postProcessing.context.ocrModel.description",
                  { size: sizeMb },
                )}
                descriptionMode={descriptionMode}
                grouped={grouped}
                layout="stacked"
              >
                <div className="flex flex-col gap-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs text-mid-gray">
                      {backendLabel}
                    </span>
                    <div className="flex items-center gap-2">
                      {isDownloading || cancelling ? (
                        <Button
                          variant="secondary"
                          size="sm"
                          disabled={cancelling}
                          onClick={handleCancelOcrDownload}
                        >
                          <X className="w-3.5 h-3.5 mr-1" aria-hidden="true" />
                          {t("settings.postProcessing.context.ocrModel.cancel")}
                        </Button>
                      ) : ocrStatus.downloaded ? (
                        <>
                          <span className="inline-flex items-center gap-1 text-xs text-logo-primary">
                            <CheckCircle2
                              className="w-3.5 h-3.5"
                              aria-hidden="true"
                            />
                            {t(
                              "settings.postProcessing.context.ocrModel.downloaded",
                            )}
                          </span>
                          <Button
                            variant="secondary"
                            size="sm"
                            disabled={busy}
                            onClick={handleDeleteOcrModel}
                          >
                            <Trash2
                              className="w-3.5 h-3.5 mr-1"
                              aria-hidden="true"
                            />
                            {t(
                              "settings.postProcessing.context.ocrModel.delete",
                            )}
                          </Button>
                        </>
                      ) : (
                        <Button
                          variant="primary"
                          size="sm"
                          disabled={busy}
                          onClick={handleDownloadOcrModel}
                        >
                          <span className="inline-flex items-center gap-1">
                            <Download
                              className="w-3.5 h-3.5"
                              aria-hidden="true"
                            />
                            {t(
                              "settings.postProcessing.context.ocrModel.download",
                            )}
                          </span>
                        </Button>
                      )}
                    </div>
                  </div>
                  {isDownloading && (
                    <div className="flex flex-col gap-1">
                      <div
                        role="progressbar"
                        aria-valuenow={pct}
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-label={t(
                          "settings.postProcessing.context.ocrModel.label",
                        )}
                        className="w-full h-1.5 bg-mid-gray/20 rounded-full overflow-hidden"
                      >
                        <div
                          className="h-full bg-logo-primary transition-all duration-150"
                          style={{
                            width: `${Math.min(100, Math.max(0, pct))}%`,
                          }}
                        />
                      </div>
                      <span className="text-xs text-mid-gray">
                        {t(
                          "settings.postProcessing.context.ocrModel.downloading",
                          { percent: pct },
                        )}
                      </span>
                    </div>
                  )}
                  {errorMessage && (
                    <p role="alert" className="text-xs text-error break-words">
                      {errorMessage}
                    </p>
                  )}
                </div>
              </SettingContainer>
            )}
          </>
        )}
      </>
    );
  });

ContextAwarenessSettings.displayName = "ContextAwarenessSettings";
