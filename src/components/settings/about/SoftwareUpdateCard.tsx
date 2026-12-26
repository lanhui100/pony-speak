import React from "react";
import { useTranslation } from "react-i18next";
import { openUrl } from "@tauri-apps/plugin-opener";
import {
  ArrowUpCircle,
  Check,
  ExternalLink,
  Loader2,
  RefreshCw,
  RotateCw,
  TriangleAlert,
} from "lucide-react";
import { SettingsGroup } from "../../ui/SettingsGroup";
import { SettingContainer } from "../../ui/SettingContainer";
import { Button } from "../../ui/Button";
import { ProgressBar } from "../../shared";
import { UpdateChecksToggle } from "../UpdateChecksToggle";
import { ShowWhatsNewOnUpdate } from "../ShowWhatsNewOnUpdate";
import { useSettings } from "../../../hooks/useSettings";
import {
  selectHasUpdate,
  selectReleasePageUrl,
  useUpdateStore,
} from "../../../stores/updateStore";
import type { UpdateCheckErrorCode } from "../../../lib/update/updateCheck";

function formatCheckDate(ms: number | null, locale: string): string | null {
  if (ms === null || !Number.isFinite(ms)) return null;
  try {
    return new Intl.DateTimeFormat(locale, {
      year: "numeric",
      month: "short",
      day: "numeric",
    }).format(new Date(ms));
  } catch {
    return null;
  }
}

export const SoftwareUpdateCard: React.FC = () => {
  const { t, i18n } = useTranslation();
  const { settings, updateChecksLocked } = useSettings();

  const currentVersion = useUpdateStore((s) => s.currentVersion);
  const status = useUpdateStore((s) => s.status);
  const latest = useUpdateStore((s) => s.latest);
  const errorCode = useUpdateStore((s) => s.errorCode);
  const lastCheckedAtMs = useUpdateStore((s) => s.lastCheckedAtMs);
  const signedStatus = useUpdateStore((s) => s.signedStatus);
  const signedCandidate = useUpdateStore((s) => s.signedCandidate);
  const downloadProgress = useUpdateStore((s) => s.downloadProgress);
  const signedError = useUpdateStore((s) => s.signedError);
  const relaunchError = useUpdateStore((s) => s.relaunchError);
  const checkForUpdates = useUpdateStore((s) => s.checkForUpdates);
  const installSignedUpdate = useUpdateStore((s) => s.installSignedUpdate);
  const retryRelaunch = useUpdateStore((s) => s.retryRelaunch);

  const hasUpdate = useUpdateStore(selectHasUpdate);
  const releasePageUrl = useUpdateStore(selectReleasePageUrl);

  const updateChecksEnabled =
    (settings?.update_checks_enabled ?? true) && updateChecksLocked !== true;

  const isChecking = status === "checking" || signedStatus === "checking";
  const isInstalling =
    signedStatus === "downloading" || signedStatus === "installing";
  const isSignedReady =
    signedStatus === "available" && signedCandidate !== null;
  const isRelaunchFailed =
    signedStatus === "relaunch-failed" || relaunchError;

  const latestVersionLabel =
    signedCandidate?.version ?? latest?.tagName?.replace(/^[vV]/, "") ?? "";
  const lastCheckedLabel = formatCheckDate(lastCheckedAtMs, i18n.language);

  const describeError = (code: UpdateCheckErrorCode | null): string => {
    switch (code) {
      case "rate-limited":
        return t("settings.about.update.errors.rateLimited");
      case "timeout":
        return t("settings.about.update.errors.timeout");
      case "malformed":
        return t("settings.about.update.errors.malformed");
      default:
        return t("settings.about.update.errors.network");
    }
  };

  // Dual-mode primary action modeled after pony-agent:
  // Relaunch failed -> Restart now
  // Installing -> Updating...
  // Checking -> Checking...
  // Signed update ready -> Install update
  // Otherwise -> Check for updates
  const getPrimaryLabel = () => {
    if (isRelaunchFailed) return t("settings.about.update.restartNow");
    if (isInstalling) {
      return downloadProgress > 0 && downloadProgress < 100
        ? t("footer.downloading", { progress: downloadProgress })
        : t("settings.about.update.updating");
    }
    if (isChecking) return t("settings.about.update.checking");
    if (isSignedReady) return t("settings.about.update.installNow");
    return t("settings.about.update.checkNow");
  };

  const handlePrimaryAction = () => {
    if (isChecking || isInstalling) return;
    if (isRelaunchFailed) {
      void retryRelaunch();
      return;
    }
    if (isSignedReady) {
      void installSignedUpdate();
      return;
    }
    void checkForUpdates(true);
  };

  const primaryDisabled =
    !updateChecksEnabled || isChecking || isInstalling;

  return (
    <SettingsGroup title={t("settings.about.update.title")}>
      <SettingContainer
        title={t("settings.about.version.title")}
        description={
          lastCheckedLabel
            ? t("settings.about.update.lastChecked", {
                date: lastCheckedLabel,
              })
            : t("settings.about.version.description")
        }
        grouped={true}
        layout="stacked"
      >
        <div className="flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              {/* eslint-disable-next-line i18next/no-literal-string */}
              <span className="text-sm font-mono font-medium text-text">
                v{currentVersion || "—"}
              </span>

              {hasUpdate && latestVersionLabel && !isRelaunchFailed && (
                <span className="inline-flex items-center gap-1.5 rounded-full bg-logo-primary/15 px-2.5 py-0.5 text-xs font-medium text-logo-primary">
                  <ArrowUpCircle className="h-3.5 w-3.5" />
                  {t("settings.about.update.newVersionBadge", {
                    version: latestVersionLabel,
                  })}
                </span>
              )}

              {!hasUpdate && status === "up-to-date" && !isChecking && (
                <span className="inline-flex items-center gap-1 rounded-full bg-surface-control px-2.5 py-0.5 text-xs text-ink-2">
                  <Check className="h-3.5 w-3.5 text-emerald-400" />
                  {t("footer.upToDate")}
                </span>
              )}
            </div>

            <div className="flex items-center gap-2">
              {hasUpdate && releasePageUrl && (
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => {
                    void openUrl(releasePageUrl);
                  }}
                >
                  <span className="inline-flex items-center gap-1.5">
                    {t("settings.about.update.viewReleaseNotes")}
                    <ExternalLink className="h-3.5 w-3.5" />
                  </span>
                </Button>
              )}

              <Button
                variant={
                  isSignedReady || isRelaunchFailed ? "primary" : "secondary"
                }
                size="sm"
                disabled={primaryDisabled}
                onClick={handlePrimaryAction}
              >
                <span className="inline-flex items-center gap-1.5 tabular-nums">
                  {isChecking || isInstalling ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : isRelaunchFailed ? (
                    <RotateCw className="h-3.5 w-3.5" />
                  ) : isSignedReady ? (
                    <ArrowUpCircle className="h-3.5 w-3.5" />
                  ) : (
                    <RefreshCw className="h-3.5 w-3.5" />
                  )}
                  {getPrimaryLabel()}
                </span>
              </Button>
            </div>
          </div>

          {isInstalling && (
            <ProgressBar
              progress={[
                {
                  id: "about-update",
                  percentage: downloadProgress,
                },
              ]}
              size="large"
            />
          )}

          {isRelaunchFailed && (
            <div className="flex items-center gap-2 rounded-lg bg-logo-primary/12 px-3 py-2 text-xs text-logo-primary">
              <TriangleAlert className="h-3.5 w-3.5 shrink-0" />
              <span>{t("settings.about.update.errors.relaunchFailed")}</span>
            </div>
          )}

          {!isRelaunchFailed && signedError && (
            <div className="flex items-center gap-2 rounded-lg bg-logo-primary/12 px-3 py-2 text-xs text-logo-primary">
              <TriangleAlert className="h-3.5 w-3.5 shrink-0" />
              <span>{t("settings.about.update.errors.signedFailed")}</span>
            </div>
          )}

          {!isRelaunchFailed && !signedError && status === "error" && (
            <div className="flex items-center gap-2 rounded-lg bg-surface-control px-3 py-2 text-xs text-ink-2">
              <TriangleAlert className="h-3.5 w-3.5 shrink-0 text-logo-primary" />
              <span>{describeError(errorCode)}</span>
            </div>
          )}
        </div>
      </SettingContainer>

      <UpdateChecksToggle descriptionMode="tooltip" grouped={true} />
      <ShowWhatsNewOnUpdate descriptionMode="tooltip" grouped={true} />
    </SettingsGroup>
  );
};
