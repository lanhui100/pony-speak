import React, { useState, useEffect, useRef, useCallback } from "react";
import { useTranslation } from "react-i18next";
import { listen } from "@tauri-apps/api/event";
import { openUrl } from "@tauri-apps/plugin-opener";
import { ProgressBar } from "../shared";
import { useSettings } from "../../hooks/useSettings";
import {
  selectHasUpdate,
  selectIsRelaunchFailed,
  selectReleasePageUrl,
  useUpdateStore,
} from "../../stores/updateStore";
import { PORTABLE_RELEASES_URL } from "./portableInstaller";

interface UpdateCheckerProps {
  className?: string;
}

const UpdateChecker: React.FC<UpdateCheckerProps> = ({ className = "" }) => {
  const { t } = useTranslation();
  const [showUpToDate, setShowUpToDate] = useState(false);

  const { settings, isLoading, updateChecksLocked } = useSettings();
  const settingsLoaded =
    !isLoading && settings !== null && updateChecksLocked !== null;
  const updateChecksEnabled =
    (settings?.update_checks_enabled ?? false) && updateChecksLocked === false;

  const status = useUpdateStore((s) => s.status);
  const signedStatus = useUpdateStore((s) => s.signedStatus);
  const signedCandidate = useUpdateStore((s) => s.signedCandidate);
  const downloadProgress = useUpdateStore((s) => s.downloadProgress);
  const showPortableDialog = useUpdateStore((s) => s.showPortableDialog);
  const portableInstallerUrl = useUpdateStore((s) => s.portableInstallerUrl);
  const initialize = useUpdateStore((s) => s.initialize);
  const checkForUpdates = useUpdateStore((s) => s.checkForUpdates);
  const installSignedUpdate = useUpdateStore((s) => s.installSignedUpdate);
  const retryRelaunch = useUpdateStore((s) => s.retryRelaunch);
  const setShowPortableDialog = useUpdateStore((s) => s.setShowPortableDialog);
  const resetForDisabled = useUpdateStore((s) => s.resetForDisabled);

  const hasUpdate = useUpdateStore(selectHasUpdate);
  const isRelaunchFailed = useUpdateStore(selectIsRelaunchFailed);
  const releasePageUrl = useUpdateStore(selectReleasePageUrl);

  const upToDateTimeoutRef = useRef<ReturnType<typeof setTimeout>>();
  const mountedRef = useRef(true);
  const enabledRef = useRef(updateChecksEnabled);
  enabledRef.current = updateChecksEnabled;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (upToDateTimeoutRef.current) {
        clearTimeout(upToDateTimeoutRef.current);
      }
    };
  }, []);

  const handleManualUpdateCheck = useCallback(async () => {
    if (!enabledRef.current) return;
    await checkForUpdates(true);
    if (!mountedRef.current || !enabledRef.current) return;
    const current = useUpdateStore.getState();
    const stillHasUpdate = selectHasUpdate(current);
    if (!stillHasUpdate && current.status === "up-to-date") {
      setShowUpToDate(true);
      if (upToDateTimeoutRef.current) {
        clearTimeout(upToDateTimeoutRef.current);
      }
      upToDateTimeoutRef.current = setTimeout(() => {
        if (mountedRef.current) {
          setShowUpToDate(false);
        }
      }, 3000);
    }
  }, [checkForUpdates]);

  useEffect(() => {
    if (!settingsLoaded) return;

    if (!updateChecksEnabled) {
      if (upToDateTimeoutRef.current) {
        clearTimeout(upToDateTimeoutRef.current);
      }
      setShowUpToDate(false);
      resetForDisabled();
      return;
    }

    void initialize(true);

    let disposed = false;
    let unlistenFn: (() => void) | null = null;

    listen("check-for-updates", () => {
      void handleManualUpdateCheck();
    })
      .then((fn) => {
        if (disposed) {
          fn();
        } else {
          unlistenFn = fn;
        }
      })
      .catch((error) => {
        console.warn("[pony-speak][update] failed to register listener", error);
      });

    return () => {
      disposed = true;
      if (upToDateTimeoutRef.current) {
        clearTimeout(upToDateTimeoutRef.current);
      }
      unlistenFn?.();
    };
  }, [
    settingsLoaded,
    updateChecksEnabled,
    initialize,
    resetForDisabled,
    handleManualUpdateCheck,
  ]);

  const isChecking = status === "checking" || signedStatus === "checking";
  const isInstalling =
    signedStatus === "downloading" || signedStatus === "installing";
  const isSignedReady =
    signedStatus === "available" && signedCandidate !== null;

  const getUpdateStatusText = () => {
    if (!updateChecksEnabled) {
      return t("footer.updateCheckingDisabled");
    }
    if (isRelaunchFailed) {
      return t("settings.about.update.restartNow");
    }
    if (isInstalling) {
      if (downloadProgress > 0 && downloadProgress < 100) {
        return t("footer.downloading", {
          progress: downloadProgress.toString().padStart(3),
        });
      }
      if (downloadProgress === 100 || signedStatus === "installing") {
        return t("footer.installing");
      }
      return t("settings.about.update.updating");
    }
    if (isChecking) return t("footer.checkingUpdates");
    if (showUpToDate) return t("footer.upToDate");
    if (hasUpdate) return t("footer.updateAvailableShort");
    return t("footer.checkForUpdates");
  };

  const getUpdateStatusAction = () => {
    if (!updateChecksEnabled) return undefined;
    if (isRelaunchFailed) return () => void retryRelaunch();
    if (isSignedReady && !isInstalling) {
      return () => void installSignedUpdate();
    }
    if (hasUpdate && !isInstalling && releasePageUrl) {
      return () => void openUrl(releasePageUrl);
    }
    if (!isChecking && !isInstalling && !hasUpdate) {
      return () => void handleManualUpdateCheck();
    }
    return undefined;
  };

  const isUpdateDisabled = !updateChecksEnabled || isChecking || isInstalling;
  const isUpdateClickable =
    !isUpdateDisabled &&
    (isRelaunchFailed || hasUpdate || (!isChecking && !showUpToDate));

  const hasDirectInstaller = portableInstallerUrl !== PORTABLE_RELEASES_URL;

  return (
    <>
      {showPortableDialog && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50">
          <div className="bg-surface-elevated rounded-xl p-6 max-w-md w-full mx-4 space-y-4">
            <h2 className="text-base font-semibold text-text">
              {t("footer.portableUpdateTitle")}
            </h2>
            <p className="text-sm text-ink-2">
              {hasDirectInstaller
                ? t("footer.portableUpdateMessage")
                : t("footer.portableUpdateBrowseMessage")}
            </p>
            <div className="flex gap-2 justify-end">
              <button
                className="px-3 py-1.5 text-sm rounded-lg bg-surface-control text-ink-2 hover:text-text transition-colors"
                onClick={() => setShowPortableDialog(false)}
              >
                {t("common.close")}
              </button>
              <button
                className="px-3 py-1.5 text-sm rounded-lg bg-logo-primary text-white hover:bg-logo-primary/85 transition-colors"
                onClick={() => {
                  void openUrl(portableInstallerUrl);
                  setShowPortableDialog(false);
                }}
              >
                {hasDirectInstaller
                  ? t("footer.portableUpdateButton")
                  : t("footer.portableUpdateBrowseButton")}
              </button>
            </div>
          </div>
        </div>
      )}
      <div className={`flex items-center gap-3 ${className}`}>
        {isUpdateClickable ? (
          <button
            onClick={getUpdateStatusAction()}
            disabled={isUpdateDisabled}
            className={`transition-colors disabled:opacity-50 tabular-nums cursor-pointer ${
              hasUpdate || isRelaunchFailed
                ? "text-logo-primary hover:text-logo-primary font-medium"
                : "text-ink-2 hover:text-text"
            }`}
          >
            {getUpdateStatusText()}
          </button>
        ) : (
          <span className="text-ink-2 tabular-nums">
            {getUpdateStatusText()}
          </span>
        )}

        {isInstalling && downloadProgress > 0 && downloadProgress < 100 && (
          <ProgressBar
            progress={[
              {
                id: "update",
                percentage: downloadProgress,
              },
            ]}
            size="large"
          />
        )}
      </div>
    </>
  );
};

export default UpdateChecker;
