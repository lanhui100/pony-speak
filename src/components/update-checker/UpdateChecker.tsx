import React, { useState, useEffect, useRef, useCallback } from "react";
import { useTranslation } from "react-i18next";
import { check, type Update } from "@tauri-apps/plugin-updater";
import { relaunch } from "@tauri-apps/plugin-process";
import { listen } from "@tauri-apps/api/event";
import { openUrl } from "@tauri-apps/plugin-opener";
import { arch, platform } from "@tauri-apps/plugin-os";
import { useSettings } from "../../hooks/useSettings";
import { commands } from "../../bindings";
import {
  PORTABLE_RELEASES_URL,
  resolvePortableInstallerUrl,
} from "./portableInstaller";

interface UpdateCheckerProps {
  className?: string;
}

const UpdateChecker: React.FC<UpdateCheckerProps> = ({ className = "" }) => {
  const { t } = useTranslation();
  const [isChecking, setIsChecking] = useState(false);
  const [updateAvailable, setUpdateAvailable] = useState(false);
  const [isInstalling, setIsInstalling] = useState(false);
  const [downloadProgress, setDownloadProgress] = useState(0);
  const [relaunchFailed, setRelaunchFailed] = useState(false);
  const [showUpToDate, setShowUpToDate] = useState(false);
  const [showPortableDialog, setShowPortableDialog] = useState(false);
  const [portableInstallerUrl, setPortableInstallerUrl] = useState<string>(
    PORTABLE_RELEASES_URL,
  );

  const { settings, isLoading, updateChecksLocked } = useSettings();
  const settingsLoaded =
    !isLoading && settings !== null && updateChecksLocked !== null;
  const updateChecksEnabled =
    (settings?.update_checks_enabled ?? false) && updateChecksLocked === false;

  const mountedRef = useRef(true);
  const enabledRef = useRef(updateChecksEnabled);
  enabledRef.current = updateChecksEnabled;
  const isCheckingRef = useRef(false);
  const isInstallingRef = useRef(false);
  const requestEpochRef = useRef(0);
  const activeUpdateRef = useRef<Update | null>(null);
  const upToDateTimeoutRef = useRef<ReturnType<typeof setTimeout>>();

  const replaceActiveUpdate = useCallback((next: Update | null) => {
    const prev = activeUpdateRef.current;
    activeUpdateRef.current = next;
    if (prev && prev !== next) {
      void prev.close().catch(() => {});
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      requestEpochRef.current += 1;
      replaceActiveUpdate(null);
      if (upToDateTimeoutRef.current) {
        clearTimeout(upToDateTimeoutRef.current);
      }
    };
  }, [replaceActiveUpdate]);

  const checkForUpdates = useCallback(
    async (manual: boolean) => {
      if (
        !enabledRef.current ||
        isCheckingRef.current ||
        isInstallingRef.current
      ) {
        return;
      }

      const epoch = requestEpochRef.current;
      isCheckingRef.current = true;
      setIsChecking(true);

      try {
        const update = await check();
        if (!mountedRef.current || epoch !== requestEpochRef.current) {
          if (update) {
            void update.close().catch(() => {});
          }
          return;
        }

        if (update) {
          replaceActiveUpdate(update);
          setUpdateAvailable(true);
          setShowUpToDate(false);
          try {
            setPortableInstallerUrl(
              resolvePortableInstallerUrl(update.rawJson, platform(), arch()),
            );
          } catch {
            setPortableInstallerUrl(PORTABLE_RELEASES_URL);
          }
        } else {
          replaceActiveUpdate(null);
          setUpdateAvailable(false);
          if (manual) {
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
        }
      } catch (error) {
        if (mountedRef.current && epoch === requestEpochRef.current) {
          console.warn("[pony-speak][update] update check failed", error);
        }
      } finally {
        if (epoch === requestEpochRef.current) {
          isCheckingRef.current = false;
          if (mountedRef.current) {
            setIsChecking(false);
          }
        }
      }
    },
    [replaceActiveUpdate],
  );

  useEffect(() => {
    if (!settingsLoaded) return;

    if (!updateChecksEnabled) {
      requestEpochRef.current += 1;
      isCheckingRef.current = false;
      isInstallingRef.current = false;
      replaceActiveUpdate(null);
      if (upToDateTimeoutRef.current) {
        clearTimeout(upToDateTimeoutRef.current);
      }
      setIsChecking(false);
      setIsInstalling(false);
      setUpdateAvailable(false);
      setDownloadProgress(0);
      setRelaunchFailed(false);
      setShowUpToDate(false);
      setShowPortableDialog(false);
      return;
    }

    void checkForUpdates(false);

    let disposed = false;
    let unlistenFn: (() => void) | null = null;

    listen("check-for-updates", () => {
      void checkForUpdates(true);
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
    checkForUpdates,
    replaceActiveUpdate,
  ]);

  const retryRelaunch = useCallback(async () => {
    try {
      await relaunch();
      if (mountedRef.current) {
        setRelaunchFailed(false);
      }
    } catch (error) {
      console.warn("[pony-speak][update] retry relaunch failed", error);
      if (mountedRef.current) {
        setRelaunchFailed(true);
      }
    }
  }, []);

  const installUpdate = useCallback(async () => {
    if (
      !enabledRef.current ||
      isCheckingRef.current ||
      isInstallingRef.current
    ) {
      return;
    }

    const epoch = requestEpochRef.current;
    isInstallingRef.current = true;
    setIsInstalling(true);
    setDownloadProgress(0);
    setRelaunchFailed(false);

    try {
      const portable = await commands.isPortable();
      if (!mountedRef.current || epoch !== requestEpochRef.current) return;
      if (portable) {
        setShowPortableDialog(true);
        return;
      }

      const update = activeUpdateRef.current ?? (await check());
      if (!mountedRef.current || epoch !== requestEpochRef.current) {
        if (update && update !== activeUpdateRef.current) {
          void update.close().catch(() => {});
        }
        return;
      }

      if (!update) {
        replaceActiveUpdate(null);
        setUpdateAvailable(false);
        return;
      }
      replaceActiveUpdate(update);

      let downloadedBytes = 0;
      let contentLength = 0;

      await update.downloadAndInstall((event) => {
        if (!mountedRef.current || epoch !== requestEpochRef.current) return;
        switch (event.event) {
          case "Started":
            downloadedBytes = 0;
            contentLength = event.data.contentLength ?? 0;
            setDownloadProgress(0);
            break;
          case "Progress": {
            downloadedBytes += event.data.chunkLength;
            const pct =
              contentLength > 0
                ? Math.min(
                    100,
                    Math.round((downloadedBytes / contentLength) * 100),
                  )
                : 0;
            setDownloadProgress(pct);
            break;
          }
          case "Finished":
            setDownloadProgress(100);
            break;
        }
      });

      if (!mountedRef.current || epoch !== requestEpochRef.current) return;
      setDownloadProgress(100);

      try {
        await relaunch();
      } catch (error) {
        console.warn("[pony-speak][update] relaunch failed", error);
        if (mountedRef.current && epoch === requestEpochRef.current) {
          setRelaunchFailed(true);
        }
      }
    } catch (error) {
      console.error("[pony-speak][update] failed to install update", error);
      replaceActiveUpdate(null);
      if (mountedRef.current && epoch === requestEpochRef.current) {
        setUpdateAvailable(false);
        setDownloadProgress(0);
      }
    } finally {
      if (epoch === requestEpochRef.current) {
        isInstallingRef.current = false;
        if (mountedRef.current) {
          setIsInstalling(false);
        }
      }
    }
  }, [replaceActiveUpdate]);

  const getUpdateStatusText = () => {
    if (!updateChecksEnabled) {
      return t("footer.updateCheckingDisabled");
    }
    if (relaunchFailed) {
      return t("footer.restartNow");
    }
    if (isInstalling) {
      if (downloadProgress > 0 && downloadProgress < 100) {
        return t("footer.downloading", {
          progress: downloadProgress.toString().padStart(3),
        });
      }
      return downloadProgress === 100
        ? t("footer.installing")
        : t("footer.preparing");
    }
    if (isChecking) return t("footer.checkingUpdates");
    if (showUpToDate) return t("footer.upToDate");
    if (updateAvailable) return t("footer.updateAvailableShort");
    return t("footer.checkForUpdates");
  };

  const getUpdateStatusAction = () => {
    if (!updateChecksEnabled) return undefined;
    if (relaunchFailed) return () => void retryRelaunch();
    if (updateAvailable && !isInstalling) return () => void installUpdate();
    if (!isChecking && !isInstalling && !updateAvailable) {
      return () => void checkForUpdates(true);
    }
    return undefined;
  };

  const isUpdateDisabled = !updateChecksEnabled || isChecking || isInstalling;
  const isUpdateClickable =
    !isUpdateDisabled &&
    (relaunchFailed || updateAvailable || (!isChecking && !showUpToDate));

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
              updateAvailable || relaunchFailed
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
      </div>
    </>
  );
};

export default UpdateChecker;
