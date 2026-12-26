import { create } from "zustand";
import { getVersion } from "@tauri-apps/api/app";
import { check, type Update } from "@tauri-apps/plugin-updater";
import { relaunch } from "@tauri-apps/plugin-process";
import { arch, platform } from "@tauri-apps/plugin-os";
import { commands } from "@/bindings";
import {
  buildReleasePageUrl,
  fetchLatestRelease,
  isNewerVersion,
  loadUpdateCache,
  saveUpdateCache,
  UPDATE_CHECK_MIN_INTERVAL_MS,
  UpdateCheckError,
  type AppReleaseInfo,
  type SignedUpdateStatus,
  type UpdateCheckErrorCode,
  type UpdateStatus,
} from "@/lib/update/updateCheck";
import {
  PORTABLE_RELEASES_URL,
  resolvePortableInstallerUrl,
} from "@/components/update-checker/portableInstaller";

export interface SignedUpdateCandidateInfo {
  version: string;
  date: string | null;
  body: string | null;
}

interface UpdateStoreState {
  currentVersion: string;
  status: UpdateStatus;
  latest: AppReleaseInfo | null;
  errorCode: UpdateCheckErrorCode | null;
  lastCheckedAtMs: number | null;
  initialized: boolean;

  signedStatus: SignedUpdateStatus;
  signedCandidate: SignedUpdateCandidateInfo | null;
  downloadProgress: number;
  signedError: boolean;
  relaunchError: boolean;

  showPortableDialog: boolean;
  portableInstallerUrl: string;

  /** Hydrate version + cache (zero network) and trigger background check if due. */
  initialize: (autoCheckEnabled: boolean) => Promise<void>;
  /** Run GitHub release metadata check + Tauri signed updater check in parallel. */
  checkForUpdates: (manual?: boolean) => Promise<void>;
  /** Download, verify signature, install, and relaunch (or open portable dialog). */
  installSignedUpdate: () => Promise<void>;
  /** Retry relaunch when install committed but automatic restart failed. */
  retryRelaunch: () => Promise<void>;
  setShowPortableDialog: (open: boolean) => void;
  resetForDisabled: () => void;
}

/** Held outside reactive state because Tauri's Update object holds an IPC resource handle. */
let activeSignedUpdate: Update | null = null;

function isTauriRuntime(): boolean {
  return (
    typeof window !== "undefined" &&
    ("__TAURI_INTERNALS__" in window || "__TAURI__" in window)
  );
}

function shouldAutoCheck(
  lastCheckedAtMs: number | null,
  nowMs: number,
): boolean {
  if (lastCheckedAtMs === null) {
    return true;
  }
  const clamped = Math.min(lastCheckedAtMs, nowMs);
  return nowMs - clamped >= UPDATE_CHECK_MIN_INTERVAL_MS;
}

export function selectHasUpdate(state: {
  currentVersion: string;
  latest: AppReleaseInfo | null;
  signedStatus: SignedUpdateStatus;
  signedCandidate: SignedUpdateCandidateInfo | null;
}): boolean {
  if (
    state.signedStatus === "available" &&
    state.signedCandidate !== null
  ) {
    return true;
  }
  if (state.latest !== null && state.currentVersion) {
    return isNewerVersion(state.latest.tagName, state.currentVersion);
  }
  return false;
}

export function selectReleasePageUrl(state: {
  latest: AppReleaseInfo | null;
  signedCandidate: SignedUpdateCandidateInfo | null;
}): string | null {
  if (state.latest !== null) {
    return buildReleasePageUrl(state.latest.tagName);
  }
  if (state.signedCandidate !== null) {
    return buildReleasePageUrl(state.signedCandidate.version);
  }
  return null;
}

export const useUpdateStore = create<UpdateStoreState>((set, get) => ({
  currentVersion: "",
  status: "idle",
  latest: null,
  errorCode: null,
  lastCheckedAtMs: null,
  initialized: false,

  signedStatus: "idle",
  signedCandidate: null,
  downloadProgress: 0,
  signedError: false,
  relaunchError: false,

  showPortableDialog: false,
  portableInstallerUrl: PORTABLE_RELEASES_URL,

  initialize: async (autoCheckEnabled: boolean) => {
    const state = get();
    let currentVersion = state.currentVersion;
    if (!currentVersion) {
      try {
        currentVersion = isTauriRuntime() ? await getVersion() : "0.10.6";
      } catch {
        currentVersion = "0.10.6";
      }
    }

    const cache = loadUpdateCache();
    const nowMs = Date.now();
    let lastCheckedAtMs = state.lastCheckedAtMs;
    let latest = state.latest;
    let status: UpdateStatus = state.status;

    if (cache !== null) {
      lastCheckedAtMs = Math.min(cache.checkedAtMs, nowMs);
      latest = cache.release;
      if (latest !== null) {
        status = isNewerVersion(latest.tagName, currentVersion)
          ? "available"
          : "up-to-date";
      } else {
        status = "unpublished";
      }
    }

    set({
      currentVersion,
      lastCheckedAtMs,
      latest,
      status,
      errorCode: null,
      initialized: true,
    });

    if (!autoCheckEnabled) {
      return;
    }

    // Always run a silent signed check on startup if autoCheck is enabled, or when
    // the 24h metadata throttle has elapsed, without blocking the startup chain.
    if (shouldAutoCheck(lastCheckedAtMs, nowMs)) {
      void get().checkForUpdates(false);
    } else if (isTauriRuntime() && status === "available") {
      // Cache already knows a newer release exists: silently probe signed updater
      // so the one-click "Install update" button is immediately ready.
      void get().checkForUpdates(false);
    }
  },

  checkForUpdates: async (manual = true) => {
    const state = get();
    if (
      state.status === "checking" ||
      state.signedStatus === "downloading" ||
      state.signedStatus === "installing"
    ) {
      return;
    }

    const priorStatus = state.status;
    const priorErrorCode = state.errorCode;

    set({
      status: "checking",
      errorCode: null,
      signedStatus: isTauriRuntime() ? "checking" : state.signedStatus,
      signedError: false,
    });

    const releaseCheckPromise = (async () => {
      try {
        const release = await fetchLatestRelease();
        const checkedAtMs = Date.now();
        const currentVersion = get().currentVersion;
        const newer = isNewerVersion(release.tagName, currentVersion);
        saveUpdateCache({ checkedAtMs, release });
        set({
          latest: release,
          lastCheckedAtMs: checkedAtMs,
          status: newer ? "available" : "up-to-date",
          errorCode: null,
        });
      } catch (error) {
        if (error instanceof UpdateCheckError && error.code === "unpublished") {
          const checkedAtMs = Date.now();
          saveUpdateCache({ checkedAtMs, release: null });
          set({
            latest: null,
            lastCheckedAtMs: checkedAtMs,
            status: "unpublished",
            errorCode: null,
          });
          return;
        }

        if (manual) {
          const code: UpdateCheckErrorCode =
            error instanceof UpdateCheckError ? error.code : "network";
          set({ status: "error", errorCode: code });
          console.warn("[pony-speak][update] manual release check failed", error);
          return;
        }

        set({ status: priorStatus, errorCode: priorErrorCode });
        console.warn("[pony-speak][update] background release check failed", error);
      }
    })();

    const signedCheckPromise = (async () => {
      if (!isTauriRuntime()) {
        return;
      }
      try {
        const update = await check();
        if (update) {
          activeSignedUpdate = update;
          let portableUrl = PORTABLE_RELEASES_URL;
          try {
            portableUrl = resolvePortableInstallerUrl(
              update.rawJson,
              platform(),
              arch(),
            );
          } catch {
            portableUrl = PORTABLE_RELEASES_URL;
          }
          set({
            signedStatus: "available",
            signedCandidate: {
              version: update.version,
              date: update.date ?? null,
              body: update.body ?? null,
            },
            portableInstallerUrl: portableUrl,
            signedError: false,
          });
        } else {
          activeSignedUpdate = null;
          set({
            signedStatus: "idle",
            signedCandidate: null,
            signedError: false,
          });
        }
      } catch (error) {
        activeSignedUpdate = null;
        console.warn("[pony-speak][update] signed updater check failed", error);
        set({
          signedStatus: manual ? "error" : "idle",
          signedCandidate: null,
          signedError: manual,
        });
      }
    })();

    await Promise.allSettled([releaseCheckPromise, signedCheckPromise]);
  },

  installSignedUpdate: async () => {
    const state = get();
    if (
      state.signedStatus === "downloading" ||
      state.signedStatus === "installing"
    ) {
      return;
    }

    if (isTauriRuntime()) {
      try {
        const portable = await commands.isPortable();
        if (portable) {
          set({ showPortableDialog: true });
          return;
        }
      } catch (error) {
        console.warn("[pony-speak][update] portable check failed", error);
      }
    }

    set({
      signedStatus: "downloading",
      downloadProgress: 0,
      signedError: false,
      relaunchError: false,
    });

    try {
      const update = activeSignedUpdate ?? (await check());
      if (!update) {
        set({
          signedStatus: "idle",
          signedCandidate: null,
          downloadProgress: 0,
        });
        return;
      }
      activeSignedUpdate = update;

      let downloadedBytes = 0;
      let contentLength = 0;

      await update.downloadAndInstall((event) => {
        switch (event.event) {
          case "Started":
            downloadedBytes = 0;
            contentLength = event.data.contentLength ?? 0;
            set({ downloadProgress: 0 });
            break;
          case "Progress": {
            downloadedBytes += event.data.chunkLength;
            const pct =
              contentLength > 0
                ? Math.min(100, Math.round((downloadedBytes / contentLength) * 100))
                : 0;
            set({ downloadProgress: pct });
            break;
          }
          case "Finished":
            set({ downloadProgress: 100, signedStatus: "installing" });
            break;
        }
      });

      set({ signedStatus: "installing", downloadProgress: 100 });

      // Mirror pony-agent: distinguish committed install + relaunch failure
      // from download/signature/install failure so the user can retry restarting.
      try {
        await relaunch();
        set({ signedStatus: "pending-restart" });
      } catch (error) {
        console.warn(
          "[pony-speak][update] relaunch failed after committed install",
          error,
        );
        set({
          signedStatus: "relaunch-failed",
          relaunchError: true,
        });
      }
    } catch (error) {
      console.error("[pony-speak][update] signed install failed", error);
      activeSignedUpdate = null;
      set({
        signedStatus: "error",
        signedCandidate: null,
        downloadProgress: 0,
        signedError: true,
      });
    }
  },

  retryRelaunch: async () => {
    try {
      await relaunch();
      set({ signedStatus: "pending-restart", relaunchError: false });
    } catch (error) {
      console.warn("[pony-speak][update] retry relaunch failed", error);
      set({ signedStatus: "relaunch-failed", relaunchError: true });
    }
  },

  setShowPortableDialog: (open: boolean) => {
    set({ showPortableDialog: open });
  },

  resetForDisabled: () => {
    activeSignedUpdate = null;
    set({
      status: "idle",
      errorCode: null,
      signedStatus: "disabled",
      signedCandidate: null,
      downloadProgress: 0,
      signedError: false,
      relaunchError: false,
    });
  },
}));
