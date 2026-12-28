import React from "react";
import ReactDOM from "react-dom/client";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { type as osType } from "@tauri-apps/plugin-os";
import RecordingOverlay, { type OverlayRole } from "./RecordingOverlay";
import {
  applyTheme,
  getStoredTheme,
  syncThemeFromSettings,
} from "@/lib/utils/theme";
import type { Theme } from "@/bindings";
import "@/i18n";

// A separate webview from the settings window, so each overlay webview sets
// `data-theme` on its own document: last-known theme before render (shared
// localStorage) to avoid a flash, reconcile with the persisted setting in case
// the overlay booted first, then follow live changes.
applyTheme(getStoredTheme());
syncThemeFromSettings();
listen<Theme>("theme-changed", (event) => applyTheme(event.payload));

// Windows and macOS supply real OS-level frosted glass (Acrylic / HudWindow)
// behind the tight-fit overlay windows; Linux falls back to high-opacity matte
// surfaces in CSS so underlying desktop text never interferes with readability.
const platform = osType();
document.documentElement.dataset.platform = platform;
document.documentElement.dataset.nativeGlass =
  platform === "windows" || platform === "macos" ? "true" : "false";

const windowLabel = (() => {
  try {
    return getCurrentWindow().label;
  } catch {
    return "";
  }
})();
const params = new URLSearchParams(window.location.search);
const role: OverlayRole =
  windowLabel === "recording_preview" || params.get("role") === "preview"
    ? "preview"
    : "capsule";
document.documentElement.dataset.overlayRole = role;

// The overlay floats over other apps, so a stray right-click must not open the
// webview's default menu (Reload, Save as, Print, ...). Kept in dev for Inspect.
if (import.meta.env.PROD) {
  window.addEventListener("contextmenu", (e) => e.preventDefault());
}

ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    <RecordingOverlay role={role} />
  </React.StrictMode>,
);
