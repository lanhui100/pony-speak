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

// macOS supplies native `NSVisualEffectView` for both the pill/circle capsule
// and the preview bubble. On Windows 11, DWM Acrylic (`ACCENT_ENABLE_ACRYLICBLURBEHIND`)
// ignores GDI `SetWindowRgn`, so applying it to the capsule turns the stadium
// pill into a rectangle and the deactivated circle into a square; only the
// detached preview bubble (clipped natively via `DWMWCP_ROUND`) uses native
// Acrylic on Windows, while the capsule renders its rounded surface via CSS
// over a transparent WebView2 HWND.
const platform = osType();
document.documentElement.dataset.platform = platform;
document.documentElement.dataset.nativeGlass =
  platform === "macos" || (platform === "windows" && role === "preview")
    ? "true"
    : "false";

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
