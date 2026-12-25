import { type Theme } from "@/bindings";

/**
 * Pony Speak uses a unified dark-only frosted obsidian palette.
 * Theme helpers remain exported for compatibility with existing callers,
 * always locking `data-theme` to `"dark"`.
 */

export const THEME_STORAGE_KEY = "pony-speak.theme";

export const THEME_OPTIONS: Theme[] = ["dark"];

/** Lock the document root to the dark obsidian theme. */
export const applyTheme = (_theme?: Theme): void => {
  document.documentElement.dataset.theme = "dark";
  try {
    localStorage.setItem(THEME_STORAGE_KEY, "dark");
  } catch {
    // ignore storage errors in restricted environments
  }
};

/** Always return the locked dark theme. */
export const getStoredTheme = (): Theme => "dark";

/** Ensure dark theme is applied on boot. */
export const syncThemeFromSettings = async (): Promise<void> => {
  applyTheme("dark");
};
