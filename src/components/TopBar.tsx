import React, { useRef } from "react";
import { useTranslation } from "react-i18next";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { FlaskConical, History, Minus, X } from "lucide-react";
import PonySpeakWordmark from "./icons/PonySpeakWordmark";
import { selectHasUpdate, useUpdateStore } from "../stores/updateStore";

export type MainTab = "dictate" | "voice" | "polish" | "system" | "debug";

interface TopBarProps {
  activeTab: MainTab;
  onTabChange: (tab: MainTab) => void;
  onOpenHistory: () => void;
  debugEnabled: boolean;
}

export const TopBar: React.FC<TopBarProps> = ({
  activeTab,
  onTabChange,
  onOpenHistory,
  debugEnabled,
}) => {
  const { t } = useTranslation();
  const hasUpdate = useUpdateStore(selectHasUpdate);
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);

  const tabs: {
    id: MainTab;
    label: string;
    badge?: boolean;
    icon?: boolean;
  }[] = [
    { id: "dictate", label: t("minimal.tabs.dictate") },
    { id: "voice", label: t("minimal.tabs.voice") },
    { id: "polish", label: t("minimal.tabs.polish") },
    {
      id: "system",
      label: t("minimal.tabs.system"),
      badge: hasUpdate,
    },
    ...(debugEnabled
      ? [{ id: "debug" as const, label: t("sidebar.debug"), icon: true }]
      : []),
  ];

  const handleTabKeyDown = (
    event: React.KeyboardEvent<HTMLButtonElement>,
    index: number,
  ) => {
    let nextIndex: number | null = null;
    if (event.key === "ArrowRight") {
      nextIndex = (index + 1) % tabs.length;
    } else if (event.key === "ArrowLeft") {
      nextIndex = (index - 1 + tabs.length) % tabs.length;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = tabs.length - 1;
    }
    if (nextIndex !== null) {
      event.preventDefault();
      const nextTab = tabs[nextIndex];
      onTabChange(nextTab.id);
      tabRefs.current[nextIndex]?.focus();
    }
  };

  const handleMinimize = () => {
    void getCurrentWindow().minimize();
  };

  const handleClose = () => {
    void getCurrentWindow().close();
  };

  return (
    <header
      data-tauri-drag-region
      className="shrink-0 w-full px-4 h-12 border-b border-line flex items-center justify-between gap-3 select-none"
    >
      <div
        data-tauri-drag-region
        className="flex items-center gap-2 min-w-0 pointer-events-none"
      >
        <PonySpeakWordmark height={19} />
      </div>

      <nav
        role="tablist"
        aria-label={t("minimal.tabs.navLabel")}
        className="flex items-center h-full gap-1"
      >
        {tabs.map((tab, index) => {
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              ref={(el) => {
                tabRefs.current[index] = el;
              }}
              id={`tab-${tab.id}`}
              type="button"
              role="tab"
              aria-selected={isActive}
              aria-controls={`panel-${tab.id}`}
              tabIndex={isActive ? 0 : -1}
              onClick={() => onTabChange(tab.id)}
              onKeyDown={(e) => handleTabKeyDown(e, index)}
              className={`relative flex items-center gap-1.5 h-full px-3 text-[13px] font-medium cursor-pointer transition-colors ${
                isActive ? "text-text" : "text-ink-3 hover:text-ink-2"
              }`}
            >
              {tab.icon && <FlaskConical size={13} aria-hidden="true" />}
              <span>{tab.label}</span>
              {tab.badge && (
                <span
                  aria-hidden="true"
                  className="w-1.5 h-1.5 rounded-full bg-logo-primary"
                />
              )}
              {isActive && (
                <span
                  aria-hidden="true"
                  className="absolute bottom-0 inset-x-2 h-[2px] bg-text"
                />
              )}
            </button>
          );
        })}
      </nav>

      <div className="flex items-center gap-1 shrink-0">
        <button
          type="button"
          onClick={onOpenHistory}
          className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium text-ink-2 hover:text-text hover:bg-surface-control cursor-pointer transition-colors"
        >
          <History size={14} aria-hidden="true" />
          <span>{t("sidebar.history")}</span>
        </button>

        <span aria-hidden="true" className="w-px h-3.5 bg-line mx-1" />

        <button
          type="button"
          onClick={handleMinimize}
          aria-label={t("minimal.window.minimize")}
          className="p-1.5 rounded-md text-ink-3 hover:text-text hover:bg-surface-control cursor-pointer transition-colors"
        >
          <Minus size={14} aria-hidden="true" />
        </button>
        <button
          type="button"
          onClick={handleClose}
          aria-label={t("minimal.window.close")}
          className="p-1.5 rounded-md text-ink-3 hover:text-text hover:bg-error/20 cursor-pointer transition-colors"
        >
          <X size={14} aria-hidden="true" />
        </button>
      </div>
    </header>
  );
};
