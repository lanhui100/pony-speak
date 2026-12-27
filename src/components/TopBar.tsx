import React, { useRef } from "react";
import { useTranslation } from "react-i18next";
import { FlaskConical, History } from "lucide-react";
import PonySpeakWordmark from "./icons/PonySpeakWordmark";
import { selectHasUpdate, useUpdateStore } from "../stores/updateStore";

export type MainTab = "dictate" | "preferences" | "debug";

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
    {
      id: "preferences",
      label: t("minimal.tabs.preferences"),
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

  return (
    <header className="glass-sidebar shrink-0 w-full px-5 py-3 border-b border-line flex items-center justify-between gap-4 select-none">
      <div className="flex items-center gap-2.5 min-w-0">
        <PonySpeakWordmark height={21} />
      </div>

      <nav
        role="tablist"
        aria-label={t("minimal.tabs.navLabel")}
        className="flex items-center p-1 rounded-xl bg-surface-control border border-line gap-1"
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
              className={`flex items-center gap-1.5 px-4 py-1.5 rounded-lg text-[13px] font-medium cursor-pointer transition-all duration-180 ${
                isActive
                  ? "bg-surface-elevated text-text shadow-sm"
                  : "text-ink-2 hover:text-text"
              }`}
            >
              {tab.icon && <FlaskConical size={14} aria-hidden="true" />}
              <span>{tab.label}</span>
              {tab.badge && (
                <span
                  aria-hidden="true"
                  className="w-1.5 h-1.5 rounded-full bg-logo-primary animate-pulse"
                />
              )}
            </button>
          );
        })}
      </nav>

      <div className="flex items-center justify-end">
        <button
          type="button"
          onClick={onOpenHistory}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-surface-control hover:bg-surface-control-hover border border-line text-[13px] font-medium text-ink-2 hover:text-text cursor-pointer transition-colors"
        >
          <History size={15} aria-hidden="true" />
          <span>{t("sidebar.history")}</span>
        </button>
      </div>
    </header>
  );
};
