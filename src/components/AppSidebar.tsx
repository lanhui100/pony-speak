import React, { useRef } from "react";
import { useTranslation } from "react-i18next";
import {
  AudioLines,
  FlaskConical,
  History,
  Mic,
  SlidersHorizontal,
  Sparkles,
  type LucideIcon,
} from "lucide-react";
import PonySpeakWordmark from "./icons/PonySpeakWordmark";
import ModelSelector from "./model-selector";
import UpdateChecker from "./update-checker";
import NoticeChip from "./footer/NoticeChip";
import TranscriptionStatus from "./footer/TranscriptionStatus";
import { selectHasUpdate, useUpdateStore } from "../stores/updateStore";

export type MainTab =
  | "dictate"
  | "history"
  | "voice"
  | "polish"
  | "system"
  | "debug";

interface AppSidebarProps {
  activeTab: MainTab;
  onTabChange: (tab: MainTab) => void;
  debugEnabled: boolean;
}

export const AppSidebar: React.FC<AppSidebarProps> = ({
  activeTab,
  onTabChange,
  debugEnabled,
}) => {
  const { t } = useTranslation();
  const hasUpdate = useUpdateStore(selectHasUpdate);
  const version = useUpdateStore((s) => s.currentVersion);
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);

  const items: {
    id: MainTab;
    label: string;
    icon: LucideIcon;
    badge?: boolean;
  }[] = [
    { id: "dictate", label: t("minimal.tabs.dictate"), icon: Mic },
    { id: "history", label: t("sidebar.history"), icon: History },
    { id: "voice", label: t("minimal.tabs.voice"), icon: AudioLines },
    { id: "polish", label: t("minimal.tabs.polish"), icon: Sparkles },
    {
      id: "system",
      label: t("minimal.tabs.system"),
      icon: SlidersHorizontal,
      badge: hasUpdate,
    },
    ...(debugEnabled
      ? [
          {
            id: "debug" as const,
            label: t("sidebar.debug"),
            icon: FlaskConical,
          },
        ]
      : []),
  ];

  const handleKeyDown = (
    event: React.KeyboardEvent<HTMLButtonElement>,
    index: number,
  ) => {
    let nextIndex: number | null = null;
    if (event.key === "ArrowDown") {
      nextIndex = (index + 1) % items.length;
    } else if (event.key === "ArrowUp") {
      nextIndex = (index - 1 + items.length) % items.length;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = items.length - 1;
    }
    if (nextIndex !== null) {
      event.preventDefault();
      onTabChange(items[nextIndex].id);
      tabRefs.current[nextIndex]?.focus();
    }
  };

  return (
    <aside className="w-[184px] shrink-0 bg-sidebar border-e border-line flex flex-col select-none">
      {/* Brand header (draggable) */}
      <div
        data-tauri-drag-region
        className="h-11 px-4 flex items-center shrink-0"
      >
        <div className="pointer-events-none">
          <PonySpeakWordmark height={16} />
        </div>
      </div>

      {/* Primary navigation */}
      <nav
        role="tablist"
        aria-orientation="vertical"
        aria-label={t("minimal.tabs.navLabel")}
        className="flex-1 px-2.5 py-2 space-y-0.5 overflow-y-auto"
      >
        {items.map((item, index) => {
          const isActive = activeTab === item.id;
          const Icon = item.icon;
          return (
            <button
              key={item.id}
              ref={(el) => {
                tabRefs.current[index] = el;
              }}
              id={`tab-${item.id}`}
              type="button"
              role="tab"
              aria-selected={isActive}
              aria-controls={`panel-${item.id}`}
              tabIndex={isActive ? 0 : -1}
              onClick={() => onTabChange(item.id)}
              onKeyDown={(e) => handleKeyDown(e, index)}
              className={`relative w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-[13px] cursor-pointer transition-colors ${
                isActive
                  ? "bg-white/[0.06] text-text font-medium"
                  : "text-ink-3 hover:text-ink-2 hover:bg-white/[0.025]"
              }`}
            >
              {isActive && (
                <span
                  aria-hidden="true"
                  className="absolute start-0 top-1/2 -translate-y-1/2 w-[2px] h-3.5 rounded-full bg-logo-primary"
                />
              )}
              <Icon
                size={15}
                className={isActive ? "text-text" : "text-ink-3"}
              />
              <span className="truncate">{item.label}</span>
              {item.badge && (
                <span
                  aria-hidden="true"
                  className="ms-auto w-1.5 h-1.5 rounded-full bg-logo-primary shrink-0"
                />
              )}
            </button>
          );
        })}
      </nav>

      {/* Compact status dock */}
      <div className="px-3 py-3 border-t border-line space-y-2 shrink-0">
        <div className="flex items-center justify-between gap-1.5 min-w-0">
          <div className="min-w-0 flex-1">
            <ModelSelector />
          </div>
          <NoticeChip />
        </div>

        <TranscriptionStatus onShowHistory={() => onTabChange("history")} />

        <div className="flex items-center justify-between gap-2 text-[11px] text-ink-3 px-0.5 pt-0.5">
          <UpdateChecker />
          {version && (
            /* eslint-disable-next-line i18next/no-literal-string */
            <span className="font-mono text-[10.5px] text-ink-3/80">
              v{version}
            </span>
          )}
        </div>
      </div>
    </aside>
  );
};
