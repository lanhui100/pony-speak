import React from "react";
import { useTranslation } from "react-i18next";
import {
  Cog,
  FlaskConical,
  History,
  Info,
  Sparkles,
  Cpu,
  SlidersHorizontal,
} from "lucide-react";
import PonySpeakWordmark from "./icons/PonySpeakWordmark";
import { useSettings } from "../hooks/useSettings";
import { selectHasUpdate, useUpdateStore } from "../stores/updateStore";
import {
  GeneralSettings,
  AdvancedSettings,
  HistorySettings,
  AboutSettings,
  PostProcessingSettings,
  ModelsSettings,
} from "./settings";

export type SidebarSection = keyof typeof SECTIONS_CONFIG;

interface IconProps {
  width?: number | string;
  height?: number | string;
  size?: number | string;
  className?: string;
  [key: string]: any;
}

interface SectionConfig {
  labelKey: string;
  icon: React.ComponentType<IconProps>;
  /** `null` when App renders the section itself (Debug, with its handlers). */
  component: React.ComponentType | null;
  enabled: (settings: any) => boolean;
}

export const SECTIONS_CONFIG = {
  general: {
    labelKey: "sidebar.general",
    icon: SlidersHorizontal,
    component: GeneralSettings,
    enabled: () => true,
  },
  history: {
    labelKey: "sidebar.history",
    icon: History,
    component: HistorySettings,
    enabled: () => true,
  },
  models: {
    labelKey: "sidebar.models",
    icon: Cpu,
    component: ModelsSettings,
    enabled: () => true,
  },
  advanced: {
    labelKey: "sidebar.advanced",
    icon: Cog,
    component: AdvancedSettings,
    enabled: () => true,
  },
  postprocessing: {
    labelKey: "sidebar.postProcessing",
    icon: Sparkles,
    component: PostProcessingSettings,
    enabled: (settings) => settings?.post_process_enabled ?? false,
  },
  debug: {
    labelKey: "sidebar.debug",
    icon: FlaskConical,
    component: null,
    enabled: (settings) => settings?.debug_mode ?? false,
  },
  about: {
    labelKey: "sidebar.about",
    icon: Info,
    component: AboutSettings,
    enabled: () => true,
  },
} as const satisfies Record<string, SectionConfig>;

interface SidebarProps {
  activeSection: SidebarSection;
  onSectionChange: (section: SidebarSection) => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeSection,
  onSectionChange,
}) => {
  const { t } = useTranslation();
  const { settings } = useSettings();
  const hasUpdate = useUpdateStore(selectHasUpdate);

  const availableSections = Object.entries(SECTIONS_CONFIG)
    .filter(([_, config]) => config.enabled(settings))
    .map(([id, config]) => ({ id: id as SidebarSection, ...config }));

  return (
    <aside className="glass-sidebar flex flex-col w-48 shrink-0 h-full px-3 py-5 select-none">
      <div className="px-2 pb-6">
        <PonySpeakWordmark height={24} />
      </div>
      <nav className="flex flex-col w-full gap-1">
        {availableSections.map((section) => {
          const Icon = section.icon;
          const isActive = activeSection === section.id;
          const showUpdateBadge = section.id === "about" && hasUpdate;

          return (
            <button
              key={section.id}
              type="button"
              onClick={() => onSectionChange(section.id)}
              className={`group flex items-center justify-between gap-2.5 px-3 py-2.5 w-full rounded-xl cursor-pointer text-start transition-all duration-180 ease-[cubic-bezier(0.22,1,0.36,1)] ${
                isActive
                  ? "bg-surface-elevated text-text"
                  : "text-ink-2 hover:text-text hover:bg-surface-control"
              }`}
            >
              <span className="flex items-center gap-2.5 min-w-0">
                <Icon
                  size={17}
                  strokeWidth={isActive ? 2 : 1.75}
                  className={`shrink-0 transition-colors duration-180 ${
                    isActive
                      ? "text-text"
                      : "text-ink-3 group-hover:text-text"
                  }`}
                />
                <span
                  className="text-[13.5px] font-medium truncate tracking-[-0.005em]"
                  title={t(section.labelKey)}
                >
                  {t(section.labelKey)}
                </span>
              </span>
              {(isActive || showUpdateBadge) && (
                <span
                  aria-hidden="true"
                  className={`w-1.5 h-1.5 rounded-full bg-logo-primary shrink-0 ${
                    showUpdateBadge && !isActive ? "animate-pulse" : ""
                  }`}
                />
              )}
            </button>
          );
        })}
      </nav>
    </aside>
  );
};
