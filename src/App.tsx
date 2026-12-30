import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useState,
  useRef,
  type ReactNode,
} from "react";
import { useTranslation } from "react-i18next";
import { platform } from "@tauri-apps/plugin-os";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { Minus, X } from "lucide-react";
import {
  checkAccessibilityPermission,
  checkMicrophonePermission,
} from "tauri-plugin-macos-permissions-api";
import "./App.css";
import SecureInputWarning from "./components/SecureInputWarning";
import { OnboardingFlow } from "./components/onboarding/OnboardingFlow";
import ModelMigration from "./components/onboarding/ModelMigration";
import {
  ReplaceModel,
  ReturningPermissions,
} from "./components/onboarding/StandaloneScreens";
import {
  clearOnboardingProgress,
  type OnboardingStep as OnboardingPreviewStep,
} from "./components/onboarding/onboardingStore";
import { DebugSettings, HistorySettings } from "./components/settings";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { FileDropOverlay } from "./components/FileDropOverlay";
import { AppSidebar, type MainTab } from "./components/AppSidebar";
import { DictationHome } from "./components/DictationHome";
import { VoiceTab } from "./components/VoiceTab";
import { PolishTab } from "./components/PolishTab";
import { SystemTab } from "./components/SystemTab";
import { WhatsNewGate } from "./components/whats-new";
import { useSettings } from "./hooks/useSettings";
import { useSettingsStore } from "./stores/settingsStore";
import { commands } from "@/bindings";
import { deleteRetiredModel } from "@/lib/models/retired";
import NoticeChip from "@/components/footer/NoticeChip";
import { NoticePanel } from "@/components/notices/NoticePanel";
import { getLanguageDirection, initializeRTL } from "@/lib/utils/rtl";

// flow is first-run onboarding; the rest are single screens for returning users.
type OnboardingStep =
  | "flow"
  | "permissions"
  | "migration"
  | "replaceModel"
  | "done";

function App() {
  const { t, i18n } = useTranslation();
  const [onboardingStep, setOnboardingStep] = useState<OnboardingStep | null>(
    null,
  );
  const [onboardingPreview, setOnboardingPreview] =
    useState<OnboardingPreviewStep | null>(null);
  // Set when a returning user's selected model is a retired (ONNX) model that
  // is still on disk: they must update it before the app can transcribe.
  const [migrationModelId, setMigrationModelId] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<MainTab>("dictate");
  const goHistory = useCallback(() => setActiveTab("history"), []);
  const goVoice = useCallback(() => setActiveTab("voice"), []);
  const { settings, updateSetting } = useSettings();
  const direction = getLanguageDirection(i18n.language);
  const refreshAudioDevices = useSettingsStore(
    (state) => state.refreshAudioDevices,
  );
  const refreshOutputDevices = useSettingsStore(
    (state) => state.refreshOutputDevices,
  );
  const hasCompletedPostOnboardingInit = useRef(false);
  const settingsScrollRef = useRef<HTMLDivElement>(null);

  // Reset the scroll position whenever the active tab changes.
  useLayoutEffect(() => {
    settingsScrollRef.current?.scrollTo({ top: 0 });
  }, [activeTab]);

  // Leave the debug tab automatically when debug mode is disabled.
  useEffect(() => {
    if (!settings?.debug_mode && activeTab === "debug") {
      setActiveTab("dictate");
    }
  }, [settings?.debug_mode, activeTab]);

  useEffect(() => {
    checkOnboardingStatus();
  }, []);

  // Initialize RTL direction when language changes
  useEffect(() => {
    initializeRTL(i18n.language);
  }, [i18n.language]);

  // Initialize Enigo, shortcuts, and refresh audio devices when main app loads
  useEffect(() => {
    if (onboardingStep === "done" && !hasCompletedPostOnboardingInit.current) {
      hasCompletedPostOnboardingInit.current = true;
      Promise.all([
        commands.initializeEnigo(),
        commands.initializeShortcuts(),
      ]).catch((e) => {
        console.warn("Failed to initialize:", e);
      });
      refreshAudioDevices();
      refreshOutputDevices();
    }
  }, [onboardingStep, refreshAudioDevices, refreshOutputDevices]);

  // Handle keyboard shortcuts for debug mode toggle
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      // Check for Ctrl+Shift+D (Windows/Linux) or Cmd+Shift+D (macOS)
      const isDebugShortcut =
        event.shiftKey &&
        event.key.toLowerCase() === "d" &&
        (event.ctrlKey || event.metaKey);

      if (isDebugShortcut) {
        event.preventDefault();
        const currentDebugMode = settings?.debug_mode ?? false;
        updateSetting("debug_mode", !currentDebugMode);
      }
    };

    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [settings?.debug_mode, updateSetting]);

  const revealMainWindowForPermissions = async () => {
    try {
      await commands.showMainWindowCommand();
    } catch (e) {
      console.warn("Failed to show main window for permission onboarding:", e);
    }
  };

  const getMigrationModelId = async (
    selectedModel: string,
  ): Promise<string | null> => {
    const retired = await commands.getRetiredModels();
    return retired.some((m) => m.id === selectedModel) ? selectedModel : null;
  };

  const finishReturningUser = async (retiredModelId: string | null) => {
    if (retiredModelId) {
      await revealMainWindowForPermissions();
      setOnboardingStep("migration");
    } else {
      setOnboardingStep("done");
    }
  };

  const checkOnboardingStatus = async () => {
    try {
      const settingsResult = await commands.getAppSettings();
      const hasCompletedOnboarding =
        settingsResult.status === "ok" &&
        settingsResult.data.onboarding_completed === true;
      const currentPlatform = platform();

      if (hasCompletedOnboarding) {
        const retiredModelId = await getMigrationModelId(
          settingsResult.data.selected_model ?? "",
        );
        setMigrationModelId(retiredModelId);

        if (currentPlatform === "macos") {
          try {
            const [hasAccessibility, hasMicrophone] = await Promise.all([
              checkAccessibilityPermission(),
              checkMicrophonePermission(),
            ]);
            if (!hasAccessibility || !hasMicrophone) {
              await revealMainWindowForPermissions();
              setOnboardingStep("permissions");
              return;
            }
          } catch (e) {
            console.warn("Failed to check macOS permissions:", e);
          }
        }

        if (currentPlatform === "windows") {
          try {
            const microphoneStatus =
              await commands.getWindowsMicrophonePermissionStatus();
            if (
              microphoneStatus.supported &&
              microphoneStatus.overall_access === "denied"
            ) {
              await revealMainWindowForPermissions();
              setOnboardingStep("permissions");
              return;
            }
          } catch (e) {
            console.warn("Failed to check Windows microphone permissions:", e);
          }
        }

        await finishReturningUser(retiredModelId);
      } else {
        setOnboardingStep("flow");
      }
    } catch (error) {
      console.error("Failed to check onboarding status:", error);
      setOnboardingStep("flow");
    }
  };

  const runOnboarding = () => {
    clearOnboardingProgress();
    setOnboardingStep("flow");
  };

  const runModelMigration = async () => {
    const retired = await commands.getRetiredModels();
    if (retired.length === 0) {
      console.info("Model migration: no old-format models on disk");
      return;
    }
    const selected = settings?.selected_model;
    setMigrationModelId(
      retired.find((m) => m.id === selected)?.id ?? retired[0].id,
    );
    setOnboardingStep("migration");
  };

  const handleModelSelected = async () => {
    for (const model of await commands.getRetiredModels()) {
      await deleteRetiredModel(model.id);
    }
    setOnboardingStep("done");
  };

  const activeTabTitle: Record<MainTab, string> = {
    dictate: t("minimal.tabs.dictate"),
    history: t("sidebar.history"),
    voice: t("minimal.tabs.voice"),
    polish: t("minimal.tabs.polish"),
    system: t("minimal.tabs.system"),
    debug: t("sidebar.debug"),
  };

  if (onboardingStep === null) {
    return null;
  }

  let content: ReactNode;
  if (onboardingPreview) {
    content = (
      <div className="studio-window h-screen border border-line-strong/60 overflow-hidden">
        <OnboardingFlow
          preview
          previewStep={onboardingPreview}
          onComplete={() => setOnboardingPreview(null)}
        />
        <button
          type="button"
          onClick={() => setOnboardingPreview(null)}
          className="fixed top-4 end-4 z-50 rounded-md border border-line bg-background px-3 py-1.5 text-xs font-medium text-text hover:bg-surface-control cursor-pointer"
        >
          {t("settings.debug.onboardingPreview.exitButton")}
        </button>
      </div>
    );
  } else if (onboardingStep === "flow") {
    content = (
      <div className="studio-window h-screen border border-line-strong/60 overflow-hidden">
        <OnboardingFlow onComplete={() => setOnboardingStep("done")} />
      </div>
    );
  } else if (onboardingStep === "permissions") {
    content = (
      <div className="studio-window h-screen border border-line-strong/60 overflow-hidden">
        <ReturningPermissions
          onComplete={() => finishReturningUser(migrationModelId)}
        />
      </div>
    );
  } else if (onboardingStep === "migration" && migrationModelId) {
    content = (
      <div className="studio-window h-screen border border-line-strong/60 overflow-hidden">
        <ModelMigration
          inUseModelId={migrationModelId}
          onComplete={() => setOnboardingStep("done")}
          onChooseAnother={() => setOnboardingStep("replaceModel")}
        />
      </div>
    );
  } else if (onboardingStep === "replaceModel") {
    content = (
      <div className="studio-window h-screen border border-line-strong/60 overflow-hidden">
        <ReplaceModel
          onBack={() => setOnboardingStep("migration")}
          onComplete={handleModelSelected}
        />
      </div>
    );
  } else {
    content = (
      <div
        dir={direction}
        className="studio-window h-screen flex select-none cursor-default border border-line-strong/60 overflow-hidden"
      >
        <ErrorBoundary context="What's New">
          <WhatsNewGate />
        </ErrorBoundary>

        <AppSidebar
          activeTab={activeTab}
          onTabChange={setActiveTab}
          debugEnabled={Boolean(settings?.debug_mode)}
        />

        {/* Right main workspace */}
        <div className="flex-1 min-w-0 flex flex-col bg-background">
          {/* Minimal frameless header */}
          <header
            data-tauri-drag-region
            className="h-11 px-6 border-b border-line/70 flex items-center justify-between gap-3 shrink-0"
          >
            <h1
              data-tauri-drag-region
              className="min-w-0 truncate text-[13px] font-medium text-text tracking-[-0.01em] pointer-events-none"
            >
              {activeTabTitle[activeTab]}
            </h1>

            <div className="flex items-center gap-1.5 shrink-0">
              <NoticeChip />
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => void getCurrentWindow().minimize()}
                  aria-label={t("minimal.window.minimize")}
                  className="p-1.5 rounded-md text-ink-3 hover:text-text hover:bg-surface-control cursor-pointer transition-colors"
                >
                  <Minus size={14} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  onClick={() => void getCurrentWindow().close()}
                  aria-label={t("minimal.window.close")}
                  className="p-1.5 rounded-md text-ink-3 hover:text-text hover:bg-error/20 cursor-pointer transition-colors"
                >
                  <X size={14} aria-hidden="true" />
                </button>
              </div>
            </div>
          </header>

          {/* Scrollable content pane */}
          <div ref={settingsScrollRef} className="flex-1 overflow-y-auto">
            <div
              role="tabpanel"
              id={`panel-${activeTab}`}
              aria-labelledby={`tab-${activeTab}`}
              className="max-w-[580px] w-full mx-auto px-7 py-6 space-y-5"
            >
              <SecureInputWarning />
              {activeTab === "dictate" && (
                <DictationHome onOpenHistory={goHistory} onGoVoice={goVoice} />
              )}
              {activeTab === "history" && <HistorySettings />}
              {activeTab === "voice" && <VoiceTab />}
              {activeTab === "polish" && <PolishTab />}
              {activeTab === "system" && <SystemTab />}
              {activeTab === "debug" && settings?.debug_mode && (
                <DebugSettings
                  onPreviewOnboarding={setOnboardingPreview}
                  onRunOnboarding={runOnboarding}
                  onRunModelMigration={runModelMigration}
                />
              )}
            </div>
          </div>
        </div>

        <FileDropOverlay onDropped={goHistory} />
      </div>
    );
  }

  return (
    <>
      {content}
      <NoticePanel />
    </>
  );
}

export default App;
