import { emit, listen } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { type as osType } from "@tauri-apps/plugin-os";
import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import "./RecordingOverlay.css";
import { commands, events } from "@/bindings";
import type {
  Notice,
  OverlayPosition,
  StreamPhase,
  StreamPhaseEvent,
  StreamTextEvent,
} from "@/bindings";
import { NoticeBadgeIcon } from "@/components/icons/NoticeBadgeIcon";
import i18n, { syncLanguageFromSettings } from "@/i18n";
import { noticeDisplay } from "@/lib/notices";
import type { ModelStateEvent } from "@/lib/types/events";
import { getLanguageDirection } from "@/lib/utils/rtl";

export type OverlayRole = "capsule" | "preview";

type OverlayState =
  | "deactivated"
  | "recording"
  | "streaming"
  | "transcribing"
  | "processing"
  | "focus_copied"
  | "notice"
  | "live_notice";

const isNoticeState = (state: OverlayState) =>
  state === "notice" || state === "live_notice";

const isWideCapsuleState = (state: OverlayState) =>
  state === "focus_copied" || isNoticeState(state);

const isTopPosition = (pos: OverlayPosition) =>
  pos === "top" || pos === "top_left" || pos === "top_right";

// 18 chronological left-scrolling soundwave bars (newest pushed on right, scrolling left)
const WAVE_BARS = 18;
const WAVE_REST_HEIGHT = 3.5;
const WAVE_TICK_MS = 45;

const SLOW_MODEL_LOAD_MS = 2000;
const OVERLAY_FADE_MS = 220;
const NOTICE_PILL_CHROME = 44;
const NOTICE_PILL_MIN_W = 128;
const NOTICE_PILL_MAX_W = 252;
const PREVIEW_MIN_W = 72;
const PREVIEW_MAX_W = 480;
const PREVIEW_MIN_H = 38;
const PREVIEW_MAX_H = 156;

/**
 * Reduces a raw mic FFT/level frame into a single normalized voice energy
 * sample in [0, 1] for the chronological left-scrolling waveform timeline.
 */
const sampleVoiceEnergy = (raw: number[]): number => {
  if (!raw || raw.length === 0) return 0;

  let sumSq = 0;
  let peak = 0;
  for (let i = 0; i < raw.length; i++) {
    const val = Math.max(0, Math.min(1, raw[i] || 0));
    sumSq += val * val;
    if (val > peak) peak = val;
  }
  const rms = Math.sqrt(sumSq / raw.length);
  const combined = Math.min(1, rms * 0.7 + peak * 0.55);
  // Gate low noise floor so silence scrolls cleanly at the light placeholder baseline
  return combined < 0.035 ? 0 : combined;
};

/**
 * Shared microphone outline icon rendered inside both the deactivated circle
 * and the left end of the active recording capsule.
 */
const MicIcon: React.FC<{ className?: string }> = ({ className }) => (
  <svg
    className={className}
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth="1.9"
    strokeLinecap="round"
    strokeLinejoin="round"
    aria-hidden="true"
  >
    <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" />
    <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
    <line x1="12" y1="19" x2="12" y2="22" />
  </svg>
);

/**
 * Capsule overlay (`recording_overlay` window).
 * Renders the circular deactivated mic icon, ultra-slim waveform pill, or
 * compact notice / clipboard badge. Tight-fit on macOS/Linux; 14px symmetric
 * transparent outer padding on Windows so arcs and ambient shadow never clip.
 */
const CapsuleOverlay: React.FC = () => {
  const { t } = useTranslation();
  const [isVisible, setIsVisible] = useState(false);
  const [state, setState] = useState<OverlayState>("recording");
  const [captureReady, setCaptureReady] = useState(false);
  const [levels, setLevels] = useState<number[]>(Array(WAVE_BARS).fill(0));
  const [phase, setPhase] = useState<StreamPhase>("listening");
  const [notice, setNotice] = useState<Notice | null>(null);
  const noticeProbeRef = useRef<HTMLSpanElement>(null);
  const lastReportedWidthRef = useRef<number | null>(null);
  const fadeTimerRef = useRef<ReturnType<typeof setTimeout>>();

  const pendingEnergyRef = useRef<number>(0);
  const direction = getLanguageDirection(i18n.language);
  const isMac = osType() === "macos";
  const pasteKey = isMac ? "⌘V" : "Ctrl+V";

  useEffect(() => {
    let mounted = true;
    const unlisteners: Array<() => void> = [];

    // Reconcile language once on mount so `show-overlay` never awaits IPC
    // before switching React state (eliminating DWM frame-lag jumps).
    void syncLanguageFromSettings();

    const setupEventListeners = async () => {
      const register = (unlisten: () => void) => {
        if (!mounted) {
          unlisten();
        } else {
          unlisteners.push(unlisten);
        }
      };

      register(
        await listen<Notice>("overlay-notice", (event) => {
          clearTimeout(fadeTimerRef.current);
          setNotice(event.payload);
        }),
      );

      register(
        await listen<OverlayState>("show-overlay", (event) => {
          const overlayState = event.payload;
          clearTimeout(fadeTimerRef.current);
          if (!isNoticeState(overlayState)) {
            setNotice(null);
          }
          if (
            overlayState === "recording" ||
            overlayState === "streaming" ||
            overlayState === "deactivated"
          ) {
            setCaptureReady(false);
            pendingEnergyRef.current = 0;
            setLevels(Array(WAVE_BARS).fill(0));
          }
          if (overlayState === "streaming") {
            setPhase("listening");
          }
          // Synchronous state commit — zero async await before switching UI.
          setState(overlayState);
          setIsVisible(true);

          if (isWideCapsuleState(overlayState)) {
            void syncLanguageFromSettings();
          }
        }),
      );

      register(
        await listen("hide-overlay", () => {
          setIsVisible(false);
          setCaptureReady(false);
          pendingEnergyRef.current = 0;
          lastReportedWidthRef.current = null;
          clearTimeout(fadeTimerRef.current);
          fadeTimerRef.current = setTimeout(() => {
            setNotice(null);
          }, OVERLAY_FADE_MS);
        }),
      );

      register(
        await listen("recording-ready", () => {
          setCaptureReady(true);
        }),
      );

      register(
        await listen<number[]>("mic-level", (event) => {
          const energy = sampleVoiceEnergy(event.payload);
          if (energy > pendingEnergyRef.current) {
            pendingEnergyRef.current = energy;
          }
        }),
      );

      register(
        await events.streamPhaseEvent.listen((event) => {
          const payload: StreamPhaseEvent = event.payload;
          setPhase(payload.phase);
        }),
      );
    };

    void setupEventListeners();

    return () => {
      mounted = false;
      for (const unlisten of unlisteners) {
        unlisten();
      }
      clearTimeout(fadeTimerRef.current);
    };
  }, []);

  const isActivelyListening =
    isVisible &&
    captureReady &&
    (state === "recording" || (state === "streaming" && phase === "listening"));

  useEffect(() => {
    if (!isActivelyListening) return;
    const id = setInterval(() => {
      const sample = pendingEnergyRef.current;
      pendingEnergyRef.current = sample < 0.01 ? 0 : sample * 0.35;
      setLevels((prev) => {
        const next = prev.slice(1);
        next.push(sample);
        return next;
      });
    }, WAVE_TICK_MS);
    return () => clearInterval(id);
  }, [isActivelyListening]);

  const shownNotice = notice && isNoticeState(state) ? notice : null;
  const noticeTitle = shownNotice
    ? t(noticeDisplay(shownNotice.code).title)
    : "";
  const focusCopiedLabel = t("overlay.copiedToClipboard", { pasteKey });
  const probeLabel = state === "focus_copied" ? focusCopiedLabel : noticeTitle;

  useLayoutEffect(() => {
    if (!isVisible || !isWideCapsuleState(state)) {
      lastReportedWidthRef.current = null;
      return;
    }
    const probe = noticeProbeRef.current;
    if (!probe) return;
    const measured = Math.min(
      NOTICE_PILL_MAX_W,
      Math.max(
        NOTICE_PILL_MIN_W,
        Math.ceil(probe.getBoundingClientRect().width) + NOTICE_PILL_CHROME,
      ),
    );
    if (lastReportedWidthRef.current !== measured) {
      lastReportedWidthRef.current = measured;
      void emit("overlay-capsule-width", { width: measured });
    }
  }, [probeLabel, isVisible, state]);

  if (!isVisible && !shownNotice) return null;

  const renderWaveform = (mode: "ready" | "arming" | "processing") => (
    <div className={`swave ${mode}`} dir="ltr">
      {levels.map((v, i) => {
        const clampedV = Math.max(0, Math.min(1, v));
        const activation = Math.min(1, Math.max(0, (clampedV - 0.035) / 0.32));
        const height =
          mode === "ready"
            ? Math.max(
                WAVE_REST_HEIGHT,
                Math.min(
                  16,
                  WAVE_REST_HEIGHT +
                    Math.pow(clampedV, 0.68) * (16 - WAVE_REST_HEIGHT),
                ),
              )
            : WAVE_REST_HEIGHT;
        const barStyle = {
          height: `${height.toFixed(2)}px`,
          "--bar-act": activation.toFixed(3),
          "--bar-idx": i,
        } as React.CSSProperties;
        return (
          <i
            key={i}
            data-active={activation > 0.15 ? "true" : "false"}
            style={barStyle}
          />
        );
      })}
    </div>
  );

  const handleDragStart = (e: React.MouseEvent) => {
    if (e.button !== 0) return;
    e.preventDefault();
    void getCurrentWindow().startDragging();
  };

  if (state === "deactivated") {
    return (
      <div
        dir="ltr"
        className={`ov-capsule-root ov-fade ${isVisible ? "show" : ""}`}
      >
        <div
          className="sdeact-indicator"
          onMouseDown={handleDragStart}
          aria-hidden="true"
        >
          <MicIcon className="sdeact-icon" />
        </div>
      </div>
    );
  }

  if (state === "focus_copied") {
    return (
      <div
        dir="ltr"
        className={`ov-capsule-root ov-fade ${isVisible ? "show" : ""}`}
      >
        <span ref={noticeProbeRef} className="nlabel nprobe" aria-hidden="true">
          {focusCopiedLabel}
        </span>
        <div className="scard ccopied" onMouseDown={handleDragStart}>
          <div className="sbase snotice" dir={direction}>
            <svg
              className="cglyph"
              viewBox="0 0 16 16"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.7"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <polyline points="3.5 8.5 6.5 11.5 12.5 4.5" />
            </svg>
            <span className="nlabel">{focusCopiedLabel}</span>
          </div>
        </div>
      </div>
    );
  }

  const noticeClass = shownNotice ? `cnotice level-${shownNotice.level}` : "";
  const working =
    !shownNotice &&
    (state === "transcribing" ||
      state === "processing" ||
      (state === "streaming" && phase === "working"));

  return (
    <div
      dir="ltr"
      className={`ov-capsule-root ov-fade ${isVisible ? "show" : ""}`}
    >
      {shownNotice && (
        <span ref={noticeProbeRef} className="nlabel nprobe" aria-hidden="true">
          {noticeTitle}
        </span>
      )}
      <div
        className={`scard ${working ? "cworking" : ""} ${noticeClass}`}
        onMouseDown={handleDragStart}
      >
        {shownNotice ? (
          <div className="sbase snotice" dir={direction}>
            <NoticeBadgeIcon className="nglyph" />
            <span className="nlabel">{noticeTitle}</span>
          </div>
        ) : (
          <div className="sbase">
            <MicIcon
              className={`smic-icon ${working ? "processing" : captureReady ? "ready" : "arming"}`}
            />
            {renderWaveform(
              working ? "processing" : captureReady ? "ready" : "arming",
            )}
          </div>
        )}
      </div>
    </div>
  );
};

/**
 * Independent, permanently click-through live-preview window (`recording_preview`).
 * Renders live transcription text inside a tight-fit native OS frosted-glass
 * surface and reports its exact intrinsic size to the Rust backend.
 */
const NO_SPACE_SCRIPT_END =
  /[\u2E80-\u2EFF\u2F00-\u2FDF\u3000-\u303F\u3040-\u309F\u30A0-\u30FF\u3100-\u312F\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF\u{20000}-\u{2EBEF}\u0E00-\u0E7F\u0E80-\u0EFF\u1000-\u109F\u1780-\u17FF]$/u;
const NO_SPACE_SCRIPT_START =
  /^[\u2E80-\u2EFF\u2F00-\u2FDF\u3000-\u303F\u3040-\u309F\u30A0-\u30FF\u3100-\u312F\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF\u{20000}-\u{2EBEF}\u0E00-\u0E7F\u0E80-\u0EFF\u1000-\u109F\u1780-\u17FF]/u;
const CLOSING_OR_STOP_PUNCT_START = /^[,.;:!?\])\}，。！？：；、）】》」』]/u;
const OPENING_BRACKET_END = /[(\[\{（【《「『]$/u;

const needsPreviewSpace = (committed: string, tentative: string): boolean => {
  if (!committed || !tentative) return false;
  if (/\s$/.test(committed) || /^\s/.test(tentative)) return false;
  if (CLOSING_OR_STOP_PUNCT_START.test(tentative)) return false;
  if (OPENING_BRACKET_END.test(committed)) return false;
  if (
    NO_SPACE_SCRIPT_END.test(committed) &&
    NO_SPACE_SCRIPT_START.test(tentative)
  ) {
    return false;
  }
  return true;
};

interface PreviewPlacementEvent {
  vertical: "above" | "below";
  horizontal: "left" | "center" | "right";
}

const PreviewOverlay: React.FC = () => {
  const { t } = useTranslation();
  const [isVisible, setIsVisible] = useState(false);
  const [state, setState] = useState<OverlayState>("recording");
  const [modelLoadSlow, setModelLoadSlow] = useState(false);
  const modelLoadTimerRef = useRef<ReturnType<typeof setTimeout>>();
  const [streamText, setStreamText] = useState<StreamTextEvent>({
    committed: "",
    tentative: "",
  });
  const [phase, setPhase] = useState<StreamPhase>("listening");
  const [dockPosition, setDockPosition] = useState<OverlayPosition>("bottom");
  const [placement, setPlacement] = useState<PreviewPlacementEvent | null>(
    null,
  );
  const [overflowing, setOverflowing] = useState(false);
  const [notice, setNotice] = useState<Notice | null>(null);

  const capRef = useRef<HTMLDivElement>(null);
  const probeRef = useRef<HTMLDivElement>(null);
  const lastLayoutRef = useRef<{
    visible: boolean;
    width: number;
    height: number;
  }>({ visible: false, width: 0, height: 0 });

  const direction = getLanguageDirection(i18n.language);
  const verticalClass = placement
    ? placement.vertical === "below"
      ? "top"
      : "bottom"
    : isTopPosition(dockPosition)
      ? "top"
      : "bottom";
  const horizontalClass = placement
    ? placement.horizontal === "left"
      ? "align-left"
      : placement.horizontal === "right"
        ? "align-right"
        : ""
    : dockPosition === "top_left" || dockPosition === "bottom_left"
      ? "align-left"
      : dockPosition === "top_right" || dockPosition === "bottom_right"
        ? "align-right"
        : "";

  useEffect(() => {
    let mounted = true;
    const unlisteners: Array<() => void> = [];

    void syncLanguageFromSettings();
    void commands
      .getAppSettings()
      .then((res) => {
        if (mounted && res.status === "ok" && res.data.overlay_position) {
          setDockPosition(res.data.overlay_position);
        }
      })
      .catch(() => {});

    const setupEventListeners = async () => {
      const register = (unlisten: () => void) => {
        if (!mounted) {
          unlisten();
        } else {
          unlisteners.push(unlisten);
        }
      };

      register(
        await listen<OverlayPosition>("overlay-position-changed", (event) => {
          setDockPosition(event.payload);
          setPlacement(null);
        }),
      );

      register(
        await listen<PreviewPlacementEvent>(
          "overlay-preview-placement",
          (event) => {
            setPlacement(event.payload);
          },
        ),
      );

      register(
        await listen<Notice>("overlay-notice", (event) => {
          setNotice(event.payload);
        }),
      );

      register(
        await listen<OverlayState>("show-overlay", (event) => {
          const overlayState = event.payload;
          if (overlayState === "streaming") {
            setNotice(null);
            setStreamText({ committed: "", tentative: "" });
            setPhase("listening");
            setOverflowing(false);
            setState(overlayState);
            setIsVisible(true);
          } else if (overlayState === "live_notice") {
            setState(overlayState);
            setIsVisible(true);
            void syncLanguageFromSettings();
          } else {
            setState(overlayState);
            setIsVisible(false);
            setNotice(null);
            setStreamText({ committed: "", tentative: "" });
            setOverflowing(false);
          }
        }),
      );

      register(
        await listen("hide-overlay", () => {
          setIsVisible(false);
          setNotice(null);
          setStreamText({ committed: "", tentative: "" });
          setOverflowing(false);
        }),
      );

      register(
        await events.streamTextEvent.listen((event) => {
          setStreamText(event.payload);
        }),
      );

      register(
        await events.streamPhaseEvent.listen((event) => {
          const payload: StreamPhaseEvent = event.payload;
          setPhase(payload.phase);
        }),
      );

      register(
        await listen<ModelStateEvent>("model-state-changed", (event) => {
          const type = event.payload.event_type;
          if (type === "loading_started") {
            clearTimeout(modelLoadTimerRef.current);
            setModelLoadSlow(false);
            modelLoadTimerRef.current = setTimeout(
              () => setModelLoadSlow(true),
              SLOW_MODEL_LOAD_MS,
            );
          } else if (
            type === "loading_completed" ||
            type === "loading_failed"
          ) {
            clearTimeout(modelLoadTimerRef.current);
            setModelLoadSlow(false);
          }
        }),
      );
    };

    void setupEventListeners();

    return () => {
      mounted = false;
      for (const unlisten of unlisteners) {
        unlisten();
      }
      clearTimeout(modelLoadTimerRef.current);
    };
  }, []);

  const liveNotice = state === "live_notice" ? notice : null;
  const isLive = state === "streaming" || !!liveNotice;
  const hasText =
    streamText.committed.length > 0 || streamText.tentative.length > 0;
  const working = !liveNotice && phase === "working";
  const noticeText =
    liveNotice && !hasText
      ? (noticeDisplay(liveNotice.code).explanation?.(t) ?? liveNotice.detail)
      : null;
  const loadingNotice = !liveNotice && modelLoadSlow && !working && !hasText;
  const showPreviewBubble =
    isVisible &&
    isLive &&
    (liveNotice ? hasText || !!noticeText : hasText || loadingNotice);

  const renderPreviewText = () => (
    <p>
      {loadingNotice && (
        <span className="sloading">{t("overlay.loadingModel")}</span>
      )}
      {noticeText && <span className="ndetail">{noticeText}</span>}
      <span className="committed">
        {streamText.committed}
        {needsPreviewSpace(streamText.committed, streamText.tentative)
          ? " "
          : ""}
      </span>
      <span className="tentative">{streamText.tentative}</span>
      {!working && !loadingNotice && !liveNotice && <span className="scaret" />}
    </p>
  );

  useEffect(() => {
    const cap = capRef.current;
    if (!cap || typeof ResizeObserver === "undefined") return;
    const syncScroll = () => {
      setOverflowing(cap.scrollHeight > cap.clientHeight + 1);
      cap.scrollTop = cap.scrollHeight;
    };
    const observer = new ResizeObserver(syncScroll);
    observer.observe(cap);
    return () => observer.disconnect();
  }, [showPreviewBubble]);

  useLayoutEffect(() => {
    const cap = capRef.current;
    if (cap) {
      setOverflowing(cap.scrollHeight > cap.clientHeight + 1);
      cap.scrollTop = cap.scrollHeight;
    }

    if (!showPreviewBubble) {
      const prev = lastLayoutRef.current;
      if (prev.visible) {
        const next = { visible: false, width: 0, height: 0 };
        lastLayoutRef.current = next;
        void emit("overlay-preview-layout", next);
      }
      return;
    }

    const probe = probeRef.current;
    if (!probe) return;
    const rect = probe.getBoundingClientRect();
    const width = Math.min(
      PREVIEW_MAX_W,
      Math.max(PREVIEW_MIN_W, Math.ceil(rect.width)),
    );
    const height = Math.min(
      PREVIEW_MAX_H,
      Math.max(PREVIEW_MIN_H, Math.ceil(rect.height)),
    );
    const prev = lastLayoutRef.current;
    if (!prev.visible || prev.width !== width || prev.height !== height) {
      const next = { visible: true, width, height };
      lastLayoutRef.current = next;
      void emit("overlay-preview-layout", next);
    }
  }, [
    showPreviewBubble,
    streamText,
    modelLoadSlow,
    noticeText,
    working,
    liveNotice,
  ]);

  return (
    <div
      dir="ltr"
      className={`ov-preview-root ${verticalClass} ${horizontalClass}`}
    >
      {showPreviewBubble && (
        <div
          ref={probeRef}
          dir={direction}
          className="stext-cap spreview-probe"
          aria-hidden="true"
        >
          {renderPreviewText()}
        </div>
      )}
      {showPreviewBubble && (
        <div className={`spreview-surface ${liveNotice ? "cnotice" : ""}`}>
          <div
            dir={direction}
            className={`stext-cap ${overflowing ? "overflowing" : ""}`}
            ref={capRef}
          >
            {renderPreviewText()}
          </div>
        </div>
      )}
    </div>
  );
};

interface RecordingOverlayProps {
  role?: OverlayRole;
}

const RecordingOverlay: React.FC<RecordingOverlayProps> = ({
  role = "capsule",
}) => {
  return role === "preview" ? <PreviewOverlay /> : <CapsuleOverlay />;
};

export default RecordingOverlay;
