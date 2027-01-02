import { emit, listen } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { type as osType } from "@tauri-apps/plugin-os";
import React, {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { useTranslation } from "react-i18next";
import "./RecordingOverlay.css";
import {
  type GraphemeNode,
  PREVIEW_EXIT_FADE_MS,
  PREVIEW_REVEAL_BUDGET_MS,
  PREVIEW_SCROLL_DAMP,
  appendRevealedGraphemes,
  computeEffectiveRevealBudget,
  computePreviewBubbleMetrics,
  computePreviewScrollTarget,
  computeRevealTargetCount,
  nextDampedScrollTop,
  preparePrefixReconcile,
  shouldMeasureLiveHeight,
  toGraphemes,
} from "./smoothStream";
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
const NOTICE_PILL_DEFAULT_W = 196;
const NOTICE_PILL_MIN_W = 128;
const NOTICE_PILL_MAX_W = 252;

type CapsuleAlignment = "left" | "center" | "right";

const alignmentFromDock = (pos: OverlayPosition): CapsuleAlignment => {
  if (pos === "top_left" || pos === "bottom_left") return "left";
  if (pos === "top_right" || pos === "bottom_right") return "right";
  return "center";
};
const PREVIEW_MIN_W = 72;
const PREVIEW_MAX_W = 480;
const PREVIEW_MIN_H = 38;
const PREVIEW_MAX_H = 156;

const usePrefersReducedMotion = (): boolean => {
  const [reduced, setReduced] = useState<boolean>(() => {
    if (typeof window === "undefined" || !window.matchMedia) return false;
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  });

  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return;
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onChange = (e: MediaQueryListEvent) => setReduced(e.matches);
    setReduced(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  return reduced;
};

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
  const [alignment, setAlignment] = useState<CapsuleAlignment>("center");
  const [wideWidth, setWideWidth] = useState<number>(NOTICE_PILL_DEFAULT_W);
  const [lastWideBadge, setLastWideBadge] = useState<{
    kind: "copied" | "notice";
    label: string;
    level?: Notice["level"];
  } | null>(null);
  const noticeProbeRef = useRef<HTMLSpanElement>(null);
  const lastReportedWidthRef = useRef<number | null>(null);
  const hasAlignmentEventRef = useRef(false);
  const lastActiveWaveModeRef = useRef<"ready" | "arming" | "processing">(
    "arming",
  );
  const fadeTimerRef = useRef<ReturnType<typeof setTimeout>>();

  const pendingEnergyRef = useRef<number>(0);
  const direction = getLanguageDirection(i18n.language);
  const isMac = osType() === "macos";
  const pasteKey = isMac ? "⌘V" : "Ctrl+V";

  useEffect(() => {
    let mounted = true;
    const unlisteners: Array<() => void> = [];

    // Reconcile language and dock alignment once on mount so `show-overlay`
    // never awaits IPC before switching React state (eliminating DWM frame-lag jumps).
    void syncLanguageFromSettings();
    void commands
      .getAppSettings()
      .then((res) => {
        if (
          mounted &&
          !hasAlignmentEventRef.current &&
          res.status === "ok" &&
          res.data.overlay_position
        ) {
          setAlignment(alignmentFromDock(res.data.overlay_position));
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
          hasAlignmentEventRef.current = true;
          setAlignment(alignmentFromDock(event.payload));
        }),
      );

      register(
        await listen<CapsuleAlignment>("overlay-capsule-alignment", (event) => {
          hasAlignmentEventRef.current = true;
          setAlignment(event.payload);
        }),
      );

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
          if (!isWideCapsuleState(overlayState)) {
            setWideWidth(NOTICE_PILL_DEFAULT_W);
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
          setWideWidth(NOTICE_PILL_DEFAULT_W);
          clearTimeout(fadeTimerRef.current);
          fadeTimerRef.current = setTimeout(() => {
            setNotice(null);
            setLastWideBadge(null);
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
      setWideWidth(NOTICE_PILL_DEFAULT_W);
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
    setWideWidth(measured);
    if (lastReportedWidthRef.current !== measured) {
      lastReportedWidthRef.current = measured;
      void emit("overlay-capsule-width", { width: measured });
    }
  }, [probeLabel, isVisible, state]);

  const isDeactivated = state === "deactivated";
  const isFocusCopied = state === "focus_copied";
  const showingWideBadge = isFocusCopied || !!shownNotice;
  const activeWideBadgeKind: "copied" | "notice" | null = isFocusCopied
    ? "copied"
    : shownNotice
      ? "notice"
      : null;
  const activeWideBadgeLabel = isFocusCopied
    ? focusCopiedLabel
    : shownNotice
      ? noticeTitle
      : "";
  const activeWideBadgeLevel = shownNotice?.level;
  const activeWideBadge = activeWideBadgeKind
    ? {
        kind: activeWideBadgeKind,
        label: activeWideBadgeLabel,
        level: activeWideBadgeLevel,
      }
    : null;

  useEffect(() => {
    if (activeWideBadgeKind) {
      setLastWideBadge({
        kind: activeWideBadgeKind,
        label: activeWideBadgeLabel,
        level: activeWideBadgeLevel,
      });
    }
  }, [activeWideBadgeKind, activeWideBadgeLabel, activeWideBadgeLevel]);

  if (!isVisible && !shownNotice) return null;

  const renderWaveform = (mode: "ready" | "arming" | "processing") => (
    <div className={`swave ${mode}`} dir="ltr">
      {levels.map((v, i) => {
        const clampedV = Math.max(0, Math.min(1, v));
        const activation =
          mode === "ready"
            ? Math.min(1, Math.max(0, (clampedV - 0.035) / 0.32))
            : 0;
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

  const alignClass =
    alignment === "left"
      ? "align-left"
      : alignment === "right"
        ? "align-right"
        : "";
  const badgeToRender = activeWideBadge ?? lastWideBadge;
  const badgeLevel =
    badgeToRender?.kind === "notice" ? badgeToRender.level : undefined;
  const noticeClass =
    shownNotice || (badgeToRender?.kind === "notice" && badgeLevel)
      ? `${shownNotice ? "cnotice " : ""}level-${shownNotice?.level ?? badgeLevel}`
      : "";
  const working =
    !isDeactivated &&
    !showingWideBadge &&
    (state === "transcribing" ||
      state === "processing" ||
      (state === "streaming" && phase === "working"));
  const activeWaveMode: "ready" | "arming" | "processing" = working
    ? "processing"
    : captureReady
      ? "ready"
      : "arming";
  if (!isDeactivated && !showingWideBadge) {
    lastActiveWaveModeRef.current = activeWaveMode;
  }
  const waveMode = isDeactivated
    ? lastActiveWaveModeRef.current
    : activeWaveMode;
  const cardStyle = isWideCapsuleState(state)
    ? ({ width: `${wideWidth}px` } as React.CSSProperties)
    : undefined;

  return (
    <div
      dir="ltr"
      className={`ov-capsule-root ov-fade ${isVisible ? "show" : ""} ${alignClass}`}
    >
      {isWideCapsuleState(state) && (
        <span ref={noticeProbeRef} className="nlabel nprobe" aria-hidden="true">
          {probeLabel}
        </span>
      )}
      <div
        className={`scard ${isDeactivated ? "cdeactivated" : ""} ${isFocusCopied ? "ccopied" : ""} ${working ? "cworking" : ""} ${noticeClass}`}
        style={cardStyle}
        onMouseDown={handleDragStart}
      >
        <div
          className={`sbase smorph ${isDeactivated ? "deactivated" : ""} ${showingWideBadge ? "hidden" : ""}`}
          aria-hidden={showingWideBadge}
        >
          <MicIcon
            className={`smic-icon ${
              isDeactivated
                ? "deactivated"
                : working
                  ? "processing"
                  : captureReady
                    ? "ready"
                    : "arming"
            }`}
          />
          <div
            className={`swave-slot ${isDeactivated || showingWideBadge ? "collapsed" : ""}`}
            aria-hidden={isDeactivated || showingWideBadge}
          >
            {renderWaveform(waveMode)}
          </div>
        </div>
        {badgeToRender && (
          <div
            className={`sbase snotice ${showingWideBadge ? "visible" : ""}`}
            dir={direction}
            aria-hidden={!showingWideBadge}
          >
            {badgeToRender.kind === "copied" ? (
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
            ) : (
              <NoticeBadgeIcon className="nglyph" />
            )}
            <span className="nlabel">{badgeToRender.label}</span>
          </div>
        )}
      </div>
    </div>
  );
};

/**
 * Independent, permanently click-through live-preview window (`recording_preview`).
 * Renders live transcription text with per-grapheme temporal gradient emergence
 * and smooth 60fps CSS container morphing on Windows & macOS fixed stages.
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
  const reducedMotion = usePrefersReducedMotion();
  const isFixedStage =
    typeof document !== "undefined" &&
    document.documentElement.dataset.previewStage === "fixed";

  const [isVisible, setIsVisible] = useState(false);
  const [state, setState] = useState<OverlayState>("recording");
  const [modelLoadSlow, setModelLoadSlow] = useState(false);
  const modelLoadTimerRef = useRef<ReturnType<typeof setTimeout>>();
  const [streamText, setStreamText] = useState<StreamTextEvent>({
    committed: "",
    tentative: "",
  });
  const [displayedNodes, setDisplayedNodes] = useState<GraphemeNode[]>([]);
  const [phase, setPhase] = useState<StreamPhase>("listening");
  const [dockPosition, setDockPosition] = useState<OverlayPosition>("top");
  const [placement, setPlacement] = useState<PreviewPlacementEvent | null>(
    null,
  );
  const [overflowing, setOverflowing] = useState(false);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [bubbleSize, setBubbleSize] = useState<{
    width: number;
    height: number;
  }>({ width: PREVIEW_MIN_W, height: PREVIEW_MIN_H });

  const capRef = useRef<HTMLDivElement>(null);
  const targetBubbleHeightRef = useRef<number>(PREVIEW_MIN_H);
  const probeRef = useRef<HTMLDivElement>(null);
  const displayedNodesRef = useRef<GraphemeNode[]>([]);
  const nextGraphemeIdRef = useRef<number>(1);
  const revealRafRef = useRef<number | null>(null);
  const scrollRafRef = useRef<number | null>(null);
  const exitTimerRef = useRef<ReturnType<typeof setTimeout>>();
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

  const clearSmoothState = useCallback(() => {
    if (revealRafRef.current !== null) {
      cancelAnimationFrame(revealRafRef.current);
      revealRafRef.current = null;
    }
    if (scrollRafRef.current !== null) {
      cancelAnimationFrame(scrollRafRef.current);
      scrollRafRef.current = null;
    }
    displayedNodesRef.current = [];
    setDisplayedNodes([]);
    setOverflowing(false);
    if (capRef.current) {
      capRef.current.scrollTop = 0;
    }
  }, []);

  const kickSmoothScroll = useCallback(() => {
    const cap = capRef.current;
    if (!cap) return;
    const { targetScrollTop, isOverflowing } = computePreviewScrollTarget(
      cap.scrollHeight,
      cap.clientHeight,
      targetBubbleHeightRef.current,
      PREVIEW_MAX_H,
    );
    setOverflowing(isOverflowing);

    if (!isOverflowing || reducedMotion) {
      if (scrollRafRef.current !== null) {
        cancelAnimationFrame(scrollRafRef.current);
        scrollRafRef.current = null;
      }
      cap.scrollTop = targetScrollTop;
      return;
    }

    if (scrollRafRef.current !== null) return;
    const step = () => {
      const el = capRef.current;
      if (!el) {
        scrollRafRef.current = null;
        return;
      }
      const { targetScrollTop: target, isOverflowing: overflow } =
        computePreviewScrollTarget(
          el.scrollHeight,
          el.clientHeight,
          targetBubbleHeightRef.current,
          PREVIEW_MAX_H,
        );
      setOverflowing(overflow);
      if (!overflow) {
        el.scrollTop = 0;
        scrollRafRef.current = null;
        return;
      }
      const { next, settled } = nextDampedScrollTop(
        el.scrollTop,
        target,
        PREVIEW_SCROLL_DAMP,
      );
      el.scrollTop = next;
      if (settled) {
        scrollRafRef.current = null;
      } else {
        scrollRafRef.current = requestAnimationFrame(step);
      }
    };
    scrollRafRef.current = requestAnimationFrame(step);
  }, [reducedMotion]);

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
          clearTimeout(exitTimerRef.current);
          if (overlayState === "streaming") {
            setNotice(null);
            setStreamText({ committed: "", tentative: "" });
            clearSmoothState();
            setPhase("listening");
            setState(overlayState);
            setIsVisible(true);
          } else if (overlayState === "live_notice") {
            setState(overlayState);
            setIsVisible(true);
            void syncLanguageFromSettings();
          } else {
            setState(overlayState);
            setIsVisible(false);
            if (!isFixedStage) {
              setNotice(null);
              setStreamText({ committed: "", tentative: "" });
              clearSmoothState();
            }
          }
        }),
      );

      register(
        await listen("hide-overlay", () => {
          setIsVisible(false);
          if (!isFixedStage) {
            setNotice(null);
            setStreamText({ committed: "", tentative: "" });
            clearSmoothState();
          }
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
      clearTimeout(exitTimerRef.current);
      if (revealRafRef.current !== null) {
        cancelAnimationFrame(revealRafRef.current);
      }
      if (scrollRafRef.current !== null) {
        cancelAnimationFrame(scrollRafRef.current);
      }
    };
  }, [clearSmoothState, isFixedStage]);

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

  // Per-grapheme temporal gradient reveal engine (append-only stable DOM keys)
  useEffect(() => {
    if (revealRafRef.current !== null) {
      cancelAnimationFrame(revealRafRef.current);
      revealRafRef.current = null;
    }

    // While fading out on a fixed stage, keep the last rendered nodes intact so
    // the bubble fades out cleanly without flashing blank first.
    if (!showPreviewBubble && isFixedStage) {
      return;
    }

    if (!hasText) {
      if (displayedNodesRef.current.length > 0) {
        displayedNodesRef.current = [];
        setDisplayedNodes([]);
      }
      return;
    }

    const sep = needsPreviewSpace(streamText.committed, streamText.tentative)
      ? " "
      : "";
    const committedPrefix = streamText.committed + sep;
    const committedGraphemes = toGraphemes(committedPrefix);
    const nextGraphemes = toGraphemes(committedPrefix + streamText.tentative);
    const immediate = working || !!liveNotice || reducedMotion;

    const reconciled = preparePrefixReconcile(
      displayedNodesRef.current,
      nextGraphemes,
      committedGraphemes.length,
      nextGraphemeIdRef.current,
    );

    if (immediate || reconciled.remaining.length === 0) {
      const baseNodes = immediate
        ? reconciled.nodes.map((n) =>
            n.animate ? { ...n, animate: false } : n,
          )
        : reconciled.nodes;
      const appended = appendRevealedGraphemes(
        baseNodes,
        reconciled.lcp,
        reconciled.remaining,
        0,
        reconciled.remaining.length,
        committedGraphemes.length,
        reconciled.prevLen,
        reconciled.nextId,
        !immediate,
      );
      nextGraphemeIdRef.current = appended.nextId;
      displayedNodesRef.current = appended.nodes;
      setDisplayedNodes(appended.nodes);
      return;
    }

    const totalAdded = reconciled.remaining.length;
    const effectiveBudget = computeEffectiveRevealBudget(
      totalAdded,
      PREVIEW_REVEAL_BUDGET_MS,
    );

    // Append grapheme #0 immediately for zero onset latency
    let currentNodes = reconciled.nodes;
    let nextId = reconciled.nextId;
    const firstBatch = appendRevealedGraphemes(
      currentNodes,
      reconciled.lcp,
      reconciled.remaining,
      0,
      1,
      committedGraphemes.length,
      reconciled.prevLen,
      nextId,
      true,
    );
    currentNodes = firstBatch.nodes;
    nextId = firstBatch.nextId;
    nextGraphemeIdRef.current = nextId;
    displayedNodesRef.current = currentNodes;
    setDisplayedNodes(currentNodes);

    if (totalAdded <= 1) return;

    let appendedCount = 1;
    const startTime = performance.now();

    const tick = (now: number) => {
      const targetCount = computeRevealTargetCount(
        now - startTime,
        effectiveBudget,
        totalAdded,
        appendedCount,
      );
      if (targetCount > appendedCount) {
        const batch = appendRevealedGraphemes(
          currentNodes,
          reconciled.lcp,
          reconciled.remaining,
          appendedCount,
          targetCount - appendedCount,
          committedGraphemes.length,
          reconciled.prevLen,
          nextId,
          true,
        );
        currentNodes = batch.nodes;
        nextId = batch.nextId;
        appendedCount = targetCount;
        nextGraphemeIdRef.current = nextId;
        displayedNodesRef.current = currentNodes;
        setDisplayedNodes(currentNodes);
      }

      if (appendedCount < totalAdded) {
        revealRafRef.current = requestAnimationFrame(tick);
      } else {
        revealRafRef.current = null;
      }
    };

    revealRafRef.current = requestAnimationFrame(tick);

    return () => {
      if (revealRafRef.current !== null) {
        cancelAnimationFrame(revealRafRef.current);
        revealRafRef.current = null;
      }
    };
  }, [
    streamText,
    working,
    liveNotice,
    reducedMotion,
    showPreviewBubble,
    isFixedStage,
    hasText,
  ]);

  const renderProbeText = () => (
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

  const renderLiveText = () => (
    <p>
      {loadingNotice && (
        <span className="sloading">{t("overlay.loadingModel")}</span>
      )}
      {noticeText && <span className="ndetail">{noticeText}</span>}
      {displayedNodes.map((node) => (
        <span
          key={node.id}
          className={`g-char ${node.isCommitted ? "committed" : "tentative"}${
            node.animate && !reducedMotion ? " emerge-ink" : ""
          }`}
        >
          {node.char}
        </span>
      ))}
      {!working &&
        !loadingNotice &&
        !liveNotice &&
        displayedNodes.length > 0 && <span className="scaret" />}
    </p>
  );

  useEffect(() => {
    const cap = capRef.current;
    if (!cap || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => {
      kickSmoothScroll();
    });
    observer.observe(cap);
    return () => observer.disconnect();
  }, [kickSmoothScroll, showPreviewBubble]);

  useLayoutEffect(() => {
    if (!showPreviewBubble) {
      const prev = lastLayoutRef.current;
      clearTimeout(exitTimerRef.current);
      if (isFixedStage) {
        // Allow the 140ms CSS fade-out to complete before hiding the OS stage
        // and clearing retained text nodes.
        exitTimerRef.current = setTimeout(() => {
          if (lastLayoutRef.current.visible) {
            const next = { visible: false, width: 0, height: 0 };
            lastLayoutRef.current = next;
            void emit("overlay-preview-layout", next);
          }
          setNotice(null);
          setStreamText({ committed: "", tentative: "" });
          clearSmoothState();
          targetBubbleHeightRef.current = PREVIEW_MIN_H;
          setBubbleSize({ width: PREVIEW_MIN_W, height: PREVIEW_MIN_H });
        }, PREVIEW_EXIT_FADE_MS);
      } else if (prev.visible) {
        const next = { visible: false, width: 0, height: 0 };
        lastLayoutRef.current = next;
        targetBubbleHeightRef.current = PREVIEW_MIN_H;
        void emit("overlay-preview-layout", next);
      }
      kickSmoothScroll();
      return;
    }

    clearTimeout(exitTimerRef.current);
    const probe = probeRef.current;
    if (!probe) {
      kickSmoothScroll();
      return;
    }
    const rect = probe.getBoundingClientRect();
    const targetWidth = Math.min(
      PREVIEW_MAX_W,
      Math.max(PREVIEW_MIN_W, Math.ceil(rect.width)),
    );
    let liveContentHeight = 0;
    const cap = capRef.current;
    if (
      cap &&
      cap.firstElementChild &&
      shouldMeasureLiveHeight(
        cap.getBoundingClientRect().width,
        targetWidth,
        isFixedStage,
      )
    ) {
      const cs = window.getComputedStyle(cap);
      const padY =
        (parseFloat(cs.paddingTop) || 0) + (parseFloat(cs.paddingBottom) || 0);
      liveContentHeight =
        cap.firstElementChild.getBoundingClientRect().height + padY;
    }
    const { width, height } = computePreviewBubbleMetrics(
      rect.width,
      rect.height,
      liveContentHeight,
      {
        minW: PREVIEW_MIN_W,
        maxW: PREVIEW_MAX_W,
        minH: PREVIEW_MIN_H,
        maxH: PREVIEW_MAX_H,
      },
    );
    targetBubbleHeightRef.current = height;
    setBubbleSize((cur) =>
      cur.width === width && cur.height === height ? cur : { width, height },
    );

    const prev = lastLayoutRef.current;
    if (!prev.visible || prev.width !== width || prev.height !== height) {
      const next = { visible: true, width, height };
      lastLayoutRef.current = next;
      void emit("overlay-preview-layout", next);
    }
    kickSmoothScroll();
  }, [
    showPreviewBubble,
    streamText,
    displayedNodes,
    bubbleSize.width,
    modelLoadSlow,
    noticeText,
    working,
    liveNotice,
    isFixedStage,
    clearSmoothState,
    kickSmoothScroll,
  ]);

  const fixedSurfaceStyle = isFixedStage
    ? ({
        width: `${bubbleSize.width}px`,
        height: `${bubbleSize.height}px`,
      } as React.CSSProperties)
    : undefined;

  const fixedCapStyle = isFixedStage
    ? ({
        width: `${bubbleSize.width}px`,
      } as React.CSSProperties)
    : undefined;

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
          {renderProbeText()}
        </div>
      )}
      {(isFixedStage || showPreviewBubble) && (
        <div
          className={`spreview-surface ${showPreviewBubble ? "visible" : ""} ${liveNotice ? "cnotice" : ""}`}
          style={fixedSurfaceStyle}
        >
          <div
            dir={direction}
            className={`stext-cap ${overflowing ? "overflowing" : ""}`}
            style={fixedCapStyle}
            ref={capRef}
          >
            {renderLiveText()}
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
