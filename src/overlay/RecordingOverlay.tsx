import { listen } from "@tauri-apps/api/event";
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

const isTopPosition = (pos: OverlayPosition) =>
  pos === "top" || pos === "top_left" || pos === "top_right";

const horizontalAlignClass = (pos: OverlayPosition) => {
  if (pos === "top_left" || pos === "bottom_left") return "align-left";
  if (pos === "top_right" || pos === "bottom_right") return "align-right";
  return "align-center";
};

// 18 chronological left-scrolling soundwave bars (newest pushed on right, scrolling left)
const WAVE_BARS = 18;
const WAVE_REST_HEIGHT = 3.5;
const WAVE_TICK_MS = 45;

const SLOW_MODEL_LOAD_MS = 2000;
const OVERLAY_FADE_MS = 300;
const NOTICE_PILL_CHROME = 44;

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

const RecordingOverlay: React.FC = () => {
  const { t } = useTranslation();
  const [isVisible, setIsVisible] = useState(false);
  const [state, setState] = useState<OverlayState>("recording");
  const [captureReady, setCaptureReady] = useState(false);
  const [modelLoadSlow, setModelLoadSlow] = useState(false);
  const modelLoadTimerRef = useRef<ReturnType<typeof setTimeout>>();
  const [levels, setLevels] = useState<number[]>(Array(WAVE_BARS).fill(0));
  const [streamText, setStreamText] = useState<StreamTextEvent>({
    committed: "",
    tentative: "",
  });
  const [phase, setPhase] = useState<StreamPhase>("listening");
  const [session, setSession] = useState(0);
  const [dockPosition, setDockPosition] = useState<OverlayPosition>("bottom");
  const [overflowing, setOverflowing] = useState(false);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [noticeWidth, setNoticeWidth] = useState<number>();
  const noticeProbeRef = useRef<HTMLSpanElement>(null);
  const fadeTimerRef = useRef<ReturnType<typeof setTimeout>>();

  const pendingEnergyRef = useRef<number>(0);
  const showSeqRef = useRef(0);
  const capRef = useRef<HTMLDivElement>(null);
  const direction = getLanguageDirection(i18n.language);
  const isMac = osType() === "macos";
  const pasteKey = isMac ? "⌘V" : "Ctrl+V";

  const verticalClass = isTopPosition(dockPosition) ? "top" : "bottom";
  const alignClass = horizontalAlignClass(dockPosition);

  const refreshOverlaySettings = async () => {
    try {
      const settings = await commands.getAppSettings();
      if (settings.status === "ok" && settings.data.overlay_position) {
        setDockPosition(settings.data.overlay_position);
      }
    } catch {
      // Keep previous/default placement
    }
  };

  useEffect(() => {
    let mounted = true;
    const unlisteners: Array<() => void> = [];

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
        }),
      );

      register(
        await listen<Notice>("overlay-notice", (event) => {
          clearTimeout(fadeTimerRef.current);
          setNotice(event.payload);
        }),
      );

      register(
        await listen("show-overlay", async (event) => {
          const seq = ++showSeqRef.current;
          const overlayState = event.payload as OverlayState;
          clearTimeout(fadeTimerRef.current);
          if (!isNoticeState(overlayState)) setNotice(null);
          if (
            overlayState === "recording" ||
            overlayState === "streaming" ||
            overlayState === "deactivated"
          ) {
            setCaptureReady(false);
            pendingEnergyRef.current = 0;
            setLevels(Array(WAVE_BARS).fill(0));
            setStreamText({ committed: "", tentative: "" });
          }

          await syncLanguageFromSettings();
          await refreshOverlaySettings();
          if (!mounted || seq !== showSeqRef.current) return;
          setState(overlayState);
          if (overlayState === "streaming") {
            setPhase("listening");
            setSession((s) => s + 1);
          }
          setIsVisible(true);
        }),
      );

      register(
        await listen("hide-overlay", () => {
          showSeqRef.current += 1;
          setIsVisible(false);
          setCaptureReady(false);
          pendingEnergyRef.current = 0;
          clearTimeout(fadeTimerRef.current);
          fadeTimerRef.current = setTimeout(() => {
            setNotice(null);
            setStreamText({ committed: "", tentative: "" });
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

    setupEventListeners();

    return () => {
      mounted = false;
      for (const unlisten of unlisteners) {
        unlisten();
      }
      clearTimeout(modelLoadTimerRef.current);
      clearTimeout(fadeTimerRef.current);
    };
  }, []);

  // Fixed-cadence chronological left-scroll ticker: pushes newest voice energy
  // on the right and shifts the waveform timeline left every WAVE_TICK_MS.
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

  useLayoutEffect(() => {
    const el = capRef.current;
    if (!el) return;
    setOverflowing(el.scrollHeight > el.clientHeight + 1);
    el.scrollTop = el.scrollHeight;
  }, [streamText, modelLoadSlow, notice, state]);

  useEffect(() => {
    setOverflowing(false);
  }, [session]);

  const shownNotice = notice && isNoticeState(state) ? notice : null;
  const noticeTitle = shownNotice
    ? t(noticeDisplay(shownNotice.code).title)
    : "";
  const focusCopiedLabel = t("overlay.copiedToClipboard", { pasteKey });
  const probeLabel = state === "focus_copied" ? focusCopiedLabel : noticeTitle;

  useLayoutEffect(() => {
    const probe = noticeProbeRef.current;
    if (!probe) return;
    setNoticeWidth(
      Math.ceil(probe.getBoundingClientRect().width) + NOTICE_PILL_CHROME,
    );
  }, [probeLabel, isVisible, state]);

  if (!isVisible && !shownNotice) return null;

  // Chronological left-scrolling waveform: newest bar enters on the right and scrolls left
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

  // ---- State 1: Hands-Free Deactivated Dark Microphone Capsule ----
  if (state === "deactivated") {
    return (
      <div
        dir="ltr"
        className={`ov-stage ${verticalClass} ${alignClass} ov-fade ${isVisible ? "show" : ""}`}
      >
        <div
          className="sdeact-indicator"
          onMouseDown={handleDragStart}
          aria-hidden="true"
        >
          <svg
            className="sdeact-icon"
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
        </div>
      </div>
    );
  }

  // ---- Focus-Changed Clipboard Copy Badge ----
  if (state === "focus_copied") {
    return (
      <div
        dir="ltr"
        className={`ov-stage ${verticalClass} ${alignClass} ov-fade ${isVisible ? "show" : ""}`}
      >
        <span ref={noticeProbeRef} className="nlabel nprobe" aria-hidden="true">
          {focusCopiedLabel}
        </span>
        <div
          className="scard compact ccopied"
          onMouseDown={handleDragStart}
          style={noticeWidth ? { width: noticeWidth } : undefined}
        >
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

  // Ultra-slim minimalist waveform-only pill
  const compactWaveRow = (mode: "ready" | "arming" | "processing") => (
    <div className="sbase">{renderWaveform(mode)}</div>
  );

  const noticeRow = (
    <div className="sbase snotice" dir={direction}>
      <NoticeBadgeIcon className="nglyph" />
      <span className="nlabel">{noticeTitle}</span>
    </div>
  );
  const noticeProbe = shownNotice && (
    <span ref={noticeProbeRef} className="nlabel nprobe" aria-hidden="true">
      {noticeTitle}
    </span>
  );
  const noticeClass = shownNotice ? `cnotice level-${shownNotice.level}` : "";

  // ---- State 3: Live streaming with detached floating preview above the capsule ----
  const liveNotice = state === "live_notice" ? shownNotice : null;
  if (state === "streaming" || liveNotice) {
    const hasText =
      streamText.committed.length > 0 || streamText.tentative.length > 0;
    const working = !liveNotice && phase === "working";
    const noticeText =
      liveNotice && !hasText
        ? (noticeDisplay(liveNotice.code).explanation?.(t) ?? liveNotice.detail)
        : null;
    const loadingNotice = !liveNotice && modelLoadSlow && !working && !hasText;
    const showPreviewBubble = liveNotice
      ? hasText || !!noticeText
      : hasText || loadingNotice;

    return (
      <div dir="ltr" className={`ov-stage ${verticalClass} ${alignClass}`}>
        {noticeProbe}
        <div
          key={session}
          className={`sstream-wrap ${verticalClass} ${alignClass} ${isVisible ? "" : "leaving"}`}
        >
          {showPreviewBubble && (
            <div className={`spreview-bubble ${liveNotice ? "cnotice" : ""}`}>
              <div
                dir={direction}
                className={`stext-cap ${overflowing ? "overflowing" : ""}`}
                ref={capRef}
              >
                <p>
                  {loadingNotice && (
                    <span className="sloading">
                      {t("overlay.loadingModel")}
                    </span>
                  )}
                  {noticeText && <span className="ndetail">{noticeText}</span>}
                  <span className="committed">
                    {streamText.committed ? streamText.committed + " " : ""}
                  </span>
                  <span className="tentative">{streamText.tentative}</span>
                  {!working && !loadingNotice && !liveNotice && (
                    <span className="scaret" />
                  )}
                </p>
              </div>
            </div>
          )}
          <div
            className={`scard compact ${working ? "cworking" : ""} ${noticeClass}`}
            onMouseDown={handleDragStart}
            style={liveNotice ? { width: noticeWidth } : undefined}
          >
            {liveNotice
              ? noticeRow
              : compactWaveRow(
                  working ? "processing" : captureReady ? "ready" : "arming",
                )}
          </div>
        </div>
      </div>
    );
  }

  // ---- State 2: Minimal compact capsule ----
  const working = state === "transcribing" || state === "processing";

  return (
    <div
      dir="ltr"
      className={`ov-stage ${verticalClass} ${alignClass} ov-fade ${isVisible ? "show" : ""}`}
    >
      {noticeProbe}
      <div
        className={`scard compact ${working && isVisible ? "cworking" : ""} ${noticeClass}`}
        onMouseDown={handleDragStart}
        style={shownNotice ? { width: noticeWidth } : undefined}
      >
        {shownNotice
          ? noticeRow
          : compactWaveRow(
              working ? "processing" : captureReady ? "ready" : "arming",
            )}
      </div>
    </div>
  );
};

export default RecordingOverlay;
