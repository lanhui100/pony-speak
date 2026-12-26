import { listen } from "@tauri-apps/api/event";
import { type as osType } from "@tauri-apps/plugin-os";
import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import "./RecordingOverlay.css";
import { commands, events } from "@/bindings";
import type {
  Notice,
  StreamPhase,
  StreamPhaseEvent,
  StreamTextEvent,
  StreamWorkKind,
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

// 11 symmetrical center-weighted soundwave bars with light placeholder baseline
const WAVE_BARS = 11;
const CENTER_IDX = Math.floor(WAVE_BARS / 2);
const BELL_WEIGHTS = [
  0.34, 0.5, 0.68, 0.84, 0.95, 1.0, 0.95, 0.84, 0.68, 0.5, 0.34,
];
const REST_HEIGHTS = [3.5, 4, 4.5, 5, 5.5, 6, 5.5, 5, 4.5, 4, 3.5];

const SLOW_MODEL_LOAD_MS = 2000;
const OVERLAY_FADE_MS = 300;
const NOTICE_PILL_CHROME = 44;

const formatShortcutLabel = (raw: string | undefined): string => {
  if (!raw) return "";
  return raw
    .split("+")
    .map((part) => {
      const p = part.trim().toLowerCase();
      if (p === "ctrl" || p === "control") return "Ctrl";
      if (p === "shift") return "Shift";
      if (p === "alt") return "Alt";
      if (p === "option") return "Option";
      if (p === "cmd" || p === "command" || p === "super" || p === "meta") {
        return "Cmd";
      }
      if (p === "space") return "Space";
      return p.length === 1 ? p.toUpperCase() : p[0].toUpperCase() + p.slice(1);
    })
    .join("+");
};

/**
 * Transforms raw mic FFT/level bins into a natural, center-weighted symmetric
 * 11-bar voice envelope with fast attack and smooth exponential decay.
 */
const computeCenterWeightedLevels = (
  prev: number[],
  raw: number[],
): number[] => {
  if (!raw || raw.length === 0) {
    return prev.map((v) => v * 0.72);
  }

  let sumSq = 0;
  let peak = 0;
  for (let i = 0; i < raw.length; i++) {
    const val = Math.max(0, Math.min(1, raw[i] || 0));
    sumSq += val * val;
    if (val > peak) peak = val;
  }
  const rms = Math.sqrt(sumSq / raw.length);
  const overall = Math.min(1, rms * 0.65 + peak * 0.55);

  const next = new Array<number>(WAVE_BARS);
  for (let i = 0; i < WAVE_BARS; i++) {
    const dist = Math.abs(i - CENTER_IDX);
    const lowIdx = Math.min(raw.length - 1, dist);
    const highIdx = Math.min(raw.length - 1, dist + 3);
    const lowVal = Math.max(0, Math.min(1, raw[lowIdx] || 0));
    const highVal = Math.max(0, Math.min(1, raw[highIdx] || 0));
    const band = (lowVal * 0.6 + highVal * 0.4) * 0.45;
    const rawTarget = Math.min(1, (overall * 0.7 + band) * BELL_WEIGHTS[i]);
    // Gate very low noise floor cleanly so idle stays in light placeholder state
    const target = rawTarget < 0.035 ? 0 : rawTarget;
    const p = prev[i] || 0;
    // Fast attack on speech onset, smooth exponential decay on silence
    const alpha = target > p ? 0.55 : 0.22;
    const smoothed = p + (target - p) * alpha;
    next[i] = smoothed < 0.005 ? 0 : smoothed;
  }
  return next;
};

const RecordingOverlay: React.FC = () => {
  const { t } = useTranslation();
  const [isVisible, setIsVisible] = useState(false);
  const [state, setState] = useState<OverlayState>("recording");
  const [captureReady, setCaptureReady] = useState(false);
  const [modelLoading, setModelLoading] = useState(false);
  const [modelLoadSlow, setModelLoadSlow] = useState(false);
  const modelLoadTimerRef = useRef<ReturnType<typeof setTimeout>>();
  const [loadNoticeShown, setLoadNoticeShown] = useState(false);
  const [levels, setLevels] = useState<number[]>(Array(WAVE_BARS).fill(0));
  const [streamText, setStreamText] = useState<StreamTextEvent>({
    committed: "",
    tentative: "",
  });
  const [phase, setPhase] = useState<StreamPhase>("listening");
  const [workKind, setWorkKind] = useState<StreamWorkKind>("transcribing");
  const [elapsed, setElapsed] = useState(0);
  const [session, setSession] = useState(0);
  const [position, setPosition] = useState<"top" | "bottom">("bottom");
  const [overflowing, setOverflowing] = useState(false);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [noticeWidth, setNoticeWidth] = useState<number>();
  const [handsFreeMode, setHandsFreeMode] = useState(false);
  const [handsFreeShortcut, setHandsFreeShortcut] = useState("");
  const [deactivatedHover, setDeactivatedHover] = useState(false);
  const noticeProbeRef = useRef<HTMLSpanElement>(null);
  const fadeTimerRef = useRef<ReturnType<typeof setTimeout>>();

  const smoothedLevelsRef = useRef<number[]>(Array(WAVE_BARS).fill(0));
  const showSeqRef = useRef(0);
  const capRef = useRef<HTMLDivElement>(null);
  const pinnedRef = useRef(true);
  const direction = getLanguageDirection(i18n.language);
  const isMac = osType() === "macos";
  const pasteKey = isMac ? "⌘V" : "Ctrl+V";

  const refreshOverlaySettings = async () => {
    try {
      const settings = await commands.getAppSettings();
      if (settings.status === "ok") {
        setPosition(
          settings.data.overlay_position === "top" ? "top" : "bottom",
        );
        setHandsFreeMode(Boolean(settings.data.hands_free_mode));
        const binding =
          settings.data.bindings?.hands_free_toggle?.current_binding;
        setHandsFreeShortcut(formatShortcutLabel(binding));
      }
    } catch {
      // Keep previous/default placement & shortcut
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
          if (overlayState !== "deactivated") setDeactivatedHover(false);
          if (
            overlayState === "recording" ||
            overlayState === "streaming" ||
            overlayState === "deactivated"
          ) {
            setCaptureReady(false);
            smoothedLevelsRef.current = Array(WAVE_BARS).fill(0);
            setLevels(Array(WAVE_BARS).fill(0));
            setStreamText({ committed: "", tentative: "" });
          }

          await syncLanguageFromSettings();
          await refreshOverlaySettings();
          if (!mounted || seq !== showSeqRef.current) return;
          setState(overlayState);
          if (overlayState === "streaming") {
            setPhase("listening");
            setWorkKind("transcribing");
            setElapsed(0);
            setLoadNoticeShown(false);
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
          setDeactivatedHover(false);
          clearTimeout(fadeTimerRef.current);
          fadeTimerRef.current = setTimeout(() => {
            setNotice(null);
            setStreamText({ committed: "", tentative: "" });
          }, OVERLAY_FADE_MS);
        }),
      );

      register(
        await listen<string>("hands-free-state", async (event) => {
          const hfState = event.payload;
          if (hfState === "off") {
            setHandsFreeMode(false);
          } else {
            await refreshOverlaySettings();
          }
        }),
      );

      register(
        await listen("recording-ready", () => {
          setElapsed(0);
          setCaptureReady(true);
        }),
      );

      register(
        await listen<number[]>("mic-level", (event) => {
          const next = computeCenterWeightedLevels(
            smoothedLevelsRef.current,
            event.payload,
          );
          smoothedLevelsRef.current = next;
          setLevels(next);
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
          if (payload.kind) setWorkKind(payload.kind);
        }),
      );

      register(
        await listen<ModelStateEvent>("model-state-changed", (event) => {
          const type = event.payload.event_type;
          if (type === "loading_started") {
            clearTimeout(modelLoadTimerRef.current);
            setModelLoading(true);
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
            setModelLoading(false);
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

  useEffect(() => {
    if (state !== "streaming" || !isVisible || !captureReady) return;
    const id = setInterval(() => setElapsed((e) => e + 1), 1000);
    return () => clearInterval(id);
  }, [state, isVisible, captureReady]);

  useLayoutEffect(() => {
    const el = capRef.current;
    if (!el) return;
    setOverflowing(el.scrollHeight > el.clientHeight + 1);
    if (pinnedRef.current) el.scrollTop = el.scrollHeight;
  }, [streamText]);

  useEffect(() => {
    if (modelLoadSlow && state === "streaming") setLoadNoticeShown(true);
  }, [modelLoadSlow, state, session]);

  useEffect(() => {
    pinnedRef.current = true;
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

  const handleStreamScroll = () => {
    const el = capRef.current;
    if (!el) return;
    pinnedRef.current = el.scrollHeight - el.scrollTop - el.clientHeight <= 16;
  };

  const handleStopOrPause = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (handsFreeMode) {
      commands.toggleHandsFreeActive();
    } else {
      commands.cancelOperation();
    }
  };

  const fmtTime = (s: number) =>
    `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;

  const transcribingLabel = modelLoading
    ? t("overlay.loadingModel")
    : t("overlay.transcribing");

  // Center-weighted waveform: light placeholder bars when quiet, crimson jump on voice
  const renderWaveform = (mode: "ready" | "arming" | "processing") => (
    <div className={`swave ${mode}`}>
      {levels.map((v, i) => {
        const activation = Math.min(1, Math.max(0, (v - 0.04) / 0.32));
        const restH = REST_HEIGHTS[i];
        const clampedV = Math.max(0, Math.min(1, v));
        const height =
          mode === "ready"
            ? Math.max(
                restH,
                Math.min(16, restH + Math.pow(clampedV, 0.72) * (16 - restH)),
              )
            : restH;
        const barStyle = {
          height: `${height.toFixed(2)}px`,
          "--bar-act": activation.toFixed(3),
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

  const stopBtn = (
    <button
      className="sx"
      aria-label={
        handsFreeMode ? t("overlay.pauseHandsFree") : t("tray.cancel")
      }
      title={handsFreeMode ? t("overlay.pauseHandsFree") : t("tray.cancel")}
      onClick={handleStopOrPause}
    >
      {handsFreeMode ? (
        <svg viewBox="0 0 16 16" aria-hidden="true">
          <rect x="4" y="4" width="8" height="8" rx="1.5" fill="currentColor" />
        </svg>
      ) : (
        <svg viewBox="0 0 16 16" aria-hidden="true">
          <path
            d="M4 4 L12 12 M12 4 L4 12"
            stroke="currentColor"
            strokeWidth="1.6"
            strokeLinecap="round"
          />
        </svg>
      )}
    </button>
  );

  // ---- State 1: Hands-Free Deactivated Circular Capsule ----
  if (state === "deactivated") {
    const tooltipText = handsFreeShortcut
      ? t("overlay.handsFreeDeactivatedTooltip", {
          shortcut: handsFreeShortcut,
        })
      : t("overlay.handsFreeDeactivatedTooltipNoKey");

    return (
      <div
        dir={direction}
        className={`ov-stage ${position} ov-fade ${isVisible ? "show" : ""}`}
      >
        <div className={`sdeact-wrap ${position}`}>
          <div
            className={`sdeact-tip ${deactivatedHover ? "show" : ""}`}
            role="tooltip"
          >
            {tooltipText}
          </div>
          <button
            type="button"
            className="scard sdeact-btn"
            aria-label={tooltipText}
            onMouseEnter={() => setDeactivatedHover(true)}
            onMouseLeave={() => setDeactivatedHover(false)}
            onClick={() => commands.toggleHandsFreeActive()}
          >
            {/* Semantic MicOff icon */}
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
              <line x1="2" y1="2" x2="22" y2="22" />
              <path d="M18.89 13.23A7.12 7.12 0 0 0 19 12v-2" />
              <path d="M5 10v2a7 7 0 0 0 12 5" />
              <path d="M15 9.34V5a3 3 0 0 0-5.68-1.33" />
              <path d="M9 9v3a3 3 0 0 0 5.12 2.12" />
              <line x1="12" y1="19" x2="12" y2="22" />
            </svg>
          </button>
        </div>
      </div>
    );
  }

  // ---- Focus-Changed Clipboard Copy Badge ----
  if (state === "focus_copied") {
    return (
      <div
        dir={direction}
        className={`ov-stage ${position} ov-fade ${isVisible ? "show" : ""}`}
      >
        <span ref={noticeProbeRef} className="nlabel nprobe" aria-hidden="true">
          {focusCopiedLabel}
        </span>
        <div
          className="scard compact ccopied"
          style={noticeWidth ? { width: noticeWidth } : undefined}
          onClick={() => commands.dismissOverlayNotice()}
        >
          <div className="sbase snotice">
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

  // Ultra-slim compact row: waveform (plus stop button when Hands-Free is active)
  const compactWaveRow = (mode: "ready" | "arming" | "processing") =>
    handsFreeMode ? (
      <div className="sbase sbase-hf-compact">
        <div className="sbase-l" />
        {renderWaveform(mode)}
        <div className="sbase-r">{stopBtn}</div>
      </div>
    ) : (
      <div className="sbase">{renderWaveform(mode)}</div>
    );

  // Expanded live streaming row
  const liveListeningRow = (
    <div className="sbase sbase-live">
      <div className="sbase-l" />
      {renderWaveform(captureReady ? "ready" : "arming")}
      <div className="sbase-r">
        <span className="stimer">{fmtTime(elapsed)}</span>
        {stopBtn}
      </div>
    </div>
  );

  const liveWorkingRow = (label: string) => (
    <div className="sbase sbase-live">
      <div className="sbase-l" />
      <span className="swork-label">{label}</span>
      <div className="sbase-r">{stopBtn}</div>
    </div>
  );

  const noticeRow = (
    <div className="sbase snotice">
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
  const dismissNotice = shownNotice
    ? () => commands.dismissOverlayNotice()
    : undefined;

  // ---- State 3: Live streaming / transcribing / polishing overlay ----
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
    const open = liveNotice
      ? hasText || !!noticeText
      : hasText || loadingNotice || (loadNoticeShown && !working);
    const collapsed = working && !hasText;

    return (
      <div dir={direction} className={`ov-stage ${position}`}>
        {noticeProbe}
        <div
          key={session}
          className={`scard ${open ? "open" : ""} ${collapsed ? "working" : ""} ${
            handsFreeMode && !open ? "hf-compact" : ""
          } ${isVisible ? "" : "leaving"} ${noticeClass}`}
          style={liveNotice && !open ? { width: noticeWidth } : undefined}
          onClick={dismissNotice}
        >
          <div className="stext">
            <div className="stext-clip">
              <div
                className={`stext-cap ${overflowing ? "overflowing" : ""}`}
                ref={capRef}
                onScroll={handleStreamScroll}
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
          </div>
          {liveNotice
            ? noticeRow
            : open
              ? working
                ? liveWorkingRow(
                    workKind === "polishing"
                      ? t("overlay.processing")
                      : transcribingLabel,
                  )
                : liveListeningRow
              : compactWaveRow(
                  working ? "processing" : captureReady ? "ready" : "arming",
                )}
        </div>
      </div>
    );
  }

  // ---- State 2: Minimal compact capsule ----
  const working = state === "transcribing" || state === "processing";

  return (
    <div
      dir={direction}
      className={`ov-stage ${position} ov-fade ${isVisible ? "show" : ""}`}
    >
      {noticeProbe}
      <div
        className={`scard compact ${working && isVisible ? "cworking" : ""} ${
          handsFreeMode && !shownNotice ? "hf-compact" : ""
        } ${noticeClass}`}
        style={shownNotice ? { width: noticeWidth } : undefined}
        onClick={dismissNotice}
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
