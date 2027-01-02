/**
 * Pure grapheme-level temporal gradient reveal & damped scroll helpers
 * for the live transcription preview overlay (`PreviewOverlay`).
 */

export const PREVIEW_RESIZE_MS = 320;
export const PREVIEW_ENTRY_MS = 140;
export const PREVIEW_EXIT_FADE_MS = 160;
export const PREVIEW_REVEAL_BUDGET_MS = 260;
export const PREVIEW_CHUNK_FADE_MS = 240;
export const PREVIEW_SCROLL_DAMP = 0.5;

export interface GraphemeNode {
  id: number;
  char: string;
  isCommitted: boolean;
  animate: boolean;
}

const graphemeSegmenter: Intl.Segmenter | null =
  typeof Intl !== "undefined" && typeof Intl.Segmenter === "function"
    ? new Intl.Segmenter(undefined, { granularity: "grapheme" })
    : null;

/** Splits text into user-perceived grapheme clusters (CJK, Latin, emoji). */
export function toGraphemes(text: string): string[] {
  if (!text) return [];
  if (graphemeSegmenter) {
    return Array.from(graphemeSegmenter.segment(text), (s) => s.segment);
  }
  return Array.from(text);
}

/** Longest common prefix length between two grapheme sequences. */
export function commonPrefixLen(
  prev: readonly string[],
  next: readonly string[],
): number {
  const len = Math.min(prev.length, next.length);
  let i = 0;
  while (i < len && prev[i] === next[i]) {
    i++;
  }
  return i;
}

/**
 * Computes the reveal duration budget for a newly arrived chunk of graphemes.
 * Guarantees human-perceptible per-character cadence even on short bursts while
 * strictly capping total reveal duration at `maxBudgetMs` so latency never queues.
 */
export function computeEffectiveRevealBudget(
  addedCount: number,
  maxBudgetMs = PREVIEW_REVEAL_BUDGET_MS,
): number {
  if (addedCount <= 1 || maxBudgetMs <= 0) return 0;
  return Math.min(maxBudgetMs, Math.max(90, addedCount * 36));
}

/**
 * Maps elapsed rAF time within `effectiveBudgetMs` to how many newly arrived
 * graphemes should be appended so far (always at least 1 on frame 0 for zero
 * perceived onset latency).
 */
export function computeRevealTargetCount(
  elapsedMs: number,
  effectiveBudgetMs: number,
  totalAdded: number,
  currentAppended: number,
): number {
  if (totalAdded <= 0) return 0;
  if (effectiveBudgetMs <= 0 || elapsedMs >= effectiveBudgetMs) {
    return totalAdded;
  }
  const progress = Math.max(0, Math.min(1, elapsedMs / effectiveBudgetMs));
  // Linear-to-gentle-ease-out cadence preserves an evenly perceptible wave
  const eased = progress * 0.72 + (1 - Math.pow(1 - progress, 1.6)) * 0.28;
  return Math.min(
    totalAdded,
    Math.max(currentAppended, Math.floor(eased * totalAdded) + 1),
  );
}

export interface ReconcileResult {
  nodes: GraphemeNode[];
  nextId: number;
  lcp: number;
  remaining: string[];
  prevLen: number;
}

/**
 * Trims diverged tail nodes beyond the longest common prefix while preserving
 * exact object identities and IDs of untouched prefix nodes (preventing CSS
 * animation restarts), and updates committed/tentative styling in place.
 */
export function preparePrefixReconcile(
  prevNodes: readonly GraphemeNode[],
  nextGraphemes: readonly string[],
  committedGraphemeCount: number,
  nextIdStart: number,
): ReconcileResult {
  const prevChars = prevNodes.map((n) => n.char);
  const lcp = commonPrefixLen(prevChars, nextGraphemes);
  const kept: GraphemeNode[] = new Array(lcp);

  for (let i = 0; i < lcp; i++) {
    const prev = prevNodes[i];
    const shouldBeCommitted = i < committedGraphemeCount;
    kept[i] =
      prev.isCommitted === shouldBeCommitted
        ? prev
        : { ...prev, isCommitted: shouldBeCommitted };
  }

  return {
    nodes: kept,
    nextId: nextIdStart,
    lcp,
    remaining: nextGraphemes.slice(lcp),
    prevLen: prevNodes.length,
  };
}

/**
 * Appends `count` graphemes starting at `offset` from `remaining` onto `nodes`.
 * Revision replacements (`idx < prevLen`) skip emergence animation so ASR
 * tentative corrections never flash.
 */
export function appendRevealedGraphemes(
  nodes: readonly GraphemeNode[],
  lcp: number,
  remaining: readonly string[],
  offset: number,
  count: number,
  committedGraphemeCount: number,
  prevLen: number,
  nextIdStart: number,
  allowAnimate: boolean,
): { nodes: GraphemeNode[]; nextId: number } {
  if (count <= 0) {
    return { nodes: nodes as GraphemeNode[], nextId: nextIdStart };
  }
  const end = Math.min(remaining.length, offset + count);
  const added: GraphemeNode[] = [];
  let nextId = nextIdStart;
  for (let i = offset; i < end; i++) {
    const idx = lcp + i;
    const isRevisionReplace = idx < prevLen;
    added.push({
      id: nextId++,
      char: remaining[i],
      isCommitted: idx < committedGraphemeCount,
      animate: allowAnimate && !isRevisionReplace,
    });
  }
  return { nodes: [...nodes, ...added], nextId };
}

/** Exponentially damped scroll step toward `target` (snaps within 0.6px). */
export function nextDampedScrollTop(
  current: number,
  target: number,
  damp = PREVIEW_SCROLL_DAMP,
): { next: number; settled: boolean } {
  const diff = target - current;
  if (Math.abs(diff) <= 0.6) {
    return { next: target, settled: true };
  }
  return { next: current + diff * damp, settled: false };
}

export interface PreviewSizeBounds {
  minW: number;
  maxW: number;
  minH: number;
  maxH: number;
}

/**
 * Whether `.stext-cap`'s rendered width already matches `targetWidth` so its
 * live `<p>` height can be trusted. When `isFixedStage` is true and the bubble
 * is widening in the current commit, `.stext-cap` still has the previous narrow
 * width in the DOM during `useLayoutEffect`, so measuring it would read a false
 * early wrap.
 */
export function shouldMeasureLiveHeight(
  capWidth: number,
  targetWidth: number,
  isFixedStage: boolean,
): boolean {
  if (!isFixedStage) return true;
  return Math.abs(capWidth - targetWidth) <= 1;
}

/**
 * Computes the target preview bubble size from both the hidden probe and the
 * live rendered content height (the live `<p>` height + vertical padding).
 * Taking `Math.max(probeHeight, liveContentHeight)` prevents the bubble from
 * getting stuck at 1-line height when per-grapheme `<span class="g-char">`
 * nodes wrap 1–2px earlier than the continuous-text probe.
 */
export function computePreviewBubbleMetrics(
  probeWidth: number,
  probeHeight: number,
  liveContentHeight: number,
  bounds: PreviewSizeBounds,
): { width: number; height: number } {
  const width = Math.min(
    bounds.maxW,
    Math.max(bounds.minW, Math.ceil(probeWidth)),
  );
  const rawHeight = Math.max(
    Math.ceil(probeHeight),
    Math.ceil(liveContentHeight),
  );
  const height = Math.min(bounds.maxH, Math.max(bounds.minH, rawHeight));
  return { width, height };
}

/**
 * Computes the desired scroll position and overflow-mask state for `.stext-cap`.
 * While the content still fits within `maxHeight` (e.g. 1 -> 2 -> 3 lines),
 * never scroll Line 1 out of view or enable the top fade mask — even during a
 * CSS height transition where `clientHeight` temporarily lags behind `scrollHeight`.
 */
export function computePreviewScrollTarget(
  scrollHeight: number,
  clientHeight: number,
  targetBubbleHeight: number,
  maxHeight: number,
): { targetScrollTop: number; isOverflowing: boolean } {
  if (scrollHeight <= maxHeight + 1) {
    return { targetScrollTop: 0, isOverflowing: false };
  }
  const effectiveViewport = Math.min(
    maxHeight,
    Math.max(clientHeight, targetBubbleHeight),
  );
  const targetScrollTop = Math.max(0, scrollHeight - effectiveViewport);
  return { targetScrollTop, isOverflowing: true };
}
