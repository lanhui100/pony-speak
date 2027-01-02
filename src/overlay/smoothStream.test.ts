import assert from "node:assert/strict";
import {
  PREVIEW_REVEAL_BUDGET_MS,
  PREVIEW_SCROLL_DAMP,
  appendRevealedGraphemes,
  commonPrefixLen,
  computeEffectiveRevealBudget,
  computePreviewBubbleMetrics,
  computePreviewScrollTarget,
  computeRevealTargetCount,
  nextDampedScrollTop,
  preparePrefixReconcile,
  shouldMeasureLiveHeight,
  toGraphemes,
} from "./smoothStream";

// 1. Grapheme segmentation (CJK + Latin + emoji)
assert.deepEqual(toGraphemes(""), []);
assert.deepEqual(toGraphemes("你好AB"), ["你", "好", "A", "B"]);
assert.equal(toGraphemes("👋🏽hi").length, 3);

// 2. Longest common prefix
assert.equal(commonPrefixLen(["你", "好", "呀"], ["你", "好", "吗"]), 2);
assert.equal(commonPrefixLen(["a", "b"], ["a", "b", "c", "d"]), 2);
assert.equal(commonPrefixLen([], ["a"]), 0);

// 3. Reveal budget & monotonic target count
assert.equal(computeEffectiveRevealBudget(1), 0);
assert.equal(computeEffectiveRevealBudget(2), 90);
assert.equal(computeEffectiveRevealBudget(5), 180);
assert.equal(computeEffectiveRevealBudget(20), PREVIEW_REVEAL_BUDGET_MS);

const totalAdded = 8;
const budget = computeEffectiveRevealBudget(totalAdded);
const c0 = computeRevealTargetCount(0, budget, totalAdded, 0);
const cMid = computeRevealTargetCount(budget / 2, budget, totalAdded, c0);
const cEnd = computeRevealTargetCount(budget, budget, totalAdded, cMid);
assert.equal(c0, 1);
assert.ok(cMid > c0 && cMid < totalAdded);
assert.equal(cEnd, totalAdded);

// 4. Prefix reconciliation preserves stable IDs and suppresses flash on revision rollback
const initialTarget = toGraphemes("我们改成透明无台");
const r1 = preparePrefixReconcile([], initialTarget, 4, 1);
const a1 = appendRevealedGraphemes(
  r1.nodes,
  r1.lcp,
  r1.remaining,
  0,
  r1.remaining.length,
  4,
  r1.prevLen,
  r1.nextId,
  true,
);
assert.equal(a1.nodes.length, 8);
assert.ok(a1.nodes.every((n) => n.animate));
const preservedIds = a1.nodes.slice(0, 6).map((n) => n.id);

// Simulate ASR revision: "无台" -> "舞台，支持" (rollback 2 chars, extend +2 chars)
const revisedTarget = toGraphemes("我们改成透明舞台，支持");
const r2 = preparePrefixReconcile(a1.nodes, revisedTarget, 8, a1.nextId);
assert.equal(r2.lcp, 6);
assert.deepEqual(
  r2.nodes.map((n) => n.id),
  preservedIds,
);
assert.ok(r2.nodes.every((n) => n.isCommitted));

const a2 = appendRevealedGraphemes(
  r2.nodes,
  r2.lcp,
  r2.remaining,
  0,
  r2.remaining.length,
  8,
  r2.prevLen,
  r2.nextId,
  true,
);
assert.equal(a2.nodes.length, 11);
// Indices 6 & 7 replaced previous tentative chars -> animate=false (no flashy re-fade)
assert.equal(a2.nodes[6].animate, false);
assert.equal(a2.nodes[7].animate, false);
// Indices 8, 9, 10 are newly extended chars -> animate=true
assert.equal(a2.nodes[8].animate, true);
assert.equal(a2.nodes[9].animate, true);
assert.equal(a2.nodes[10].animate, true);

// 5. Damped scroll convergence
const s1 = nextDampedScrollTop(0, 100, PREVIEW_SCROLL_DAMP);
assert.equal(s1.settled, false);
assert.equal(s1.next, 50);
const sSnap = nextDampedScrollTop(99.5, 100, PREVIEW_SCROLL_DAMP);
assert.equal(sSnap.settled, true);
assert.equal(sSnap.next, 100);

// 6. Preview bubble metrics: live wrap taller than probe grows to 2 lines without getting stuck at 1 line
const bounds = { minW: 72, maxW: 480, minH: 38, maxH: 156 };
assert.deepEqual(computePreviewBubbleMetrics(479.4, 40.2, 60.4, bounds), {
  width: 480,
  height: 61,
});
// Shrinking back to 1 line when both probe and live content are 1 line (no oscillation)
assert.deepEqual(computePreviewBubbleMetrics(200, 40, 40, bounds), {
  width: 200,
  height: 40,
});
// Clamped to max height
assert.deepEqual(computePreviewBubbleMetrics(500, 180, 210, bounds), {
  width: 480,
  height: 156,
});

// 7. Preview scroll target: never scrolls Line 1 out of view while still growing (<= maxHeight)
// Mid-transition from 1 line (clientHeight=40) to 2 lines (scrollHeight=60, target=60)
assert.deepEqual(computePreviewScrollTarget(60, 40, 60, 156), {
  targetScrollTop: 0,
  isOverflowing: false,
});
// Even right at maxHeight boundary (156px), still no overflow
assert.deepEqual(computePreviewScrollTarget(156, 120, 156, 156), {
  targetScrollTop: 0,
  isOverflowing: false,
});
// True overflow beyond maxHeight enables scroll + fade mask without mid-transition overshoot
assert.deepEqual(computePreviewScrollTarget(200, 140, 156, 156), {
  targetScrollTop: 44,
  isOverflowing: true,
});

// 8. Stale-width guard: skip live height measurement while fixed-stage DOM cap is still at old narrow width
assert.equal(shouldMeasureLiveHeight(200, 360, true), false);
assert.equal(shouldMeasureLiveHeight(359.4, 360, true), true);
assert.equal(shouldMeasureLiveHeight(200, 360, false), true);

console.log("smoothStream: all assertions passed");
