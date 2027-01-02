import assert from "node:assert/strict";
import {
  DEFAULT_REMOTE_ASR_MODEL,
  isLocalModelActive,
  isRemoteAsrActive,
  resolveRemoteAsrModelName,
} from "./activeAsr";

// Default fallback for null / undefined / empty / whitespace remote_asr_model
assert.equal(resolveRemoteAsrModelName(undefined), DEFAULT_REMOTE_ASR_MODEL);
assert.equal(resolveRemoteAsrModelName(null), DEFAULT_REMOTE_ASR_MODEL);
assert.equal(resolveRemoteAsrModelName(""), DEFAULT_REMOTE_ASR_MODEL);
assert.equal(resolveRemoteAsrModelName("   \t  "), DEFAULT_REMOTE_ASR_MODEL);

// Custom user-configured remote ASR model name is trimmed and preserved
assert.equal(
  resolveRemoteAsrModelName("  qwen-audio-4-asr-realtime-2026  "),
  "qwen-audio-4-asr-realtime-2026",
);

// Remote ASR active detection
assert.equal(isRemoteAsrActive(null), false);
assert.equal(isRemoteAsrActive({}), false);
assert.equal(isRemoteAsrActive({ remote_asr_enabled: false }), false);
assert.equal(isRemoteAsrActive({ remote_asr_enabled: true }), true);

// Local model active state is suppressed whenever remote ASR is enabled
assert.equal(
  isLocalModelActive("whisper-large-v3", "whisper-large-v3", true),
  false,
);
assert.equal(
  isLocalModelActive("whisper-large-v3", "whisper-large-v3", false),
  true,
);
assert.equal(
  isLocalModelActive("whisper-small", "whisper-large-v3", false),
  false,
);
assert.equal(isLocalModelActive("", "", false), false);

console.log("activeAsr: all assertions passed");
