import assert from "node:assert/strict";
import {
  formatErrorLogsDiagnostic,
  formatNoticeDiagnostic,
  shortLogTarget,
} from "./formatDiagnostic";

const noticeText = formatNoticeDiagnostic({
  version: "0.13.9",
  level: "error",
  title: "Post-processing failed",
  explanation: "Original transcription was pasted.",
  detail: "os error 10053",
  timestamp: "2026-12-30T08:21:49.000Z",
});

assert.equal(
  noticeText,
  [
    "Pony Speak v0.13.9 | ERROR | 2026-12-30T08:21:49.000Z",
    "Title: Post-processing failed",
    "Explanation: Original transcription was pasted.",
    "Detail: os error 10053",
  ].join("\n"),
);

const minimalNotice = formatNoticeDiagnostic({
  version: null,
  level: "warning",
  title: "Model warning",
  explanation: "   ",
  detail: null,
  timestamp: "2026-12-30T08:21:49.000Z",
});

assert.equal(
  minimalNotice,
  [
    "Pony Speak unknown | WARNING | 2026-12-30T08:21:49.000Z",
    "Title: Model warning",
  ].join("\n"),
);

const logsText = formatErrorLogsDiagnostic({
  version: "0.13.9",
  timestamp: "2026-12-30T08:25:00.000Z",
  entries: [
    {
      timestamp: "2026-12-30 08:21:49",
      level: "ERROR",
      target: "pony_speak_lib::llm_client",
      message: "HTTP retry failed: os error 10053",
    },
  ],
});

assert.equal(
  logsText,
  [
    "Pony Speak v0.13.9 | Error Logs (1) | 2026-12-30T08:25:00.000Z",
    "[2026-12-30 08:21:49] [ERROR] [pony_speak_lib::llm_client] HTTP retry failed: os error 10053",
  ].join("\n"),
);

assert.equal(shortLogTarget("pony_speak_lib::llm_client"), "llm_client");
assert.equal(shortLogTarget("single_module"), "single_module");
assert.equal(shortLogTarget("  "), "");

console.log("formatDiagnostic tests OK");
