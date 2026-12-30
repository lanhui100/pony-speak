import assert from "node:assert/strict";
import { isPostProcessDegraded } from "./status";

// Requested post-processing with no polished output -> degraded
assert.equal(
  isPostProcessDegraded({
    transcription_text: "hello world",
    post_process_requested: true,
    post_processed_text: null,
  }),
  true,
);

// Requested post-processing with empty polished output -> degraded
assert.equal(
  isPostProcessDegraded({
    transcription_text: "hello world",
    post_process_requested: true,
    post_processed_text: "",
  }),
  true,
);

// Requested post-processing with whitespace-only polished output -> degraded
assert.equal(
  isPostProcessDegraded({
    transcription_text: "hello world",
    post_process_requested: true,
    post_processed_text: "   \n\t ",
  }),
  true,
);

// Requested post-processing and succeeded -> not degraded
assert.equal(
  isPostProcessDegraded({
    transcription_text: "hello world",
    post_process_requested: true,
    post_processed_text: "Hello, world.",
  }),
  false,
);

// Post-processing not requested -> not degraded
assert.equal(
  isPostProcessDegraded({
    transcription_text: "hello world",
    post_process_requested: false,
    post_processed_text: null,
  }),
  false,
);

// Blank raw transcription (skipped post-processing) -> not degraded
assert.equal(
  isPostProcessDegraded({
    transcription_text: "   ",
    post_process_requested: true,
    post_processed_text: null,
  }),
  false,
);

console.log("history status tests OK");
