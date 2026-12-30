import type { HistoryEntry } from "@/bindings";

/**
 * Returns true when LLM post-processing was requested for a non-empty
 * transcription but did not produce polished output (timed out, errored,
 * or returned blank text), so the entry fell back to raw ASR text.
 */
export function isPostProcessDegraded(
  entry: Pick<
    HistoryEntry,
    "transcription_text" | "post_process_requested" | "post_processed_text"
  >,
): boolean {
  return (
    entry.post_process_requested &&
    !entry.post_processed_text?.trim() &&
    entry.transcription_text.trim().length > 0
  );
}
