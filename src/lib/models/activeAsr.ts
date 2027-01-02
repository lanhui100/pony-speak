export const DEFAULT_REMOTE_ASR_MODEL = "qwen-audio-4-asr-streaming";

export interface RemoteAsrStateInput {
  remote_asr_enabled?: boolean | null;
  remote_asr_model?: string | null;
}

/**
 * Resolve the effective remote ASR model name, falling back to the default
 * model identifier when the configured value is empty or whitespace.
 */
export function resolveRemoteAsrModelName(
  remoteAsrModel?: string | null,
): string {
  const trimmed = remoteAsrModel?.trim();
  return trimmed ? trimmed : DEFAULT_REMOTE_ASR_MODEL;
}

/** Whether cloud/remote streaming ASR is currently the active speech backend. */
export function isRemoteAsrActive(
  settings?: RemoteAsrStateInput | null,
): boolean {
  return Boolean(settings?.remote_asr_enabled);
}

/**
 * Whether a specific local model should be shown as active/selected.
 * A local model is never active while remote ASR is enabled.
 */
export function isLocalModelActive(
  modelId: string,
  currentLocalModelId: string,
  remoteAsrEnabled: boolean,
): boolean {
  if (remoteAsrEnabled) return false;
  return Boolean(modelId) && modelId === currentLocalModelId;
}
