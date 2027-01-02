import React from "react";
import { useTranslation } from "react-i18next";
import type { ModelInfo } from "@/bindings";
import { isLocalModelActive } from "@/lib/models/activeAsr";
import {
  getTranslatedModelName,
  getTranslatedModelDescription,
} from "../../lib/utils/modelTranslation";

interface ModelDropdownProps {
  models: ModelInfo[];
  currentModelId: string;
  remoteAsrEnabled: boolean;
  remoteAsrModelName: string;
  // A file is transcribing: show the models, but don't let them be picked.
  locked?: boolean;
  onModelSelect: (modelId: string) => void;
  onRemoteAsrSelect: () => void;
}

const ModelDropdown: React.FC<ModelDropdownProps> = ({
  models,
  currentModelId,
  remoteAsrEnabled,
  remoteAsrModelName,
  locked = false,
  onModelSelect,
  onRemoteAsrSelect,
}) => {
  const { t } = useTranslation();
  const downloadedModels = models.filter((m) => m.is_downloaded);

  const handleModelClick = (modelId: string) => {
    if (locked) return;
    onModelSelect(modelId);
  };

  const handleRemoteClick = () => {
    if (locked) return;
    onRemoteAsrSelect();
  };

  return (
    <div className="glass-popover absolute bottom-full start-0 mb-2 w-72 max-h-[60vh] overflow-y-auto rounded-2xl p-1.5 z-50">
      {locked && (
        <div className="px-3 py-2 mb-1 text-xs text-ink-2 rounded-xl bg-white/[0.04]">
          {t("modelSelector.lockedWhileTranscribing")}
        </div>
      )}
      <div className="space-y-0.5">
        <div
          onClick={handleRemoteClick}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              handleRemoteClick();
            }
          }}
          tabIndex={locked ? -1 : 0}
          role="button"
          aria-disabled={locked}
          className={`w-full px-3 py-2 rounded-xl text-start transition-colors focus:outline-none ${
            locked
              ? "opacity-50 cursor-not-allowed"
              : "hover:bg-surface-control cursor-pointer"
          } ${remoteAsrEnabled ? "bg-white/[0.09]" : ""}`}
        >
          <div className="flex items-center justify-between gap-2">
            <div className="min-w-0">
              <div className="text-sm text-text font-medium flex items-center flex-wrap gap-1.5">
                <span className="truncate">{remoteAsrModelName}</span>
                <span className="text-[10px] font-medium text-moss uppercase shrink-0">
                  {t("modelSelector.cloud")}
                </span>
                <span className="text-[10px] font-medium text-ink-2 uppercase shrink-0">
                  {t("modelSelector.streaming")}
                </span>
              </div>
              <div className="text-xs text-ink-3 pe-4">
                {t("modelSelector.remoteAsrDescription")}
              </div>
            </div>
            {remoteAsrEnabled && (
              <span
                aria-hidden="true"
                className="w-1.5 h-1.5 rounded-full bg-logo-primary shrink-0"
              />
            )}
          </div>
        </div>

        {downloadedModels.length > 0 && (
          <div className="my-1 border-t border-line" />
        )}

        {downloadedModels.map((model) => {
          const isCurrent = isLocalModelActive(
            model.id,
            currentModelId,
            remoteAsrEnabled,
          );
          return (
            <div
              key={model.id}
              onClick={() => handleModelClick(model.id)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  handleModelClick(model.id);
                }
              }}
              tabIndex={locked ? -1 : 0}
              role="button"
              aria-disabled={locked}
              className={`w-full px-3 py-2 rounded-xl text-start transition-colors focus:outline-none ${
                locked
                  ? "opacity-50 cursor-not-allowed"
                  : "hover:bg-surface-control cursor-pointer"
              } ${isCurrent ? "bg-white/[0.09]" : ""}`}
            >
              <div className="flex items-center justify-between gap-2">
                <div>
                  <div className="text-sm text-text font-medium">
                    {getTranslatedModelName(model, t)}
                    {model.is_custom && (
                      <span className="ms-1.5 text-[10px] font-medium text-ink-3 uppercase">
                        {t("modelSelector.custom")}
                      </span>
                    )}
                    {model.supports_streaming && (
                      <span className="ms-1.5 text-[10px] font-medium text-ink-2 uppercase">
                        {t("modelSelector.streaming")}
                      </span>
                    )}
                  </div>
                  <div className="text-xs text-ink-3 pe-4">
                    {getTranslatedModelDescription(model, t)}
                  </div>
                </div>
                {isCurrent && (
                  <span
                    aria-hidden="true"
                    className="w-1.5 h-1.5 rounded-full bg-logo-primary shrink-0"
                  />
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};

export default ModelDropdown;
