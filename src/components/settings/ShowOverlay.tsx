import React from "react";
import { useTranslation } from "react-i18next";
import { Dropdown } from "../ui/Dropdown";
import { SettingContainer } from "../ui/SettingContainer";
import { useSettings } from "../../hooks/useSettings";
import type { OverlayPosition, OverlayStyle } from "@/bindings";

interface ShowOverlayProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

const VALID_POSITIONS: ReadonlySet<OverlayPosition> = new Set([
  "top_left",
  "top",
  "top_right",
  "bottom_left",
  "bottom",
  "bottom_right",
]);

export const ShowOverlay: React.FC<ShowOverlayProps> = React.memo(
  ({ descriptionMode = "tooltip", grouped = false }) => {
    const { t } = useTranslation();
    const { getSetting, updateSetting, isUpdating } = useSettings();

    const styleOptions = [
      {
        value: "none",
        label: t("settings.advanced.overlay.style.options.none"),
      },
      {
        value: "minimal",
        label: t("settings.advanced.overlay.style.options.minimal"),
      },
      {
        value: "live",
        label: t("settings.advanced.overlay.style.options.live"),
      },
    ];

    const dockSlots: {
      row: "top" | "bottom";
      items: { value: OverlayPosition; label: string }[];
    }[] = [
      {
        row: "top",
        items: [
          {
            value: "top_left",
            label: t("settings.advanced.overlay.position.options.topLeft"),
          },
          {
            value: "top",
            label: t("settings.advanced.overlay.position.options.top"),
          },
          {
            value: "top_right",
            label: t("settings.advanced.overlay.position.options.topRight"),
          },
        ],
      },
      {
        row: "bottom",
        items: [
          {
            value: "bottom_left",
            label: t("settings.advanced.overlay.position.options.bottomLeft"),
          },
          {
            value: "bottom",
            label: t("settings.advanced.overlay.position.options.bottom"),
          },
          {
            value: "bottom_right",
            label: t("settings.advanced.overlay.position.options.bottomRight"),
          },
        ],
      },
    ];

    const selectedStyle = (getSetting("overlay_style") ||
      "live") as OverlayStyle;
    const rawPosition = getSetting("overlay_position") as
      | OverlayPosition
      | undefined;
    const selectedPosition: OverlayPosition =
      rawPosition && VALID_POSITIONS.has(rawPosition) ? rawPosition : "bottom";

    const currentLabel =
      dockSlots
        .flatMap((r) => r.items)
        .find((item) => item.value === selectedPosition)?.label ??
      t("settings.advanced.overlay.position.options.bottom");

    const disabled = isUpdating("overlay_position");

    return (
      <>
        <SettingContainer
          title={t("settings.advanced.overlay.style.title")}
          description={t("settings.advanced.overlay.style.description")}
          descriptionMode={descriptionMode}
          grouped={grouped}
        >
          <Dropdown
            options={styleOptions}
            selectedValue={selectedStyle}
            onSelect={(value) =>
              updateSetting("overlay_style", value as OverlayStyle)
            }
            disabled={isUpdating("overlay_style")}
          />
        </SettingContainer>

        {selectedStyle !== "none" && (
          <SettingContainer
            title={t("settings.advanced.overlay.position.title")}
            description={t("settings.advanced.overlay.position.description")}
            descriptionMode={descriptionMode}
            grouped={grouped}
          >
            <div className="flex items-center gap-3">
              <span className="text-xs text-ink-3">{currentLabel}</span>
              <div
                role="radiogroup"
                aria-label={t("settings.advanced.overlay.position.title")}
                className="w-[144px] h-[68px] rounded-lg bg-background border border-line-strong/80 p-2 flex flex-col justify-between shrink-0"
              >
                {dockSlots.map((group) => (
                  <div
                    key={group.row}
                    className="flex items-center justify-between gap-1.5"
                  >
                    {group.items.map((slot) => {
                      const active = selectedPosition === slot.value;
                      return (
                        <button
                          key={slot.value}
                          type="button"
                          role="radio"
                          aria-checked={active}
                          aria-label={slot.label}
                          title={slot.label}
                          disabled={disabled}
                          onClick={() =>
                            updateSetting("overlay_position", slot.value)
                          }
                          className={`h-2.5 w-8 rounded-full cursor-pointer transition-colors disabled:opacity-40 ${
                            active
                              ? "bg-logo-primary"
                              : "bg-white/[0.12] hover:bg-white/[0.26]"
                          }`}
                        />
                      );
                    })}
                  </div>
                ))}
              </div>
            </div>
          </SettingContainer>
        )}
      </>
    );
  },
);
