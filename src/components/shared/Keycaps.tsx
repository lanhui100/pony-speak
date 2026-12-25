import React from "react";
import {
  bindingKeys,
  isOnlyModifiers,
  keycapLabel,
  keycapLabels,
  type OSType,
} from "@/lib/utils/keyboard";

interface KeycapsProps {
  /** The binding to draw, e.g. "option+space". */
  binding: string;
  osType: OSType;
  /** sm: standalone; screen: Demo's drawn screen; line: inline in body text. */
  size?: "sm" | "screen" | "line";
  /** Draw every key as held down. */
  pressed?: boolean;
  /** A combination still being captured. */
  partial?: boolean;
  /** Subtle highlight on hover/focus of a parent `group/keycaps` control. */
  lift?: boolean;
  className?: string;
}

const SIZES = {
  sm: "h-[28px] min-w-[28px] px-[10px] rounded-[8px] text-[12.5px]",
  screen: "h-[22px] min-w-[22px] px-[7px] rounded-[6px] text-[11px]",
  line: "h-[24px] min-w-[24px] px-[8px] rounded-[7px] text-[12px]",
};

/** A shortcut binding drawn as minimal, flat dark tonal keycaps. */
export const Keycaps: React.FC<KeycapsProps> = ({
  binding,
  osType,
  size = "sm",
  pressed = false,
  partial = false,
  lift = false,
  className = "",
}) => {
  const labels = keycapLabels(binding, osType);
  const state = pressed
    ? "bg-logo-primary text-white scale-[0.97]"
    : partial
      ? "bg-logo-primary/20 text-text ring-1 ring-logo-primary/50"
      : `bg-surface-control text-text/95 shadow-[inset_0_1px_0_rgba(255,255,255,0.06)] ${
          lift
            ? "group-hover/keycaps:bg-surface-control-hover group-focus-visible/keycaps:bg-surface-control-hover"
            : ""
        }`;

  return (
    <span
      className={`inline-flex items-center gap-[5px] align-middle ${className}`}
      role="img"
      aria-label={keycapLabel(binding, osType)}
    >
      {labels.map((label, i) => (
        <span
          key={i}
          aria-hidden="true"
          className={`relative inline-flex items-center justify-center font-ui font-medium tracking-[0.01em] leading-none select-none transition-all duration-150 ease-[cubic-bezier(0.22,1,0.36,1)] ${SIZES[size]} ${state}`}
        >
          {label}
        </span>
      ))}
    </span>
  );
};

const SLOT_SIZES = {
  sm: "h-[28px] min-w-[88px] px-[10px] rounded-[8px] text-[12.5px]",
  line: "h-[24px] min-w-[64px] px-[8px] rounded-[7px] text-[12px]",
};

/** Placeholder key shown while a shortcut is being captured. */
export const KeySlot: React.FC<
  React.HTMLAttributes<HTMLSpanElement> & { size?: "sm" | "line" }
> = ({ size = "sm", className = "", children, ...rest }) => (
  <span
    aria-hidden={children ? undefined : true}
    {...rest}
    className={`inline-flex items-center justify-center whitespace-nowrap bg-surface-control ring-1 ring-white/15 font-ui font-medium leading-none text-ink-2 transition-colors duration-200 ${SLOT_SIZES[size]} ${className}`}
  >
    {children}
  </span>
);

/** The instruction while capturing: modifiers alone still need a key. */
export const captureHintKey = (partial: string) =>
  isOnlyModifiers(bindingKeys(partial))
    ? "onboarding.demo.addKey"
    : "onboarding.demo.pressKeys";

/** While capturing: the keys pressed so far, or an empty slot before any. */
export const CapturedKeys: React.FC<{
  partial: string;
  osType: OSType;
  size?: "sm" | "line";
  /** On the keys and the slot alike. */
  className?: string;
  keysClassName?: string;
  slotClassName?: string;
  /** Words in the empty slot, announced. */
  slotLabel?: string;
}> = ({
  partial,
  osType,
  size = "sm",
  className = "",
  keysClassName = "",
  slotClassName = "",
  slotLabel,
}) =>
  bindingKeys(partial).length ? (
    <Keycaps
      binding={partial}
      osType={osType}
      size={size}
      partial
      className={`${className} ${keysClassName}`}
    />
  ) : (
    <KeySlot
      size={size}
      role={slotLabel ? "status" : undefined}
      className={`${className} ${slotClassName}`}
    >
      {slotLabel}
    </KeySlot>
  );
