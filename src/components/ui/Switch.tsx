import React from "react";

interface SwitchProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
  /** Names the switch for assistive tech when no visible label points at it. */
  ariaLabel?: string;
  /** The id of a visible label that names the switch. */
  ariaLabelledBy?: string;
}

/** The on/off switch on its own; ToggleSwitch puts it in a settings row. */
export const Switch: React.FC<SwitchProps> = ({
  checked,
  onChange,
  disabled = false,
  ariaLabel,
  ariaLabelledBy,
}) => {
  return (
    <label
      className={`group/switch inline-flex items-center ${disabled ? "cursor-not-allowed opacity-45" : "cursor-pointer"}`}
    >
      <input
        type="checkbox"
        aria-label={ariaLabel}
        aria-labelledby={ariaLabelledBy}
        value=""
        className="sr-only peer"
        checked={checked}
        disabled={disabled}
        onChange={(e) => onChange(e.target.checked)}
      />
      <span
        aria-hidden="true"
        className={`relative inline-flex h-[18px] w-[32px] shrink-0 items-center rounded-full transition-all duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] peer-focus-visible:ring-2 peer-focus-visible:ring-logo-primary/50 peer-focus-visible:ring-offset-2 peer-focus-visible:ring-offset-background ${
          checked
            ? "bg-[#c94a38]"
            : "bg-[#222222] ring-1 ring-inset ring-white/[0.08] group-hover/switch:bg-[#2a2a2a]"
        }`}
      >
        <span
          className={`pointer-events-none block h-[14px] w-[14px] rounded-full transition-all duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] ${
            checked
              ? "translate-x-[16px] rtl:-translate-x-[16px] bg-[#f5f5f3]"
              : "translate-x-[2px] rtl:-translate-x-[2px] bg-[#858585] group-hover/switch:bg-[#9e9e9e]"
          }`}
        />
      </span>
    </label>
  );
};
