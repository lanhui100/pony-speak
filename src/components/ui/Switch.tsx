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
        className={`relative inline-flex h-[22px] w-[42px] shrink-0 items-center rounded-full transition-all duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] peer-focus-visible:ring-2 peer-focus-visible:ring-logo-primary/50 peer-focus-visible:ring-offset-2 peer-focus-visible:ring-offset-background ${
          checked
            ? "bg-gradient-to-b from-[#c24a38] to-[#a93c2c] shadow-[inset_0_1px_1px_rgba(255,255,255,0.2),inset_0_-1px_2px_rgba(0,0,0,0.35),0_0_0_1px_rgba(201,74,56,0.35)]"
            : "bg-[#1a1a1a] shadow-[inset_0_1.5px_3px_rgba(0,0,0,0.75),inset_0_0_0_1px_rgba(255,255,255,0.08)] group-hover/switch:bg-[#222222]"
        }`}
      >
        <span
          className={`pointer-events-none block h-4 w-4 rounded-full transition-all duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] ${
            checked
              ? "translate-x-[23px] rtl:-translate-x-[23px] bg-gradient-to-b from-[#ffffff] to-[#e9e9e6] shadow-[0_1.5px_3.5px_rgba(0,0,0,0.5),inset_0_1px_0.5px_rgba(255,255,255,0.85)]"
              : "translate-x-[3px] rtl:-translate-x-[3px] bg-gradient-to-b from-[#828282] to-[#686868] shadow-[0_1px_2.5px_rgba(0,0,0,0.6),inset_0_1px_0.5px_rgba(255,255,255,0.22)] group-hover/switch:from-[#9c9c9c] group-hover/switch:to-[#7e7e7e]"
          }`}
        />
      </span>
    </label>
  );
};
