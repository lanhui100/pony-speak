import React from "react";

interface InputProps extends React.InputHTMLAttributes<HTMLInputElement> {
  variant?: "default" | "compact";
}

export const Input: React.FC<InputProps> = ({
  className = "",
  variant = "default",
  disabled,
  ...props
}) => {
  const baseClasses =
    "px-2.5 py-1.5 text-sm font-medium bg-surface-control text-text placeholder:text-ink-3 rounded-xl text-start transition-all duration-150";

  const interactiveClasses = disabled
    ? "opacity-50 cursor-not-allowed bg-surface-control"
    : "hover:bg-surface-control-hover focus:outline-none focus:bg-white/[0.1] focus:ring-1 focus:ring-white/25";

  const variantClasses = {
    default: "px-3 py-2",
    compact: "px-2.5 py-1.5",
  } as const;

  return (
    <input
      className={`${baseClasses} ${variantClasses[variant]} ${interactiveClasses} ${className}`}
      disabled={disabled}
      {...props}
    />
  );
};
