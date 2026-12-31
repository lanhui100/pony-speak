import React from "react";

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?:
    | "primary"
    | "primary-soft"
    | "secondary"
    | "outline"
    | "warning"
    | "danger"
    | "danger-ghost"
    | "ghost";
  size?: "sm" | "md" | "lg";
}

export const Button: React.FC<ButtonProps> = ({
  children,
  className = "",
  variant = "primary",
  size = "md",
  ...props
}) => {
  const baseClasses =
    "inline-flex items-center justify-center gap-1.5 font-medium leading-none rounded-xl focus:outline-none transition-colors duration-150 ease-[cubic-bezier(0.22,1,0.36,1)] active:opacity-85 disabled:opacity-45 disabled:cursor-not-allowed cursor-pointer";

  const variantClasses = {
    primary:
      "text-white bg-background-ui hover:bg-background-ui/90 focus-visible:ring-2 focus-visible:ring-background-ui/50",
    "primary-soft":
      "text-text bg-logo-primary/18 hover:bg-logo-primary/26 focus-visible:ring-1 focus-visible:ring-logo-primary/50",
    secondary:
      "text-text bg-surface-control hover:bg-surface-control-hover focus-visible:ring-1 focus-visible:ring-white/25",
    outline:
      "text-text bg-surface-control hover:bg-surface-control-hover focus-visible:ring-1 focus-visible:ring-white/30",
    warning:
      "text-text bg-surface-control hover:bg-warning-wash focus-visible:ring-1 focus-visible:ring-warning/50",
    danger:
      "text-white bg-error hover:bg-error/85 focus-visible:ring-1 focus-visible:ring-error/50",
    "danger-ghost":
      "text-error bg-transparent hover:bg-error-wash focus-visible:bg-error-wash",
    ghost:
      "text-current bg-transparent hover:bg-surface-control focus-visible:bg-surface-control-hover",
  };

  const sizeClasses = {
    sm: "h-7 px-2.5 text-xs",
    md: "h-9 px-3.5 text-[13px]",
    lg: "h-10 px-5 text-sm",
  };

  return (
    <button
      className={`${baseClasses} ${variantClasses[variant]} ${sizeClasses[size]} ${className}`}
      {...props}
    >
      {children}
    </button>
  );
};
