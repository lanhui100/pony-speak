import React from "react";

interface TextareaProps
  extends React.TextareaHTMLAttributes<HTMLTextAreaElement> {
  variant?: "default" | "compact";
}

export const Textarea: React.FC<TextareaProps> = ({
  className = "",
  variant = "default",
  ...props
}) => {
  const baseClasses =
    "px-3 py-2 text-[13px] font-medium bg-surface-control shadow-[inset_0_1px_1px_rgba(0,0,0,0.35)] text-text placeholder:text-ink-3 rounded-xl text-start transition-all duration-150 hover:bg-surface-control-hover focus:outline-none focus:bg-white/[0.1] focus:ring-1 focus:ring-white/20 resize-y";

  const variantClasses = {
    default: "px-3 py-2 min-h-[100px]",
    compact: "px-2.5 py-1.5 min-h-[80px]",
  };

  return (
    <textarea
      className={`${baseClasses} ${variantClasses[variant]} ${className}`}
      {...props}
    />
  );
};
