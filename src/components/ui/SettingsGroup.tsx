import React from "react";

interface SettingsGroupProps {
  title?: string;
  description?: string;
  children: React.ReactNode;
}

export const SettingsGroup: React.FC<SettingsGroupProps> = ({
  title,
  description,
  children,
}) => {
  return (
    <div className="space-y-2.5">
      {title && (
        <div className="px-3">
          <h2 className="text-[11px] font-semibold text-ink-3 uppercase tracking-[0.08em]">
            {title}
          </h2>
          {description && (
            <p className="text-xs text-ink-3 mt-1">{description}</p>
          )}
        </div>
      )}
      <div className="glass-surface rounded-2xl overflow-visible p-1.5 space-y-0.5">
        {children}
      </div>
    </div>
  );
};
