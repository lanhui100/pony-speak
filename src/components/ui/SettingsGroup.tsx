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
    <section className="space-y-2.5">
      {title && (
        <div className="space-y-0.5 pb-2 border-b border-line">
          <h2 className="text-[11px] font-medium text-ink-3 uppercase tracking-[0.09em]">
            {title}
          </h2>
          {description && <p className="text-xs text-ink-3">{description}</p>}
        </div>
      )}
      <div className="space-y-0.5 overflow-visible">{children}</div>
    </section>
  );
};
