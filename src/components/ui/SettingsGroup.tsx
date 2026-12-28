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
    <section className="space-y-2">
      {title && (
        <div className="px-1">
          <h2 className="text-[11px] font-medium text-ink-3 uppercase tracking-[0.08em]">
            {title}
          </h2>
          {description && (
            <p className="text-xs text-ink-3 mt-0.5">{description}</p>
          )}
        </div>
      )}
      <div className="rounded-xl bg-surface border border-line divide-y divide-line overflow-visible">
        {children}
      </div>
    </section>
  );
};
