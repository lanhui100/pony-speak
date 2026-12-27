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
    <section className="space-y-1.5">
      {title && (
        <div className="px-0.5">
          <h2 className="text-[11px] font-medium text-ink-3 uppercase tracking-[0.07em]">
            {title}
          </h2>
          {description && (
            <p className="text-xs text-ink-3 mt-0.5">{description}</p>
          )}
        </div>
      )}
      <div className="border-t border-b border-line divide-y divide-line overflow-visible">
        {children}
      </div>
    </section>
  );
};
