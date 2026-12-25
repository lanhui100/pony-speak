import React from "react";
import PonySpeakMark from "./PonySpeakMark";

interface PonySpeakWordmarkProps {
  width?: number;
  height?: number;
  className?: string;
}

export const PonySpeakWordmark: React.FC<PonySpeakWordmarkProps> = ({
  width = 140,
  height,
  className = "",
}) => {
  const iconSize = height ?? Math.max(24, Math.round(width * 0.22));
  return (
    <div
      className={`inline-flex items-center gap-2.5 select-none text-text ${className}`}
      style={height ? undefined : { minWidth: width }}
    >
      <PonySpeakMark size={iconSize} className="shrink-0" />
      <span className="text-[15px] font-semibold tracking-[-0.015em] text-text whitespace-nowrap">
        Pony Speak
      </span>
    </div>
  );
};

export default PonySpeakWordmark;
