import React from "react";
import PonySpeakMark from "./PonySpeakMark";

const AppMark: React.FC<{
  width?: number | string;
  height?: number | string;
  className?: string;
}> = ({ width, height, className = "" }) => (
  <PonySpeakMark
    width={width ?? 24}
    height={height ?? 24}
    className={`text-text ${className}`}
  />
);

export default AppMark;
