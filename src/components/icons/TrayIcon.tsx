import React from "react";
import PonySpeakMark from "./PonySpeakMark";

type TrayIconState = "idle" | "recording" | "transcribing";

const TrayIcon = ({
  state,
  size = 18,
  className = "",
}: {
  state: TrayIconState;
  size?: number;
  className?: string;
}) => {
  return (
    <PonySpeakMark
      size={size}
      monochrome={state === "idle"}
      className={`${state === "recording" ? "text-[#C94A38]" : "text-current"} ${className}`}
    />
  );
};

export default TrayIcon;
