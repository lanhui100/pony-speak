import React from "react";
import PonySpeakMark from "./PonySpeakMark";

const AppMascot: React.FC<{ className?: string }> = ({ className = "" }) => (
  <PonySpeakMark size={88} className={`text-text ${className}`} />
);

export default AppMascot;
