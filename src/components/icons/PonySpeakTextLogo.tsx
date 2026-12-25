import React from "react";
import PonySpeakWordmark from "./PonySpeakWordmark";

const PonySpeakTextLogo: React.FC<{
  width?: number;
  height?: number;
  className?: string;
}> = ({ width, height, className }) => (
  <PonySpeakWordmark width={width} height={height} className={className} />
);

export default PonySpeakTextLogo;
