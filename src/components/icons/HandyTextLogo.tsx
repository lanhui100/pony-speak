import React from "react";
import PonySpeakWordmark from "./PonySpeakWordmark";

const HandyTextLogo = ({
  width,
  className,
}: {
  width?: number;
  className?: string;
}) => {
  return <PonySpeakWordmark width={width} className={className} />;
};

export default HandyTextLogo;
