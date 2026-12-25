import React from "react";
import PonySpeakMark from "./PonySpeakMark";

const HandyHand = ({
  width,
  height,
  size,
  className,
  ...props
}: {
  width?: number | string;
  height?: number | string;
  size?: number | string;
  className?: string;
  [key: string]: unknown;
}) => {
  return (
    <PonySpeakMark
      width={width}
      height={height}
      size={size ?? 20}
      className={className}
      {...(props as React.SVGProps<SVGSVGElement>)}
    />
  );
};

export default HandyHand;
