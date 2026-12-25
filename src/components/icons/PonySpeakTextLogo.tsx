const PonySpeakTextLogo = ({
  width,
  height,
  className,
}: {
  width?: number;
  height?: number;
  className?: string;
}) => (
  <span
    className={`inline-block select-none font-display font-semibold leading-none tracking-tight whitespace-nowrap text-wordmark ${className ?? ""}`}
    style={{
      fontSize: `${Math.round((width ?? 120) * 0.17)}px`,
      lineHeight: height ? `${height}px` : undefined,
    }}
  >
    Pony Speak
  </span>
);

export default PonySpeakTextLogo;
