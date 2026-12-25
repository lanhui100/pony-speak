import React from "react";

interface PonySpeakMarkProps extends React.SVGProps<SVGSVGElement> {
  width?: number | string;
  height?: number | string;
  size?: number | string;
  /** When true, renders all 8 bars in currentColor (for 16px monochrome system tray icons). */
  monochrome?: boolean;
}

/**
 * Pony Speak — "Acoustic Mane" (声波骏影)
 * 8 uniform parallel vertical acoustic bars carving a sculptural horse-head silhouette.
 * Only the 5th bar (forming the pointed ear) carries the restrained Leica crimson (#C94A38).
 */
export const PonySpeakMark: React.FC<PonySpeakMarkProps> = ({
  width,
  height,
  size = 24,
  monochrome = false,
  className = "",
  ...props
}) => {
  const w = width ?? size;
  const h = height ?? size;
  const earFill = monochrome ? "currentColor" : "#C94A38";

  return (
    <svg
      width={w}
      height={h}
      viewBox="0 0 100 100"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-label="Pony Speak"
      {...props}
    >
      {/* Bar 1 — outer arched mane */}
      <path d="M12 46 L18 37 L18 67 L12 58 Z" fill="currentColor" />
      {/* Bar 2 — upper-left mane arc */}
      <path d="M22.5 31.5 L28.5 25 L28.5 76 L22.5 71 Z" fill="currentColor" />
      {/* Bar 3 — neck crest */}
      <path d="M33 22 L39 18.5 L39 81.5 L33 78.5 Z" fill="currentColor" />
      {/* Bar 4 — full vertical neck core */}
      <path d="M43.5 17 L49.5 16 L49.5 84 L43.5 83.2 Z" fill="currentColor" />
      {/* Bar 5 — signature dimmed crimson pointed ear + lower throat */}
      <path d="M54 14 L60 7 L60 55 L54 52.5 Z" fill={earFill} />
      <path d="M54 67 L60 76 L60 84 L54 84 Z" fill="currentColor" />
      {/* Bar 6 — forehead slope */}
      <path d="M64.5 21.5 L70.5 26.5 L70.5 57 L64.5 55 Z" fill="currentColor" />
      {/* Bar 7 — bridge of nose & jawline */}
      <path d="M75 31.5 L81 37.5 L81 63 L75 59.5 Z" fill="currentColor" />
      {/* Bar 8 — chiseled muzzle */}
      <path d="M85.5 42.5 L91.5 49 L90.5 58.5 L85.5 61 Z" fill="currentColor" />
    </svg>
  );
};

export default PonySpeakMark;
