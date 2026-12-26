import React from "react";

import ModelSelector from "../model-selector";
import UpdateChecker from "../update-checker";
import NoticeChip from "./NoticeChip";
import TranscriptionStatus from "./TranscriptionStatus";
import { useUpdateStore } from "../../stores/updateStore";

interface FooterProps {
  onShowHistory: () => void;
}

const Footer: React.FC<FooterProps> = ({ onShowHistory }) => {
  const version = useUpdateStore((s) => s.currentVersion);

  return (
    <footer className="w-full bg-[#121216]/85 backdrop-blur-xl py-2.5">
      <div className="flex justify-between items-center text-xs px-5 text-ink-2">
        <div className="flex items-center gap-4">
          <ModelSelector />
          <TranscriptionStatus onShowHistory={onShowHistory} />
        </div>

        <div className="flex items-center gap-3">
          {/* Update Status */}
          <div className="flex items-center gap-1.5 text-ink-3">
            <UpdateChecker />
            {version && (
              <>
                <span>•</span>
                {/* eslint-disable-next-line i18next/no-literal-string */}
                <span className="font-mono">v{version}</span>
              </>
            )}
          </div>
          <NoticeChip />
        </div>
      </div>
    </footer>
  );
};

export default Footer;
