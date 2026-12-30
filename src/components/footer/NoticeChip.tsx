import React, { useEffect } from "react";
import { useTranslation } from "react-i18next";
import { NoticeBadgeIcon } from "@/components/icons/NoticeBadgeIcon";
import { useNoticeStore } from "@/stores/noticeStore";

/** Counts the active notices and opens the panel that lists them. */
const NoticeChip: React.FC = () => {
  const { t } = useTranslation();
  const backendNotices = useNoticeStore((s) => s.notices);
  const local = useNoticeStore((s) => s.local);
  const panelOpen = useNoticeStore((s) => s.panelOpen);
  const openPanel = useNoticeStore((s) => s.openPanel);
  const hide = useNoticeStore((s) => s.hide);
  const setFooterShown = useNoticeStore((s) => s.setFooterShown);

  useEffect(() => {
    setFooterShown(true);
    return () => setFooterShown(false);
  }, [setFooterShown]);

  const notices = [...backendNotices, ...local.filter((n) => n.kept)];
  if (notices.length === 0) return null;

  // Plain keys, not plural ones: languages with more plural forms than this
  // app's `_one`/`_other` would fall back to English for a count of 2.
  const errors = notices.filter((notice) => notice.level === "error").length;
  const warnings = notices.length - errors;
  const errorText = t(errors === 1 ? "notices.errorOne" : "notices.errorMany", {
    n: errors,
  });
  const warningText = t(
    warnings === 1 ? "notices.warningOne" : "notices.warningMany",
    { n: warnings },
  );
  const chipText =
    errors > 0 && warnings > 0
      ? t("notices.errorsAndWarnings", {
          errors: errorText,
          warnings: warningText,
        })
      : errors > 0
        ? errorText
        : warningText;

  const toneClasses =
    errors > 0
      ? "border-error/30 bg-error-wash text-error hover:bg-error/20 aria-expanded:bg-error/20"
      : "border-warning/30 bg-warning-wash text-warning hover:bg-warning/20 aria-expanded:bg-warning/20";

  return (
    <button
      type="button"
      data-notices
      aria-expanded={panelOpen}
      aria-controls="notice-panel"
      onClick={panelOpen ? hide : openPanel}
      className={`flex h-7 max-w-[220px] shrink-0 cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-md border px-2 text-[11px] font-medium transition-colors focus:outline-none focus-visible:ring-1 focus-visible:ring-logo-primary ${toneClasses}`}
    >
      <NoticeBadgeIcon className="h-3 w-3 shrink-0" />
      <span className="truncate">{chipText}</span>
    </button>
  );
};

export default NoticeChip;
