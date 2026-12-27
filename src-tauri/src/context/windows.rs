//! Windows L1 editor context collection running on the resident MTA COM
//! worker thread (`IUIAutomation`).

use std::sync::atomic::Ordering;
use std::time::Instant;

use windows::core::Interface;
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
};
use windows::Win32::UI::Accessibility::{
    CUIAutomation, CUIAutomation8, IUIAutomation, IUIAutomation2, IUIAutomationTextPattern,
    IUIAutomationValuePattern, TextPatternRangeEndpoint_End, TextPatternRangeEndpoint_Start,
    TextUnit_Character, UIA_TextPatternId, UIA_ValuePatternId,
};

const UIA_TIMEOUT_MS: u32 = 200;

unsafe fn create_bounded_uia() -> Option<IUIAutomation> {
    if let Ok(uia2) =
        CoCreateInstance::<_, IUIAutomation2>(&CUIAutomation8, None, CLSCTX_INPROC_SERVER)
    {
        let _ = uia2.SetConnectionTimeout(UIA_TIMEOUT_MS);
        let _ = uia2.SetTransactionTimeout(UIA_TIMEOUT_MS);
        if let Ok(uia) = uia2.cast::<IUIAutomation>() {
            return Some(uia);
        }
    }
    CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok()
}

use super::budget::{
    MAX_SELECTED_TEXT_CHARS, MAX_TEXT_AFTER_CURSOR_CHARS, MAX_TEXT_BEFORE_CURSOR_CHARS,
};
use super::sanitizer::{
    is_masked_password_value, sanitize_secret_text, truncate_chars_head, truncate_chars_tail,
    SanitizedText,
};
use super::worker::ContextRequest;
use super::{DesktopContextSnapshot, EditorContext};

/// Per-thread COM & UIAutomation state owned exclusively by the resident
/// context worker thread.
pub struct WindowsWorkerState {
    com_initialized: bool,
    automation: Option<IUIAutomation>,
}

impl WindowsWorkerState {
    pub fn init() -> Self {
        unsafe {
            let hr = CoInitializeEx(None, COINIT_MULTITHREADED);
            let com_initialized = hr.is_ok();
            let automation = if com_initialized {
                create_bounded_uia()
            } else {
                None
            };
            Self {
                com_initialized,
                automation,
            }
        }
    }

    fn automation(&mut self) -> Option<&IUIAutomation> {
        if self.automation.is_none() && self.com_initialized {
            self.automation = unsafe { create_bounded_uia() };
        }
        self.automation.as_ref()
    }
}

impl Drop for WindowsWorkerState {
    fn drop(&mut self) {
        self.automation = None;
        if self.com_initialized {
            unsafe {
                CoUninitialize();
            }
        }
    }
}

/// Collect L1 editor context on the resident MTA worker thread.
pub fn collect_on_worker(
    state: &mut WindowsWorkerState,
    req: &ContextRequest,
) -> Option<DesktopContextSnapshot> {
    if req.cancel.load(Ordering::Acquire) {
        return None;
    }

    let editor = if req.editor_enabled {
        collect_editor_l1(state)
    } else {
        None
    };

    if editor.is_none() {
        return None;
    }

    Some(DesktopContextSnapshot {
        captured_at: Instant::now(),
        window: req.window.clone(),
        conversation_hash: None,
        editor,
        screen_vocab: None,
        screenshot_jpeg_b64: None,
    })
}

fn collect_editor_l1(state: &mut WindowsWorkerState) -> Option<EditorContext> {
    let automation = state.automation()?;
    unsafe {
        let element = automation.GetFocusedElement().ok()?;

        // Guard 1: explicit UIA password control flag (fail closed on COM error).
        match element.CurrentIsPassword() {
            Ok(b) if !b.as_bool() => {}
            _ => return None,
        }

        // Guard 2: read-only ValuePattern check (fail closed on COM error).
        let value_pattern = element
            .GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
            .ok();
        if let Some(ref vp) = value_pattern {
            match vp.CurrentIsReadOnly() {
                Ok(b) if !b.as_bool() => {}
                _ => return None,
            }
        }

        // Preferred path: TextPattern gives exact caret/selection boundaries.
        if let Ok(text_pattern) =
            element.GetCurrentPatternAs::<IUIAutomationTextPattern>(UIA_TextPatternId)
        {
            if let Some(ctx) = extract_from_text_pattern(&text_pattern) {
                return sanitize_editor_context(ctx);
            }
        }

        // Fallback path: ValuePattern for single-line / simple edit controls.
        if let Some(vp) = value_pattern {
            if let Ok(val) = vp.CurrentValue() {
                let raw = val.to_string();
                if is_masked_password_value(&raw) {
                    return None;
                }
                let before = truncate_chars_tail(&raw, MAX_TEXT_BEFORE_CURSOR_CHARS);
                if !before.trim().is_empty() {
                    return sanitize_editor_context(EditorContext {
                        text_before_cursor: before,
                        text_after_cursor: String::new(),
                        selected_text: None,
                    });
                }
            }
        }

        None
    }
}

unsafe fn extract_from_text_pattern(
    text_pattern: &IUIAutomationTextPattern,
) -> Option<EditorContext> {
    let selections = text_pattern.GetSelection().ok()?;
    let length = selections.Length().ok()?;
    if length <= 0 {
        return None;
    }
    let selection = selections.GetElement(0).ok()?;

    let selected_raw = selection
        .GetText(MAX_SELECTED_TEXT_CHARS as i32)
        .ok()
        .map(|s| s.to_string())
        .unwrap_or_default();
    if is_masked_password_value(&selected_raw) {
        return None;
    }
    let selected_text = (!selected_raw.trim().is_empty())
        .then(|| truncate_chars_head(&selected_raw, MAX_SELECTED_TEXT_CHARS));

    // Before cursor: clone selection, collapse end to start, move start back 150 chars.
    let before_text = if let Ok(before_range) = selection.Clone() {
        let _ = before_range.MoveEndpointByRange(
            TextPatternRangeEndpoint_End,
            &selection,
            TextPatternRangeEndpoint_Start,
        );
        let _ = before_range.MoveEndpointByUnit(
            TextPatternRangeEndpoint_Start,
            TextUnit_Character,
            -(MAX_TEXT_BEFORE_CURSOR_CHARS as i32),
        );
        before_range
            .GetText(MAX_TEXT_BEFORE_CURSOR_CHARS as i32)
            .ok()
            .map(|s| s.to_string())
            .unwrap_or_default()
    } else {
        String::new()
    };

    if is_masked_password_value(&before_text) {
        return None;
    }

    // After cursor: clone selection, collapse start to end, move end forward 40 chars.
    let after_text = if let Ok(after_range) = selection.Clone() {
        let _ = after_range.MoveEndpointByRange(
            TextPatternRangeEndpoint_Start,
            &selection,
            TextPatternRangeEndpoint_End,
        );
        let _ = after_range.MoveEndpointByUnit(
            TextPatternRangeEndpoint_End,
            TextUnit_Character,
            MAX_TEXT_AFTER_CURSOR_CHARS as i32,
        );
        after_range
            .GetText(MAX_TEXT_AFTER_CURSOR_CHARS as i32)
            .ok()
            .map(|s| s.to_string())
            .unwrap_or_default()
    } else {
        String::new()
    };

    if before_text.trim().is_empty() && after_text.trim().is_empty() && selected_text.is_none() {
        return None;
    }

    Some(EditorContext {
        text_before_cursor: truncate_chars_tail(&before_text, MAX_TEXT_BEFORE_CURSOR_CHARS),
        text_after_cursor: truncate_chars_head(&after_text, MAX_TEXT_AFTER_CURSOR_CHARS),
        selected_text,
    })
}

fn sanitize_editor_context(ctx: EditorContext) -> Option<EditorContext> {
    let before = match sanitize_secret_text(&ctx.text_before_cursor) {
        SanitizedText::DropAll => return None,
        SanitizedText::Clean(s) => s,
    };
    let after = match sanitize_secret_text(&ctx.text_after_cursor) {
        SanitizedText::DropAll => return None,
        SanitizedText::Clean(s) => s,
    };
    let selected = match ctx.selected_text {
        Some(sel) => match sanitize_secret_text(&sel) {
            SanitizedText::DropAll => return None,
            SanitizedText::Clean(s) => (!s.trim().is_empty()).then_some(s),
        },
        None => None,
    };

    if before.trim().is_empty() && after.trim().is_empty() && selected.is_none() {
        return None;
    }

    Some(EditorContext {
        text_before_cursor: before,
        text_after_cursor: after,
        selected_text: selected,
    })
}
