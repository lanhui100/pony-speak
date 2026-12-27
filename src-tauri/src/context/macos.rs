//! macOS L1 editor context collection via public Accessibility (`AXUIElement`)
//! and CoreGraphics (`CGWindowListCopyWindowInfo`) APIs.
//!
//! - Never links private `_AXUIElementGetWindow`.
//! - Always sets `AXUIElementSetMessagingTimeout(el, 0.2)` to prevent
//!   unresponsive target apps from hanging Mach IPC indefinitely.
//! - Skips immediately when `secure_input::is_enabled_now()` is true or
//!   focused element is `AXSecureTextField`.

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::Ordering;
use std::time::Instant;

use super::budget::{
    MAX_SELECTED_TEXT_CHARS, MAX_TEXT_AFTER_CURSOR_CHARS, MAX_TEXT_BEFORE_CURSOR_CHARS,
};
use super::sanitizer::{
    is_masked_password_value, sanitize_secret_text, truncate_chars_head, truncate_chars_tail,
    SanitizedText,
};
use super::worker::ContextRequest;
use super::{DesktopContextSnapshot, EditorContext};

type CFTypeRef = *const c_void;
type CFStringRef = *const c_void;
type CFArrayRef = *const c_void;
type CFDictionaryRef = *const c_void;
type CFNumberRef = *const c_void;
type AXUIElementRef = *const c_void;
type AXValueRef = *const c_void;
type AXError = i32;

const K_AX_ERROR_SUCCESS: AXError = 0;
const K_AX_VALUE_CF_RANGE_TYPE: u32 = 4;
const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
const K_CF_NUMBER_SINT32_TYPE: i32 = 3;
const K_CF_NUMBER_SINT64_TYPE: i32 = 4;
const K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY: u32 = 1 << 0;
const K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS: u32 = 1 << 4;

#[repr(C)]
#[derive(Default, Copy, Clone)]
struct CFRange {
    location: isize,
    length: isize,
}

#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    fn AXIsProcessTrusted() -> bool;
    fn AXUIElementCreateSystemWide() -> AXUIElementRef;
    fn AXUIElementSetMessagingTimeout(element: AXUIElementRef, timeout_in_seconds: f32) -> AXError;
    fn AXUIElementCopyAttributeValue(
        element: AXUIElementRef,
        attribute: CFStringRef,
        value: *mut CFTypeRef,
    ) -> AXError;
    fn AXValueGetValue(value: AXValueRef, value_type: u32, value_ptr: *mut c_void) -> bool;
}

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGWindowListCopyWindowInfo(option: u32, relative_to_window: u32) -> CFArrayRef;
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFRelease(cf: CFTypeRef);
    fn CFStringCreateWithCString(alloc: CFTypeRef, c_str: *const i8, encoding: u32) -> CFStringRef;
    fn CFStringGetLength(the_string: CFStringRef) -> isize;
    fn CFStringGetMaximumSizeForEncoding(length: isize, encoding: u32) -> isize;
    fn CFStringGetCString(
        the_string: CFStringRef,
        buffer: *mut i8,
        buffer_size: isize,
        encoding: u32,
    ) -> bool;
    fn CFArrayGetCount(the_array: CFArrayRef) -> isize;
    fn CFArrayGetValueAtIndex(the_array: CFArrayRef, idx: isize) -> CFTypeRef;
    fn CFDictionaryGetValue(the_dict: CFDictionaryRef, key: CFTypeRef) -> CFTypeRef;
    fn CFNumberGetValue(number: CFNumberRef, the_type: i32, value_ptr: *mut c_void) -> bool;
    fn CFGetTypeID(cf: CFTypeRef) -> usize;
    fn CFStringGetTypeID() -> usize;
    fn CFNumberGetTypeID() -> usize;
}

struct CfGuard(CFTypeRef);
impl Drop for CfGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { CFRelease(self.0) };
        }
    }
}

unsafe fn cf_string(s: &str) -> Option<CfGuard> {
    let cstr = std::ffi::CString::new(s).ok()?;
    let ptr = CFStringCreateWithCString(ptr::null(), cstr.as_ptr(), K_CF_STRING_ENCODING_UTF8);
    if ptr.is_null() {
        None
    } else {
        Some(CfGuard(ptr))
    }
}

unsafe fn cf_string_to_rust(cf: CFTypeRef) -> Option<String> {
    if cf.is_null() || CFGetTypeID(cf) != CFStringGetTypeID() {
        return None;
    }
    let len = CFStringGetLength(cf);
    let max_size = CFStringGetMaximumSizeForEncoding(len, K_CF_STRING_ENCODING_UTF8) + 1;
    if max_size <= 1 {
        return Some(String::new());
    }
    let mut buf = vec![0u8; max_size as usize];
    if CFStringGetCString(
        cf,
        buf.as_mut_ptr() as *mut i8,
        max_size,
        K_CF_STRING_ENCODING_UTF8,
    ) {
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8(buf[..end].to_vec()).ok()
    } else {
        None
    }
}

unsafe fn copy_ax_attr(el: AXUIElementRef, attr_name: &str) -> Option<CfGuard> {
    let key = cf_string(attr_name)?;
    let mut out: CFTypeRef = ptr::null();
    let err = AXUIElementCopyAttributeValue(el, key.0, &mut out);
    if err == K_AX_ERROR_SUCCESS && !out.is_null() {
        Some(CfGuard(out))
    } else {
        None
    }
}

/// Public API lookup of the frontmost normal window (`kCGWindowLayer == 0`)
/// belonging to `owner_pid`. Returns `(window_id, optional_window_title)`.
pub fn lookup_frontmost_window_by_pid(owner_pid: i32) -> (Option<isize>, Option<String>) {
    unsafe {
        let list = CGWindowListCopyWindowInfo(
            K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
            0,
        );
        if list.is_null() {
            return (None, None);
        }
        let _list_guard = CfGuard(list);

        let Some(k_pid) = cf_string("kCGWindowOwnerPID") else {
            return (None, None);
        };
        let Some(k_layer) = cf_string("kCGWindowLayer") else {
            return (None, None);
        };
        let Some(k_num) = cf_string("kCGWindowNumber") else {
            return (None, None);
        };
        let Some(k_name) = cf_string("kCGWindowName") else {
            return (None, None);
        };

        let count = CFArrayGetCount(list);
        for i in 0..count {
            let dict = CFArrayGetValueAtIndex(list, i);
            if dict.is_null() {
                continue;
            }
            if cf_number_i32(CFDictionaryGetValue(dict, k_pid.0)) != Some(owner_pid) {
                continue;
            }
            if cf_number_i32(CFDictionaryGetValue(dict, k_layer.0)) != Some(0) {
                continue;
            }
            let win_id = cf_number_i64(CFDictionaryGetValue(dict, k_num.0)).map(|v| v as isize);

            let name_ref = CFDictionaryGetValue(dict, k_name.0);
            let title = cf_string_to_rust(name_ref)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());

            return (win_id, title);
        }

        (None, None)
    }
}

unsafe fn cf_number_i32(cf: CFTypeRef) -> Option<i32> {
    if cf.is_null() || CFGetTypeID(cf) != CFNumberGetTypeID() {
        return None;
    }
    let mut val: i32 = 0;
    if CFNumberGetValue(
        cf,
        K_CF_NUMBER_SINT32_TYPE,
        &mut val as *mut _ as *mut c_void,
    ) {
        Some(val)
    } else {
        None
    }
}

unsafe fn cf_number_i64(cf: CFTypeRef) -> Option<i64> {
    if cf.is_null() || CFGetTypeID(cf) != CFNumberGetTypeID() {
        return None;
    }
    let mut val: i64 = 0;
    if CFNumberGetValue(
        cf,
        K_CF_NUMBER_SINT64_TYPE,
        &mut val as *mut _ as *mut c_void,
    ) {
        Some(val)
    } else {
        None
    }
}

/// Off-main-thread lookup of the frontmost standard (`kCGWindowLayer == 0`)
/// window's `(owner_pid, window_handle, window_title)` via public
/// `CGWindowListCopyWindowInfo`.
pub fn detect_frontmost_window_off_main() -> Option<(i32, isize, Option<String>)> {
    let my_pid = std::process::id() as i32;
    unsafe {
        let list = CGWindowListCopyWindowInfo(
            K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
            0,
        );
        if list.is_null() {
            return None;
        }
        let _list_guard = CfGuard(list);

        let k_pid = cf_string("kCGWindowOwnerPID")?;
        let k_layer = cf_string("kCGWindowLayer")?;
        let k_num = cf_string("kCGWindowNumber")?;
        let k_name = cf_string("kCGWindowName")?;

        let count = CFArrayGetCount(list);
        for i in 0..count {
            let dict = CFArrayGetValueAtIndex(list, i);
            if dict.is_null() {
                continue;
            }
            let Some(pid) = cf_number_i32(CFDictionaryGetValue(dict, k_pid.0)) else {
                continue;
            };
            if pid == my_pid {
                continue;
            }
            if cf_number_i32(CFDictionaryGetValue(dict, k_layer.0)) != Some(0) {
                continue;
            }
            let Some(win_num) = cf_number_i64(CFDictionaryGetValue(dict, k_num.0)) else {
                continue;
            };
            let title = cf_string_to_rust(CFDictionaryGetValue(dict, k_name.0))
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            return Some((pid, win_num as isize, title));
        }
        None
    }
}

/// Read only the focused AX window title (without touching AXValue or
/// AXSelectedText) so `should_skip_context` can abort before reading any editor
/// content on incognito/login/password/checkout windows.
fn collect_ax_focused_window_title() -> Option<String> {
    unsafe {
        if !AXIsProcessTrusted() {
            return None;
        }
        let system_wide = AXUIElementCreateSystemWide();
        if system_wide.is_null() {
            return None;
        }
        let _sys_guard = CfGuard(system_wide);
        AXUIElementSetMessagingTimeout(system_wide, AX_MESSAGING_TIMEOUT_SECS);

        let app_ref = copy_ax_attr(system_wide, "AXFocusedApplication")?;
        let _app_guard = CfGuard(app_ref);
        AXUIElementSetMessagingTimeout(app_ref, AX_MESSAGING_TIMEOUT_SECS);

        let win_ref = copy_ax_attr(app_ref, "AXFocusedWindow")?;
        let _win_guard = CfGuard(win_ref);
        AXUIElementSetMessagingTimeout(win_ref, AX_MESSAGING_TIMEOUT_SECS);

        let title_ref = copy_ax_attr(win_ref, "AXTitle")?;
        let _title_guard = CfGuard(title_ref);
        cf_string_to_rust(title_ref)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }
}

/// Collect L1 editor context and public-API window metadata on the resident
/// background worker thread.
pub fn collect_on_worker(req: &ContextRequest) -> Option<DesktopContextSnapshot> {
    if req.cancel.load(Ordering::Acquire) {
        return None;
    }

    // Immediate bail-out when macOS Secure Event Input is active.
    if crate::secure_input::is_enabled_now() {
        return None;
    }

    let mut window = req.window.clone();
    if let Some(pid) = req.owner_pid {
        let (win_id, cg_title) = lookup_frontmost_window_by_pid(pid);
        if window.window_handle.is_none() {
            window.window_handle = win_id;
        }
        if window.window_title.is_none() {
            window.window_title = cg_title;
        }
    }

    // Resolve AX window title BEFORE reading AXValue/AXSelectedText so
    // sensitive windows (Incognito/Private/Login/Password/Checkout) are skipped
    // prior to any editor text access even when Screen Recording is off.
    if window.window_title.is_none() && req.editor_enabled {
        window.window_title = collect_ax_focused_window_title();
    }

    if super::should_skip_context(&window, &req.excluded_apps) {
        return None;
    }

    let (ax_title, editor) = if req.editor_enabled {
        collect_ax_editor_and_title()
    } else {
        (None, None)
    };

    if window.window_title.is_none() {
        window.window_title = ax_title;
        if super::should_skip_context(&window, &req.excluded_apps) {
            return None;
        }
    }

    if editor.is_none() && window.window_handle.is_none() && window.window_title.is_none() {
        return None;
    }

    Some(DesktopContextSnapshot {
        captured_at: Instant::now(),
        window,
        conversation_hash: None,
        editor,
        screen_vocab: None,
        screenshot_jpeg_b64: None,
    })
}

fn collect_ax_editor_and_title() -> (Option<String>, Option<EditorContext>) {
    unsafe {
        if !AXIsProcessTrusted() {
            return (None, None);
        }

        let sys_wide = AXUIElementCreateSystemWide();
        if sys_wide.is_null() {
            return (None, None);
        }
        let _sys_guard = CfGuard(sys_wide);
        AXUIElementSetMessagingTimeout(sys_wide, 0.2);

        // Fallback focused window title via AXFocusedApplication -> AXFocusedWindow -> AXTitle.
        let ax_title = copy_ax_attr(sys_wide, "AXFocusedApplication").and_then(|app_el| {
            AXUIElementSetMessagingTimeout(app_el.0, 0.2);
            copy_ax_attr(app_el.0, "AXFocusedWindow").and_then(|win_el| {
                AXUIElementSetMessagingTimeout(win_el.0, 0.2);
                copy_ax_attr(win_el.0, "AXTitle")
                    .and_then(|t| cf_string_to_rust(t.0))
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
        });

        let Some(focused) = copy_ax_attr(sys_wide, "AXFocusedUIElement") else {
            return (ax_title, None);
        };
        AXUIElementSetMessagingTimeout(focused.0, 0.2);

        // Guard: skip secure password text fields.
        if let Some(role) = copy_ax_attr(focused.0, "AXRole").and_then(|v| cf_string_to_rust(v.0)) {
            if role == "AXSecureTextField" {
                return (ax_title, None);
            }
        }
        if let Some(subrole) =
            copy_ax_attr(focused.0, "AXSubrole").and_then(|v| cf_string_to_rust(v.0))
        {
            if subrole == "AXSecureTextField" {
                return (ax_title, None);
            }
        }

        let selected_raw = copy_ax_attr(focused.0, "AXSelectedText")
            .and_then(|v| cf_string_to_rust(v.0))
            .unwrap_or_default();
        if is_masked_password_value(&selected_raw) {
            return (ax_title, None);
        }

        let full_value = copy_ax_attr(focused.0, "AXValue")
            .and_then(|v| cf_string_to_rust(v.0))
            .unwrap_or_default();
        if is_masked_password_value(&full_value) {
            return (ax_title, None);
        }

        let range = copy_ax_attr(focused.0, "AXSelectedTextRange").and_then(|v| {
            let mut r = CFRange::default();
            if AXValueGetValue(
                v.0,
                K_AX_VALUE_CF_RANGE_TYPE,
                &mut r as *mut CFRange as *mut c_void,
            ) {
                Some(r)
            } else {
                None
            }
        });

        let (before_raw, after_raw) = if let Some(r) = range {
            slice_utf16_around_range(
                &full_value,
                r.location.max(0) as usize,
                r.length.max(0) as usize,
            )
        } else {
            (
                truncate_chars_tail(&full_value, MAX_TEXT_BEFORE_CURSOR_CHARS),
                String::new(),
            )
        };

        let before = match sanitize_secret_text(&before_raw) {
            SanitizedText::DropAll => return (ax_title, None),
            SanitizedText::Clean(s) => s,
        };
        let after = match sanitize_secret_text(&after_raw) {
            SanitizedText::DropAll => return (ax_title, None),
            SanitizedText::Clean(s) => s,
        };
        let selected = if !selected_raw.trim().is_empty() {
            match sanitize_secret_text(&selected_raw) {
                SanitizedText::DropAll => return (ax_title, None),
                SanitizedText::Clean(s) => {
                    let clipped = truncate_chars_head(&s, MAX_SELECTED_TEXT_CHARS);
                    (!clipped.trim().is_empty()).then_some(clipped)
                }
            }
        } else {
            None
        };

        if before.trim().is_empty() && after.trim().is_empty() && selected.is_none() {
            return (ax_title, None);
        }

        (
            ax_title,
            Some(EditorContext {
                text_before_cursor: truncate_chars_tail(&before, MAX_TEXT_BEFORE_CURSOR_CHARS),
                text_after_cursor: truncate_chars_head(&after, MAX_TEXT_AFTER_CURSOR_CHARS),
                selected_text: selected,
            }),
        )
    }
}

/// Convert UTF-16 `CFRange` offsets (used by Cocoa/AX) safely into Rust UTF-8
/// slices around the cursor.
fn slice_utf16_around_range(text: &str, loc_utf16: usize, len_utf16: usize) -> (String, String) {
    let mut utf16_pos = 0usize;
    let mut start_byte = text.len();
    let mut end_byte = text.len();
    let end_utf16 = loc_utf16.saturating_add(len_utf16);

    for (byte_idx, ch) in text.char_indices() {
        if utf16_pos >= loc_utf16 && start_byte == text.len() {
            start_byte = byte_idx;
        }
        if utf16_pos >= end_utf16 && end_byte == text.len() {
            end_byte = byte_idx;
            break;
        }
        utf16_pos += ch.len_utf16();
    }

    let before = truncate_chars_tail(&text[..start_byte], MAX_TEXT_BEFORE_CURSOR_CHARS);
    let after = truncate_chars_head(&text[end_byte..], MAX_TEXT_AFTER_CURSOR_CHARS);
    (before, after)
}
