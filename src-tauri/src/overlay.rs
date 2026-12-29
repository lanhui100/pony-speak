use crate::input;
use crate::notices::Notice;
use crate::settings;
use crate::settings::{OverlayPosition, OverlayStyle};
use serde::Deserialize;
#[cfg(target_os = "windows")]
use std::sync::atomic::AtomicU8;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter, Listener, Manager, PhysicalPosition, PhysicalSize};

#[cfg(not(target_os = "macos"))]
use log::debug;

#[cfg(not(target_os = "macos"))]
use tauri::WebviewWindowBuilder;

#[cfg(target_os = "macos")]
use tauri::{
    window::{Effect, EffectState, EffectsBuilder},
    WebviewUrl,
};

#[cfg(target_os = "macos")]
use tauri_nspanel::{tauri_panel, CollectionBehavior, PanelBuilder, PanelLevel, StyleMask};

#[cfg(target_os = "linux")]
use crate::utils;

#[cfg(target_os = "linux")]
use gtk_layer_shell::{Edge, KeyboardMode, Layer, LayerShell};

#[cfg(target_os = "macos")]
tauri_panel! {
    panel!(RecordingOverlayPanel {
        config: {
            can_become_key_window: false,
            is_floating_panel: true
        }
    })
}

#[cfg(target_os = "macos")]
tauri_panel! {
    panel!(RecordingPreviewPanel {
        config: {
            can_become_key_window: false,
            is_floating_panel: true
        }
    })
}

pub const CAPSULE_WINDOW_LABEL: &str = "recording_overlay";
pub const PREVIEW_WINDOW_LABEL: &str = "recording_preview";

// Tight-fit native overlay window sizes (logical points).
//
// The overlay is split into two independent native frosted-glass windows:
//   1. `recording_overlay` (capsule): sized tightly to the exact circle/pill
//      shape (zero transparent shadow padding → zero clipped bottom shadow line)
//      and always directly draggable without stealing focus.
//   2. `recording_preview` (detached live-preview bubble): permanently 100%
//      click-through, sized tightly to the live text bubble, positioned 8px
//      above/below the capsule with native OS frosted glass and rounded corners.
//
// On Windows these logical dimensions are multiplied by `scale * text_scale`
// (see `windows_text_scale_factor`), which WebView2 applies as a document zoom.
const CAPSULE_PILL_WIDTH: f64 = 128.0;
const CAPSULE_PILL_HEIGHT: f64 = 26.0;
const CAPSULE_DEACT_SIZE: f64 = 34.0;
const CAPSULE_NOTICE_DEFAULT_WIDTH: f64 = 196.0;
const CAPSULE_NOTICE_MIN_WIDTH: f64 = 128.0;
const CAPSULE_NOTICE_MAX_WIDTH: f64 = 252.0;

/// Symmetric transparent outer padding (logical px on each side) added to the
/// Windows capsule HWND so CSS `border-radius: 9999px` arcs and ambient shadow
/// render with full anti-aliasing and zero edge clipping at any DPI scale.
#[cfg(any(test, target_os = "windows"))]
#[allow(dead_code)]
const WINDOWS_CAPSULE_OUTER_PAD: f64 = 14.0;

const PREVIEW_MIN_WIDTH: f64 = 72.0;
const PREVIEW_MAX_WIDTH: f64 = 480.0;
const PREVIEW_MIN_HEIGHT: f64 = 38.0;
const PREVIEW_MAX_HEIGHT: f64 = 156.0;
const PREVIEW_GAP: f64 = 8.0;
const PREVIEW_MONITOR_MARGIN: f64 = 8.0;
#[cfg(target_os = "windows")]
const PREVIEW_CORNER_RADIUS_LOGICAL: f64 = 10.0;
#[cfg(target_os = "macos")]
const PREVIEW_CORNER_RADIUS_MACOS: f64 = 12.0;

const NOTICE_STATE: &str = "notice";
const LIVE_NOTICE_STATE: &str = "live_notice";
const DEACTIVATED_STATE: &str = "deactivated";
const FOCUS_COPIED_STATE: &str = "focus_copied";

/// How long a notice holds before the overlay fades it.
const NOTICE_HOLD: Duration = Duration::from_secs(4);

/// How long the focus-changed clipboard badge holds before hiding or returning
/// to Hands-Free deactivated state.
const FOCUS_COPIED_HOLD: Duration = Duration::from_secs(3);

/// Suppress asynchronous `WindowEvent::Moved` echoes for this window after a
/// programmatic move/resize so OS move notifications are never misclassified as
/// a user drag.
const PROGRAMMATIC_MOVE_GRACE_MS: u64 = 180;

fn is_live_state(state: &str) -> bool {
    state == "streaming" || state == LIVE_NOTICE_STATE
}

fn is_wide_capsule_state(state: &str) -> bool {
    state == NOTICE_STATE || state == LIVE_NOTICE_STATE || state == FOCUS_COPIED_STATE
}

/// The notice form that matches the session it replaces.
fn notice_state(session_is_live: bool) -> &'static str {
    if session_is_live {
        LIVE_NOTICE_STATE
    } else {
        NOTICE_STATE
    }
}

/// Tight-fit capsule logical `(width, height)` for a given overlay state.
fn capsule_dimensions(state: &str, measured_wide_width: Option<f64>) -> (f64, f64) {
    if state == DEACTIVATED_STATE {
        (CAPSULE_DEACT_SIZE, CAPSULE_DEACT_SIZE)
    } else if is_wide_capsule_state(state) {
        let width = measured_wide_width
            .unwrap_or(CAPSULE_NOTICE_DEFAULT_WIDTH)
            .clamp(CAPSULE_NOTICE_MIN_WIDTH, CAPSULE_NOTICE_MAX_WIDTH);
        (width, CAPSULE_PILL_HEIGHT)
    } else {
        (CAPSULE_PILL_WIDTH, CAPSULE_PILL_HEIGHT)
    }
}

static LAST_MIC_LEVEL_EMIT: AtomicU64 = AtomicU64::new(0);
const EMIT_THROTTLE_MS: u64 = 33; // ~30 FPS

// Screen-edge dock offsets (logical px). Because the capsule window is now
// tight-fit with zero transparent stage padding (previously 14px), these
// offsets include that 14px so the capsule sits in the exact same screen spot.
#[cfg(target_os = "macos")]
const OVERLAY_TOP_OFFSET: f64 = 52.0;
#[cfg(any(target_os = "windows", target_os = "linux"))]
const OVERLAY_TOP_OFFSET: f64 = 18.0;

#[cfg(target_os = "macos")]
const OVERLAY_BOTTOM_OFFSET: f64 = 22.0;
#[cfg(any(target_os = "windows", target_os = "linux"))]
const OVERLAY_BOTTOM_OFFSET: f64 = 48.0;

/// Horizontal inset from the left/right monitor edge for corner dock presets
/// (`top_left`, `top_right`, `bottom_left`, `bottom_right`).
const OVERLAY_SIDE_OFFSET: f64 = 30.0;

#[derive(Debug, Clone, Copy, PartialEq)]
struct CapsuleBounds {
    /// Window origin in platform coordinate space (physical px on Windows, logical pt elsewhere).
    x: f64,
    y: f64,
    width: f64,
    height: f64,
    /// Multiplier from CSS logical px to window coordinate space (scale * text_scale on Windows, 1.0 elsewhere).
    content_scale: f64,
    /// Monitor bounds in the same coordinate space.
    monitor_x: f64,
    monitor_y: f64,
    monitor_width: f64,
    monitor_height: f64,
    monitor_scale: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct CustomCapsuleAnchor {
    /// Horizontal center of the user-dragged capsule (physical px on Windows, logical pt elsewhere).
    center_x: f64,
    /// Vertical center of the user-dragged capsule so `34x34 <-> 112x26`
    /// morphs symmetrically in place around the dragged spot.
    center_y: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct PreviewLayoutState {
    visible: bool,
    logical_width: f64,
    logical_height: f64,
}

#[derive(Debug, Deserialize)]
struct PreviewLayoutPayload {
    visible: bool,
    width: f64,
    height: f64,
}

#[derive(Debug, Deserialize)]
struct CapsuleWidthPayload {
    width: f64,
}

/// Custom user-dragged capsule center. Cleared when the user explicitly selects
/// a 6-grid dock preset in settings.
static CUSTOM_OVERLAY_ANCHOR: Mutex<Option<CustomCapsuleAnchor>> = Mutex::new(None);

/// Latest placed bounds of the capsule window, used to anchor the detached
/// preview bubble cleanly above/below it.
static CURRENT_CAPSULE_BOUNDS: Mutex<Option<CapsuleBounds>> = Mutex::new(None);

/// Latest desired state/size of the detached preview window.
static PREVIEW_LAYOUT: Mutex<PreviewLayoutState> = Mutex::new(PreviewLayoutState {
    visible: false,
    logical_width: 0.0,
    logical_height: 0.0,
});

/// Latest logical overlay state currently displayed in the capsule window.
static CURRENT_OVERLAY_STATE: Mutex<String> = Mutex::new(String::new());

/// Latest frontend-measured logical width for wide notice / focus_copied pills.
static MEASURED_WIDE_CAPSULE_WIDTH: Mutex<Option<f64>> = Mutex::new(None);

/// True while backend code is programmatically resizing/moving the capsule.
static PROGRAMMATIC_OVERLAY_MOVE: AtomicBool = AtomicBool::new(false);

/// Epoch ms until which `WindowEvent::Moved` echoes are ignored.
static PROGRAMMATIC_MOVE_GRACE_UNTIL_MS: AtomicU64 = AtomicU64::new(0);

/// Last physical `(x, y)` set programmatically on the capsule.
static LAST_PROGRAMMATIC_POS: Mutex<Option<(i32, i32)>> = Mutex::new(None);

/// Whether the capsule overlay window is currently visible on screen.
static OVERLAY_VISIBLE: AtomicBool = AtomicBool::new(false);

/// Ensures frontend layout event listeners are registered once.
static OVERLAY_LISTENERS_REGISTERED: AtomicBool = AtomicBool::new(false);

#[cfg(target_os = "windows")]
static LAST_PREVIEW_RGN_SIZE: Mutex<Option<(i32, i32)>> = Mutex::new(None);

#[cfg(target_os = "windows")]
const WINDOWS_OVERLAY_MODE_COMPACT: u8 = 0;
#[cfg(target_os = "windows")]
const WINDOWS_OVERLAY_MODE_DEACTIVATED: u8 = 1;
#[cfg(target_os = "windows")]
const WINDOWS_OVERLAY_MODE_WIDE: u8 = 2;

#[cfg(target_os = "windows")]
static WINDOWS_OVERLAY_MODE: AtomicU8 = AtomicU8::new(WINDOWS_OVERLAY_MODE_COMPACT);

fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

struct ProgrammaticMoveGuard;

impl ProgrammaticMoveGuard {
    fn new() -> Self {
        PROGRAMMATIC_OVERLAY_MOVE.store(true, Ordering::SeqCst);
        PROGRAMMATIC_MOVE_GRACE_UNTIL_MS.store(
            now_millis().saturating_add(PROGRAMMATIC_MOVE_GRACE_MS),
            Ordering::SeqCst,
        );
        Self
    }
}

impl Drop for ProgrammaticMoveGuard {
    fn drop(&mut self) {
        PROGRAMMATIC_MOVE_GRACE_UNTIL_MS.store(
            now_millis().saturating_add(PROGRAMMATIC_MOVE_GRACE_MS),
            Ordering::SeqCst,
        );
        PROGRAMMATIC_OVERLAY_MOVE.store(false, Ordering::SeqCst);
    }
}

fn custom_anchor_from_bounds(x: f64, y: f64, width: f64, height: f64) -> CustomCapsuleAnchor {
    CustomCapsuleAnchor {
        center_x: x + width / 2.0,
        center_y: y + height / 2.0,
    }
}

fn bounds_from_custom_anchor(
    anchor: CustomCapsuleAnchor,
    width: f64,
    height: f64,
    monitor_x: f64,
    monitor_y: f64,
    monitor_width: f64,
    monitor_height: f64,
) -> (f64, f64) {
    let raw_x = anchor.center_x - width / 2.0;
    let raw_y = anchor.center_y - height / 2.0;
    let max_x = monitor_x + (monitor_width - width).max(0.0);
    let max_y = monitor_y + (monitor_height - height).max(0.0);
    (raw_x.clamp(monitor_x, max_x), raw_y.clamp(monitor_y, max_y))
}

/// Computes horizontal origin `x` for the 6-grid dock presets inside a monitor.
fn docked_x(
    monitor_x: f64,
    monitor_width: f64,
    width: f64,
    side_offset: f64,
    position: OverlayPosition,
) -> f64 {
    if position.is_left() {
        monitor_x + side_offset
    } else if position.is_right() {
        monitor_x + monitor_width - width - side_offset
    } else {
        monitor_x + (monitor_width - width) / 2.0
    }
}

/// Computes `(x, y)` for the detached preview window relative to the capsule's
/// current bounds, keeping a clean `PREVIEW_GAP` between them, flipping above
/// or below automatically if the capsule is dragged close to a monitor edge,
/// and clamping horizontally within the monitor.
fn compute_preview_position(
    capsule: CapsuleBounds,
    preview_width: f64,
    preview_height: f64,
    overlay_position: OverlayPosition,
    is_custom_dragged: bool,
) -> (f64, f64) {
    let gap = PREVIEW_GAP * capsule.content_scale;
    let margin = PREVIEW_MONITOR_MARGIN * capsule.monitor_scale;

    let raw_x =
        if is_custom_dragged || (!overlay_position.is_left() && !overlay_position.is_right()) {
            capsule.x + (capsule.width - preview_width) / 2.0
        } else if overlay_position.is_left() {
            capsule.x
        } else {
            capsule.x + capsule.width - preview_width
        };

    let min_x = capsule.monitor_x + margin;
    let max_x = (capsule.monitor_x + capsule.monitor_width - preview_width - margin).max(min_x);
    let x = raw_x.clamp(min_x, max_x);

    let above_y = capsule.y - gap - preview_height;
    let below_y = capsule.y + capsule.height + gap;
    let min_y = capsule.monitor_y + margin;
    let max_y = (capsule.monitor_y + capsule.monitor_height - preview_height - margin).max(min_y);

    let prefer_below = overlay_position.is_top();
    let raw_y = if prefer_below {
        if below_y + preview_height <= capsule.monitor_y + capsule.monitor_height - margin {
            below_y
        } else if above_y >= min_y {
            above_y
        } else {
            below_y
        }
    } else if above_y >= min_y {
        above_y
    } else if below_y + preview_height <= capsule.monitor_y + capsule.monitor_height - margin {
        below_y
    } else {
        above_y
    };

    (x, raw_y.clamp(min_y, max_y))
}

/// Adaptive native Acrylic tint `(R, G, B, A)` for Windows.
/// - System Light mode (`is_dark == false`): dark smoked obsidian frosted glass
///   so the floating UI pops cleanly over bright white documents/web pages.
/// - System Dark mode (`is_dark == true`): luminous frosted pearl glass so the
///   floating UI separates cleanly from dark editors/terminals without glare.
#[cfg(any(test, target_os = "windows"))]
#[allow(dead_code)]
fn windows_acrylic_tint(is_preview: bool, is_dark: bool) -> (u8, u8, u8, u8) {
    match (is_preview, is_dark) {
        (false, false) => (14, 14, 18, 178),
        (true, false) => (14, 14, 18, 196),
        (false, true) => (242, 242, 247, 198),
        (true, true) => (242, 242, 247, 212),
    }
}

/// Reads whether Windows apps are using Dark Mode (`AppsUseLightTheme == 0`),
/// matching WebView2's `@media (prefers-color-scheme: dark)` evaluation.
#[cfg(target_os = "windows")]
fn windows_system_is_dark() -> bool {
    winreg::RegKey::predef(winreg::enums::HKEY_CURRENT_USER)
        .open_subkey(r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize")
        .and_then(|key| key.get_value::<u32, _>("AppsUseLightTheme"))
        .map(|v| v == 0)
        .unwrap_or(false)
}

/// Enables always-active Windows Acrylic blur behind `hwnd` via
/// `SetWindowCompositionAttribute(ACCENT_ENABLE_ACRYLICBLURBEHIND)`.
///
/// Unlike Win11's `DWMWA_SYSTEMBACKDROP_TYPE` (`DWMSBT_TRANSIENTWINDOW`),
/// `ACCENT_ENABLE_ACRYLICBLURBEHIND` stays live frosted glass even when the
/// window has `WS_EX_NOACTIVATE` and never receives focus, and accepts our
/// exact adaptive obsidian/pearl ABGR tint color on both Win10 1809+ and Win11.
#[cfg(target_os = "windows")]
unsafe fn apply_windows_acrylic_hwnd(
    hwnd: windows::Win32::Foundation::HWND,
    is_preview: bool,
    is_dark: bool,
) {
    use std::ffi::c_void;
    use windows::core::{s, w, BOOL};
    use windows::Win32::Foundation::HWND;
    use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};

    #[repr(C)]
    struct AccentPolicy {
        accent_state: u32,
        accent_flags: u32,
        gradient_color: u32,
        animation_id: u32,
    }

    #[repr(C)]
    struct WindowCompositionAttribData {
        attrib: u32,
        pv_data: *mut c_void,
        cb_data: usize,
    }

    type SetWindowCompositionAttributeFn =
        unsafe extern "system" fn(HWND, *mut WindowCompositionAttribData) -> BOOL;

    const WCA_ACCENT_POLICY: u32 = 19;
    const ACCENT_ENABLE_ACRYLICBLURBEHIND: u32 = 4;

    let Ok(user32) = GetModuleHandleW(w!("user32.dll")) else {
        return;
    };
    let Some(proc) = GetProcAddress(user32, s!("SetWindowCompositionAttribute")) else {
        return;
    };
    let set_wca: SetWindowCompositionAttributeFn = std::mem::transmute(proc);

    let (r, g, b, a) = windows_acrylic_tint(is_preview, is_dark);
    let alpha = a.max(1);
    let gradient_color =
        (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((alpha as u32) << 24);

    let mut policy = AccentPolicy {
        accent_state: ACCENT_ENABLE_ACRYLICBLURBEHIND,
        accent_flags: 0,
        gradient_color,
        animation_id: 0,
    };
    let mut data = WindowCompositionAttribData {
        attrib: WCA_ACCENT_POLICY,
        pv_data: &mut policy as *mut _ as *mut c_void,
        cb_data: std::mem::size_of::<AccentPolicy>(),
    };
    let _ = set_wca(hwnd, &mut data);
}

#[cfg(target_os = "windows")]
unsafe fn set_windows_dwm_u32(
    hwnd: windows::Win32::Foundation::HWND,
    attribute: u32,
    value: u32,
) -> bool {
    use std::ffi::c_void;
    use windows::core::{s, w};
    use windows::Win32::Foundation::HWND;
    use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};

    type DwmSetWindowAttributeFn = unsafe extern "system" fn(HWND, u32, *const c_void, u32) -> i32;

    let Ok(dwmapi) = GetModuleHandleW(w!("dwmapi.dll")) else {
        return false;
    };
    let Some(proc) = GetProcAddress(dwmapi, s!("DwmSetWindowAttribute")) else {
        return false;
    };
    let dwm_set: DwmSetWindowAttributeFn = std::mem::transmute(proc);
    dwm_set(
        hwnd,
        attribute,
        &value as *const u32 as *const c_void,
        std::mem::size_of::<u32>() as u32,
    ) == 0
}

#[cfg(target_os = "windows")]
unsafe fn apply_windows_round_rect_region(
    hwnd: windows::Win32::Foundation::HWND,
    width: i32,
    height: i32,
    ellipse_diameter: i32,
) {
    use std::ffi::c_void;
    use windows::core::{s, w, BOOL};
    use windows::Win32::Foundation::HWND;
    use windows::Win32::Graphics::Gdi::{DeleteObject, HGDIOBJ};
    use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};

    type CreateRoundRectRgnFn =
        unsafe extern "system" fn(i32, i32, i32, i32, i32, i32) -> *mut c_void;
    type SetWindowRgnFn = unsafe extern "system" fn(HWND, *mut c_void, BOOL) -> i32;

    let (Ok(gdi32), Ok(user32)) = (
        GetModuleHandleW(w!("gdi32.dll")),
        GetModuleHandleW(w!("user32.dll")),
    ) else {
        return;
    };
    let (Some(create_proc), Some(set_proc)) = (
        GetProcAddress(gdi32, s!("CreateRoundRectRgn")),
        GetProcAddress(user32, s!("SetWindowRgn")),
    ) else {
        return;
    };
    let create_rgn: CreateRoundRectRgnFn = std::mem::transmute(create_proc);
    let set_rgn: SetWindowRgnFn = std::mem::transmute(set_proc);

    let d = ellipse_diameter.max(1);
    let rgn = create_rgn(0, 0, width + 1, height + 1, d, d);
    if !rgn.is_null() {
        // Windows takes ownership of `rgn` when SetWindowRgn succeeds (non-zero).
        if set_rgn(hwnd, rgn, BOOL(1)) == 0 {
            let _ = DeleteObject(HGDIOBJ(rgn));
        }
    }
}

/// Disables DWM's rectangular border color on the capsule window.
///
/// On Windows 11, `ACCENT_ENABLE_ACRYLICBLURBEHIND` ignores GDI `SetWindowRgn`
/// and renders a sharp rectangular/square backdrop across the full HWND, turning
/// the stadium pill into a rectangle and the deactivated circle into a square.
/// Leaving the capsule HWND free of Acrylic and HRGN lets WebView2's transparent
/// compositor and CSS `border-radius: 9999px` render clean, anti-aliased pill
/// and circular shapes.
#[cfg(target_os = "windows")]
unsafe fn disable_windows_capsule_dwm_border(hwnd: windows::Win32::Foundation::HWND) {
    const DWMWA_WINDOW_CORNER_PREFERENCE: u32 = 33;
    const DWMWCP_DONOTROUND: u32 = 1;
    const DWMWA_BORDER_COLOR: u32 = 34;
    const DWMWA_COLOR_NONE: u32 = 0xFFFFFFFE;

    let _ = set_windows_dwm_u32(hwnd, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_DONOTROUND);
    let _ = set_windows_dwm_u32(hwnd, DWMWA_BORDER_COLOR, DWMWA_COLOR_NONE);
}

/// Applies Win11 hardware-antialiased rounded corners (`DWMWCP_ROUND`) and
/// live Acrylic blur to the detached preview bubble, falling back to a rounded
/// HRGN on Windows 10 where `DWMWA_WINDOW_CORNER_PREFERENCE` is unsupported.
#[cfg(target_os = "windows")]
unsafe fn apply_windows_preview_shape_and_glass(
    hwnd: windows::Win32::Foundation::HWND,
    width: i32,
    height: i32,
    content_scale: f64,
) {
    const DWMWA_WINDOW_CORNER_PREFERENCE: u32 = 33;
    const DWMWCP_ROUND: u32 = 2;
    const DWMWA_BORDER_COLOR: u32 = 34;
    const DWMWA_COLOR_NONE: u32 = 0xFFFFFFFE;

    let _ = set_windows_dwm_u32(hwnd, DWMWA_BORDER_COLOR, DWMWA_COLOR_NONE);
    let rounded_by_dwm = set_windows_dwm_u32(hwnd, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND);
    if !rounded_by_dwm {
        let needs_rgn = LAST_PREVIEW_RGN_SIZE
            .lock()
            .map(|g| *g != Some((width, height)))
            .unwrap_or(true);
        if needs_rgn {
            let diameter = ((PREVIEW_CORNER_RADIUS_LOGICAL * 2.0 * content_scale).round() as i32)
                .clamp(2, height.max(2));
            apply_windows_round_rect_region(hwnd, width, height, diameter);
            if let Ok(mut guard) = LAST_PREVIEW_RGN_SIZE.lock() {
                *guard = Some((width, height));
            }
        }
    }
    apply_windows_acrylic_hwnd(hwnd, true, windows_system_is_dark());
}

#[cfg(target_os = "macos")]
fn apply_macos_frosted_glass(window: &tauri::webview::WebviewWindow, radius: f64, is_dark: bool) {
    let material = if is_dark {
        Effect::Light
    } else {
        Effect::HudWindow
    };
    let _ = window.set_effects(
        EffectsBuilder::new()
            .effect(material)
            .state(EffectState::Active)
            .radius(radius)
            .build(),
    );
}

/// Re-applies adaptive native frosted-glass tint when the OS Light/Dark theme
/// changes so both windows stay in lockstep with CSS `prefers-color-scheme`.
pub fn refresh_overlay_theme(app_handle: &AppHandle) {
    let handle = app_handle.clone();
    let _ = app_handle.run_on_main_thread(move || {
        #[cfg(target_os = "windows")]
        {
            let is_dark = windows_system_is_dark();
            if let Some(preview) = handle.get_webview_window(PREVIEW_WINDOW_LABEL) {
                if let Ok(hwnd) = preview.hwnd() {
                    unsafe { apply_windows_acrylic_hwnd(hwnd, true, is_dark) };
                }
            }
        }

        #[cfg(target_os = "macos")]
        {
            let state = CURRENT_OVERLAY_STATE
                .lock()
                .map(|g| g.clone())
                .unwrap_or_default();
            let radius = if state == DEACTIVATED_STATE {
                CAPSULE_DEACT_SIZE / 2.0
            } else {
                CAPSULE_PILL_HEIGHT / 2.0
            };
            if let Some(capsule) = handle.get_webview_window(CAPSULE_WINDOW_LABEL) {
                let is_dark = matches!(capsule.theme(), Ok(tauri::Theme::Dark));
                apply_macos_frosted_glass(&capsule, radius, is_dark);
                if let Some(preview) = handle.get_webview_window(PREVIEW_WINDOW_LABEL) {
                    apply_macos_frosted_glass(&preview, PREVIEW_CORNER_RADIUS_MACOS, is_dark);
                }
            }
        }

        #[cfg(target_os = "linux")]
        {
            let _ = handle;
        }
    });
}

/// Configures the edge and offset of a GTK layer surface.
#[cfg(target_os = "linux")]
fn configure_layer_shell_position(
    gtk_window: &gtk::ApplicationWindow,
    position: OverlayPosition,
    extra_vertical_margin: f64,
) {
    let (edge, opposite_edge, base_margin) = if position.is_top() {
        (Edge::Top, Edge::Bottom, OVERLAY_TOP_OFFSET)
    } else {
        (Edge::Bottom, Edge::Top, OVERLAY_BOTTOM_OFFSET)
    };

    gtk_window.set_anchor(edge, true);
    gtk_window.set_anchor(opposite_edge, false);
    gtk_window.set_layer_shell_margin(edge, (base_margin + extra_vertical_margin).round() as i32);
    gtk_window.set_layer_shell_margin(opposite_edge, 0);

    let side_margin = OVERLAY_SIDE_OFFSET.round() as i32;
    gtk_window.set_anchor(Edge::Left, position.is_left());
    gtk_window.set_anchor(Edge::Right, position.is_right());
    gtk_window.set_layer_shell_margin(Edge::Left, if position.is_left() { side_margin } else { 0 });
    gtk_window.set_layer_shell_margin(
        Edge::Right,
        if position.is_right() { side_margin } else { 0 },
    );
}

#[cfg(target_os = "linux")]
fn configure_layer_shell_surface(
    gtk_window: &gtk::ApplicationWindow,
    position: OverlayPosition,
    width: f64,
    height: f64,
    extra_vertical_margin: f64,
) {
    use gtk::prelude::{GtkWindowExt, WidgetExt};

    configure_layer_shell_position(gtk_window, position, extra_vertical_margin);

    gtk_window.set_size_request(
        width.round().max(1.0) as i32,
        height.round().max(1.0) as i32,
    );
    gtk_window.resize(1, 1);
}

#[cfg(target_os = "linux")]
fn init_gtk_layer_shell(
    overlay_window: &tauri::webview::WebviewWindow,
    width: f64,
    height: f64,
    extra_vertical_margin: f64,
) -> bool {
    if utils::env_flag_enabled("PONY_SPEAK_NO_GTK_LAYER_SHELL") {
        debug!("Skipping GTK layer shell init (PONY_SPEAK_NO_GTK_LAYER_SHELL is enabled)");
        return false;
    }

    if !gtk_layer_shell::is_supported() {
        return false;
    }

    if let Ok(gtk_window) = overlay_window.gtk_window() {
        gtk_window.init_layer_shell();
        gtk_window.set_layer(Layer::Overlay);
        gtk_window.set_keyboard_mode(KeyboardMode::None);
        gtk_window.set_exclusive_zone(0);

        let overlay_position = settings::get_settings(overlay_window.app_handle()).overlay_position;
        configure_layer_shell_surface(
            &gtk_window,
            overlay_position,
            width,
            height,
            extra_vertical_margin,
        );

        return gtk_window.is_layer_window();
    }
    false
}

/// Applies `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW` on `hwnd` and toggles
/// `WS_EX_TRANSPARENT` according to `click_through` (must run on UI thread).
#[cfg(target_os = "windows")]
unsafe fn ensure_windows_noactivate_hwnd(
    hwnd: windows::Win32::Foundation::HWND,
    click_through: bool,
) -> bool {
    use windows::Win32::UI::WindowsAndMessaging::{
        GetWindowLongW, SetWindowLongW, GWL_EXSTYLE, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
        WS_EX_TRANSPARENT,
    };

    let ex_style = GetWindowLongW(hwnd, GWL_EXSTYLE);
    let base = ex_style | (WS_EX_NOACTIVATE.0 as i32) | (WS_EX_TOOLWINDOW.0 as i32);
    let desired = if click_through {
        base | (WS_EX_TRANSPARENT.0 as i32)
    } else {
        base & !(WS_EX_TRANSPARENT.0 as i32)
    };
    if desired != ex_style {
        let _ = SetWindowLongW(hwnd, GWL_EXSTYLE, desired);
        true
    } else {
        false
    }
}

#[cfg(target_os = "windows")]
fn apply_windows_noactivate(window: &tauri::webview::WebviewWindow, click_through: bool) {
    use windows::Win32::UI::WindowsAndMessaging::{
        SetWindowPos, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER,
    };

    let win = window.clone();
    let _ = window.run_on_main_thread(move || {
        if let Ok(hwnd) = win.hwnd() {
            unsafe {
                if ensure_windows_noactivate_hwnd(hwnd, click_through) {
                    let _ = SetWindowPos(
                        hwnd,
                        None,
                        0,
                        0,
                        0,
                        0,
                        SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
                    );
                }
            }
        }
    });
}

/// Forces an overlay window to remain topmost in the Win32 Z-order without
/// activating or stealing focus.
#[cfg(target_os = "windows")]
fn force_window_topmost(window: &tauri::webview::WebviewWindow, click_through: bool) {
    use windows::Win32::UI::WindowsAndMessaging::{
        SetWindowPos, HWND_TOPMOST, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE,
        SWP_SHOWWINDOW,
    };

    let win = window.clone();
    let _ = window.run_on_main_thread(move || {
        if let Ok(hwnd) = win.hwnd() {
            unsafe {
                let mut flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW;
                if ensure_windows_noactivate_hwnd(hwnd, click_through) {
                    flags |= SWP_FRAMECHANGED;
                }
                let _ = SetWindowPos(hwnd, Some(HWND_TOPMOST), 0, 0, 0, 0, flags);
            }
        }
    });
}

fn get_monitor_for_point(
    app_handle: &AppHandle,
    point_x: f64,
    point_y: f64,
) -> Option<tauri::Monitor> {
    if let Ok(monitors) = app_handle.available_monitors() {
        for monitor in monitors {
            #[cfg(target_os = "windows")]
            {
                let mx = monitor.position().x as f64;
                let my = monitor.position().y as f64;
                let mw = monitor.size().width as f64;
                let mh = monitor.size().height as f64;
                if point_x >= mx && point_x <= mx + mw && point_y >= my && point_y <= my + mh {
                    return Some(monitor);
                }
            }

            #[cfg(not(target_os = "windows"))]
            {
                let scale = monitor.scale_factor();
                let mx = monitor.position().x as f64 / scale;
                let my = monitor.position().y as f64 / scale;
                let mw = monitor.size().width as f64 / scale;
                let mh = monitor.size().height as f64 / scale;
                if point_x >= mx && point_x <= mx + mw && point_y >= my && point_y <= my + mh {
                    return Some(monitor);
                }
            }
        }
    }

    get_monitor_with_cursor(app_handle)
}

/// Records the user's dragged position for the capsule overlay so subsequent
/// state/size transitions (`deactivated` <-> `pill` <-> `notice`) morph
/// symmetrically around the chosen spot and the detached preview bubble follows
/// live during drag.
pub fn handle_overlay_moved(window: &tauri::Window, pos: PhysicalPosition<i32>) {
    if PROGRAMMATIC_OVERLAY_MOVE.load(Ordering::SeqCst) {
        return;
    }
    if now_millis() < PROGRAMMATIC_MOVE_GRACE_UNTIL_MS.load(Ordering::SeqCst) {
        return;
    }
    if let Ok(last_pos) = LAST_PROGRAMMATIC_POS.lock() {
        if let Some((px, py)) = *last_pos {
            if (pos.x - px).abs() <= 2 && (pos.y - py).abs() <= 2 {
                return;
            }
        }
    }
    if !window.is_visible().unwrap_or(false) {
        return;
    }
    let Ok(size) = window.outer_size() else {
        return;
    };
    if size.width == 0 || size.height == 0 {
        return;
    }

    let app_handle = window.app_handle();

    #[cfg(target_os = "windows")]
    let (gx, gy, gw, gh, content_scale) = {
        let scale = window.scale_factor().unwrap_or(1.0);
        let text_scale = windows_text_scale_factor();
        (
            pos.x as f64,
            pos.y as f64,
            size.width as f64,
            size.height as f64,
            scale * text_scale,
        )
    };
    #[cfg(not(target_os = "windows"))]
    let (gx, gy, gw, gh, content_scale) = {
        let scale = window.scale_factor().unwrap_or(1.0);
        (
            pos.x as f64 / scale,
            pos.y as f64 / scale,
            size.width as f64 / scale,
            size.height as f64 / scale,
            1.0,
        )
    };

    let anchor = custom_anchor_from_bounds(gx, gy, gw, gh);
    if let Ok(mut guard) = CUSTOM_OVERLAY_ANCHOR.lock() {
        *guard = Some(anchor);
    }
    if let Ok(mut last_pos) = LAST_PROGRAMMATIC_POS.lock() {
        *last_pos = None;
    }

    if let Some(monitor) = get_monitor_for_point(app_handle, anchor.center_x, anchor.center_y) {
        #[cfg(target_os = "windows")]
        let (vx, vy, vw, vh) = windows_unpad_capsule_bounds(gx, gy, gw, gh, content_scale);
        #[cfg(target_os = "windows")]
        let bounds = CapsuleBounds {
            x: vx,
            y: vy,
            width: vw,
            height: vh,
            content_scale,
            monitor_x: monitor.position().x as f64,
            monitor_y: monitor.position().y as f64,
            monitor_width: monitor.size().width as f64,
            monitor_height: monitor.size().height as f64,
            monitor_scale: monitor.scale_factor(),
        };
        #[cfg(not(target_os = "windows"))]
        let bounds = {
            let scale = monitor.scale_factor();
            CapsuleBounds {
                x: gx,
                y: gy,
                width: gw,
                height: gh,
                content_scale,
                monitor_x: monitor.position().x as f64 / scale,
                monitor_y: monitor.position().y as f64 / scale,
                monitor_width: monitor.size().width as f64 / scale,
                monitor_height: monitor.size().height as f64 / scale,
                monitor_scale: 1.0,
            }
        };
        if let Ok(mut guard) = CURRENT_CAPSULE_BOUNDS.lock() {
            *guard = Some(bounds);
        }
        reposition_preview_if_visible(app_handle);
    }
}

/// Clears any user-dragged overlay position (e.g., when switching a 6-grid dock
/// preset in settings).
pub fn reset_custom_overlay_position() {
    if let Ok(mut guard) = CUSTOM_OVERLAY_ANCHOR.lock() {
        *guard = None;
    }
}

fn get_monitor_with_cursor(app_handle: &AppHandle) -> Option<tauri::Monitor> {
    if let Some(mouse_location) = input::get_cursor_position(app_handle) {
        if let Ok(monitors) = app_handle.available_monitors() {
            for monitor in monitors {
                #[cfg(target_os = "windows")]
                if is_mouse_within_monitor(mouse_location, monitor.position(), monitor.size()) {
                    return Some(monitor);
                }

                #[cfg(not(target_os = "windows"))]
                {
                    let scale = monitor.scale_factor();
                    let pos = PhysicalPosition::new(
                        (monitor.position().x as f64 / scale) as i32,
                        (monitor.position().y as f64 / scale) as i32,
                    );
                    let size = PhysicalSize::new(
                        (monitor.size().width as f64 / scale) as u32,
                        (monitor.size().height as f64 / scale) as u32,
                    );
                    if is_mouse_within_monitor(mouse_location, &pos, &size) {
                        return Some(monitor);
                    }
                }
            }
        }
    }

    app_handle.primary_monitor().ok().flatten()
}

fn is_mouse_within_monitor(
    mouse_pos: (i32, i32),
    monitor_pos: &PhysicalPosition<i32>,
    monitor_size: &PhysicalSize<u32>,
) -> bool {
    let (mouse_x, mouse_y) = mouse_pos;
    let PhysicalPosition {
        x: monitor_x,
        y: monitor_y,
    } = *monitor_pos;
    let PhysicalSize {
        width: monitor_width,
        height: monitor_height,
    } = *monitor_size;

    mouse_x >= monitor_x
        && mouse_x < (monitor_x + monitor_width as i32)
        && mouse_y >= monitor_y
        && mouse_y < (monitor_y + monitor_height as i32)
}

/// Returns logical capsule bounds `(x, y, monitor_bounds)` on macOS/Linux.
fn calculate_capsule_position(
    app_handle: &AppHandle,
    width: f64,
    height: f64,
) -> Option<CapsuleBounds> {
    if let Some(anchor) = CUSTOM_OVERLAY_ANCHOR.lock().ok().and_then(|g| *g) {
        let monitor = get_monitor_for_point(app_handle, anchor.center_x, anchor.center_y)?;
        let scale = monitor.scale_factor();
        let monitor_x = monitor.position().x as f64 / scale;
        let monitor_y = monitor.position().y as f64 / scale;
        let monitor_width = monitor.size().width as f64 / scale;
        let monitor_height = monitor.size().height as f64 / scale;
        let (x, y) = bounds_from_custom_anchor(
            anchor,
            width,
            height,
            monitor_x,
            monitor_y,
            monitor_width,
            monitor_height,
        );
        return Some(CapsuleBounds {
            x,
            y,
            width,
            height,
            content_scale: 1.0,
            monitor_x,
            monitor_y,
            monitor_width,
            monitor_height,
            monitor_scale: 1.0,
        });
    }

    let monitor = get_monitor_with_cursor(app_handle)?;
    let scale = monitor.scale_factor();
    let monitor_x = monitor.position().x as f64 / scale;
    let monitor_y = monitor.position().y as f64 / scale;
    let monitor_width = monitor.size().width as f64 / scale;
    let monitor_height = monitor.size().height as f64 / scale;

    let overlay_position = settings::get_settings(app_handle).overlay_position;

    let x = docked_x(
        monitor_x,
        monitor_width,
        width,
        OVERLAY_SIDE_OFFSET,
        overlay_position,
    );
    let y = if overlay_position.is_top() {
        monitor_y + OVERLAY_TOP_OFFSET
    } else {
        #[cfg(target_os = "macos")]
        let bottom = {
            let wa = monitor.work_area();
            (wa.position.y as f64 + wa.size.height as f64) / scale
        };
        #[cfg(not(target_os = "macos"))]
        let bottom = monitor_y + monitor_height;

        bottom - height - OVERLAY_BOTTOM_OFFSET
    };

    Some(CapsuleBounds {
        x,
        y,
        width,
        height,
        content_scale: 1.0,
        monitor_x,
        monitor_y,
        monitor_width,
        monitor_height,
        monitor_scale: 1.0,
    })
}

/// Windows accessibility text size (Settings > Accessibility > Text size).
#[cfg(target_os = "windows")]
fn windows_text_scale_factor() -> f64 {
    winreg::RegKey::predef(winreg::enums::HKEY_CURRENT_USER)
        .open_subkey(r"Software\Microsoft\Accessibility")
        .and_then(|key| key.get_value::<u32, _>("TextScaleFactor"))
        .map(|percent| (percent as f64 / 100.0).clamp(1.0, 2.25))
        .unwrap_or(1.0)
}

/// Expands a visible capsule rectangle by `WINDOWS_CAPSULE_OUTER_PAD` on all
/// four sides for the transparent Windows WebView2 HWND.
#[cfg(any(test, target_os = "windows"))]
#[allow(dead_code)]
fn windows_pad_capsule_rect(
    vis_x: i32,
    vis_y: i32,
    vis_w: i32,
    vis_h: i32,
    content_scale: f64,
) -> (i32, i32, i32, i32) {
    let pad = (WINDOWS_CAPSULE_OUTER_PAD * content_scale).round() as i32;
    (vis_x - pad, vis_y - pad, vis_w + pad * 2, vis_h + pad * 2)
}

/// Insets a Windows capsule HWND rectangle by `WINDOWS_CAPSULE_OUTER_PAD` on
/// all four sides to recover the visible capsule bounds for preview anchoring.
#[cfg(any(test, target_os = "windows"))]
#[allow(dead_code)]
fn windows_unpad_capsule_bounds(
    win_x: f64,
    win_y: f64,
    win_w: f64,
    win_h: f64,
    content_scale: f64,
) -> (f64, f64, f64, f64) {
    let pad = (WINDOWS_CAPSULE_OUTER_PAD * content_scale).round();
    (
        win_x + pad,
        win_y + pad,
        (win_w - pad * 2.0).max(1.0),
        (win_h - pad * 2.0).max(1.0),
    )
}

/// Overlay rectangle in the destination monitor's physical pixels.
#[cfg(any(test, target_os = "windows"))]
#[allow(dead_code)]
fn windows_overlay_bounds(
    monitor_position: PhysicalPosition<i32>,
    monitor_size: PhysicalSize<u32>,
    scale: f64,
    text_scale: f64,
    logical_width: f64,
    logical_height: f64,
    overlay_position: OverlayPosition,
) -> (i32, i32, i32, i32) {
    let content_scale = scale * text_scale;
    let width = (logical_width * content_scale).round().max(1.0) as i32;
    let height = (logical_height * content_scale).round().max(1.0) as i32;
    let x = docked_x(
        monitor_position.x as f64,
        monitor_size.width as f64,
        width as f64,
        OVERLAY_SIDE_OFFSET * scale,
        overlay_position,
    )
    .round() as i32;
    let y = if overlay_position.is_top() {
        (monitor_position.y as f64 + OVERLAY_TOP_OFFSET * scale).round() as i32
    } else {
        (monitor_position.y as f64 + monitor_size.height as f64
            - height as f64
            - OVERLAY_BOTTOM_OFFSET * scale)
            .round() as i32
    };

    (x, y, width, height)
}

/// Moves, sizes, clips, and applies live Acrylic frosted glass to the capsule
/// window in one native `SetWindowPos` call on Windows.
#[cfg(target_os = "windows")]
fn place_windows_capsule(
    app_handle: &AppHandle,
    capsule_window: &tauri::webview::WebviewWindow,
    logical_width: f64,
    logical_height: f64,
) -> Result<CapsuleBounds, String> {
    use windows::Win32::UI::WindowsAndMessaging::{SetWindowPos, SWP_NOACTIVATE, SWP_NOZORDER};

    let overlay_position = settings::get_settings(app_handle).overlay_position;
    let custom_anchor = CUSTOM_OVERLAY_ANCHOR.lock().ok().and_then(|g| *g);
    let monitor = if let Some(anchor) = custom_anchor {
        get_monitor_for_point(app_handle, anchor.center_x, anchor.center_y)
    } else {
        get_monitor_with_cursor(app_handle)
    }
    .ok_or_else(|| "failed to determine the monitor containing the overlay".to_string())?;
    let text_scale = windows_text_scale_factor();
    let monitor_scale = monitor.scale_factor();
    let content_scale = monitor_scale * text_scale;
    let mon_pos = *monitor.position();
    let mon_size = *monitor.size();

    let (x, y, width, height) = if let Some(anchor) = custom_anchor {
        let width = (logical_width * content_scale).round().max(1.0) as i32;
        let height = (logical_height * content_scale).round().max(1.0) as i32;
        let (bx, by) = bounds_from_custom_anchor(
            anchor,
            width as f64,
            height as f64,
            mon_pos.x as f64,
            mon_pos.y as f64,
            mon_size.width as f64,
            mon_size.height as f64,
        );
        (bx.round() as i32, by.round() as i32, width, height)
    } else {
        windows_overlay_bounds(
            mon_pos,
            mon_size,
            monitor_scale,
            text_scale,
            logical_width,
            logical_height,
            overlay_position,
        )
    };
    let hwnd = capsule_window
        .hwnd()
        .map_err(|error| format!("failed to get capsule window handle: {error}"))?;

    let (win_x, win_y, win_w, win_h) = windows_pad_capsule_rect(x, y, width, height, content_scale);
    let _move_guard = ProgrammaticMoveGuard::new();
    if let Ok(mut last_pos) = LAST_PROGRAMMATIC_POS.lock() {
        *last_pos = Some((win_x, win_y));
    }
    unsafe {
        SetWindowPos(
            hwnd,
            None,
            win_x,
            win_y,
            win_w,
            win_h,
            SWP_NOACTIVATE | SWP_NOZORDER,
        )
        .map_err(|error| format!("failed to set capsule bounds: {error}"))?;
        disable_windows_capsule_dwm_border(hwnd);
    }

    let bounds = CapsuleBounds {
        x: x as f64,
        y: y as f64,
        width: width as f64,
        height: height as f64,
        content_scale,
        monitor_x: mon_pos.x as f64,
        monitor_y: mon_pos.y as f64,
        monitor_width: mon_size.width as f64,
        monitor_height: mon_size.height as f64,
        monitor_scale,
    };
    if let Ok(mut guard) = CURRENT_CAPSULE_BOUNDS.lock() {
        *guard = Some(bounds);
    }

    log::debug!(
        "windows capsule bounds: x={} y={} width={} height={} scale={} text_scale={}",
        x,
        y,
        width,
        height,
        monitor_scale,
        text_scale
    );
    Ok(bounds)
}

#[cfg(target_os = "windows")]
fn place_windows_preview(
    app_handle: &AppHandle,
    preview_window: &tauri::webview::WebviewWindow,
    capsule: CapsuleBounds,
    logical_width: f64,
    logical_height: f64,
) -> Result<(), String> {
    use windows::Win32::UI::WindowsAndMessaging::{SetWindowPos, SWP_NOACTIVATE, SWP_NOZORDER};

    let overlay_position = settings::get_settings(app_handle).overlay_position;
    let is_custom = CUSTOM_OVERLAY_ANCHOR.lock().ok().and_then(|g| *g).is_some();

    let width = (logical_width * capsule.content_scale).round().max(1.0) as i32;
    let height = (logical_height * capsule.content_scale).round().max(1.0) as i32;
    let (px, py) = compute_preview_position(
        capsule,
        width as f64,
        height as f64,
        overlay_position,
        is_custom,
    );
    let x = px.round() as i32;
    let y = py.round() as i32;

    let hwnd = preview_window
        .hwnd()
        .map_err(|error| format!("failed to get preview window handle: {error}"))?;
    unsafe {
        SetWindowPos(
            hwnd,
            None,
            x,
            y,
            width,
            height,
            SWP_NOACTIVATE | SWP_NOZORDER,
        )
        .map_err(|error| format!("failed to set preview bounds: {error}"))?;
        apply_windows_preview_shape_and_glass(hwnd, width, height, capsule.content_scale);
    }
    Ok(())
}

/// Immediately hides the detached preview window and clears its active layout.
fn hide_preview_on_main(app_handle: &AppHandle) {
    if let Ok(mut layout) = PREVIEW_LAYOUT.lock() {
        layout.visible = false;
    }
    if let Some(preview_window) = app_handle.get_webview_window(PREVIEW_WINDOW_LABEL) {
        let _ = preview_window.hide();
    }
}

/// Applies the latest preview bubble layout `(visible, width, height)` on the
/// main thread, anchoring it cleanly relative to the capsule window.
fn apply_preview_layout_on_main(app_handle: &AppHandle, visible: bool, width: f64, height: f64) {
    if !visible
        || !OVERLAY_VISIBLE.load(Ordering::Relaxed)
        || !OVERLAY_SESSION_LIVE.load(Ordering::SeqCst)
    {
        hide_preview_on_main(app_handle);
        return;
    }

    let clamped_w = width.clamp(PREVIEW_MIN_WIDTH, PREVIEW_MAX_WIDTH);
    let clamped_h = height.clamp(PREVIEW_MIN_HEIGHT, PREVIEW_MAX_HEIGHT);

    if let Ok(mut layout) = PREVIEW_LAYOUT.lock() {
        *layout = PreviewLayoutState {
            visible: true,
            logical_width: clamped_w,
            logical_height: clamped_h,
        };
    }

    let Some(preview_window) = app_handle.get_webview_window(PREVIEW_WINDOW_LABEL) else {
        return;
    };

    #[cfg(target_os = "linux")]
    if PREVIEW_LAYER_SHELL_ACTIVE.load(Ordering::SeqCst) {
        let position = settings::get_settings(app_handle).overlay_position;
        let extra_margin = CAPSULE_PILL_HEIGHT + PREVIEW_GAP;
        match preview_window.gtk_window() {
            Ok(gtk_window) => configure_layer_shell_surface(
                &gtk_window,
                position,
                clamped_w,
                clamped_h,
                extra_margin,
            ),
            Err(error) => log::error!("Failed to access GTK preview window: {error}"),
        }
        let _ = preview_window.set_ignore_cursor_events(true);
        let _ = preview_window.show();
        return;
    }

    let Some(capsule) = CURRENT_CAPSULE_BOUNDS.lock().ok().and_then(|g| *g) else {
        return;
    };

    let was_visible = preview_window.is_visible().unwrap_or(false);

    #[cfg(target_os = "windows")]
    {
        if let Err(error) =
            place_windows_preview(app_handle, &preview_window, capsule, clamped_w, clamped_h)
        {
            log::error!("Failed to place preview overlay: {error}");
            return;
        }
        if !was_visible {
            let _ = preview_window.show();
            force_window_topmost(&preview_window, true);
            if let Err(error) =
                place_windows_preview(app_handle, &preview_window, capsule, clamped_w, clamped_h)
            {
                log::error!("Failed to re-assert preview overlay position: {error}");
            }
        }
    }

    #[cfg(not(target_os = "windows"))]
    {
        let overlay_position = settings::get_settings(app_handle).overlay_position;
        let is_custom = CUSTOM_OVERLAY_ANCHOR.lock().ok().and_then(|g| *g).is_some();
        let (x, y) =
            compute_preview_position(capsule, clamped_w, clamped_h, overlay_position, is_custom);
        let _ = preview_window.set_size(tauri::Size::Logical(tauri::LogicalSize {
            width: clamped_w,
            height: clamped_h,
        }));
        let _ =
            preview_window.set_position(tauri::Position::Logical(tauri::LogicalPosition { x, y }));
        #[cfg(target_os = "macos")]
        {
            let is_dark = matches!(preview_window.theme(), Ok(tauri::Theme::Dark));
            apply_macos_frosted_glass(&preview_window, PREVIEW_CORNER_RADIUS_MACOS, is_dark);
        }
        let _ = preview_window.set_ignore_cursor_events(true);
        if !was_visible {
            let _ = preview_window.show();
        }
    }
}

/// Repositions the detached preview bubble when the capsule moves (e.g. live
/// user drag or 6-grid dock preset switch).
fn reposition_preview_if_visible(app_handle: &AppHandle) {
    let layout = PREVIEW_LAYOUT.lock().ok().map(|g| *g).unwrap_or_default();
    if !layout.visible || !OVERLAY_SESSION_LIVE.load(Ordering::SeqCst) {
        return;
    }
    let handle = app_handle.clone();
    let _ = app_handle.run_on_main_thread(move || {
        apply_preview_layout_on_main(
            &handle,
            layout.visible,
            layout.logical_width,
            layout.logical_height,
        );
    });
}

fn register_overlay_layout_listeners(app_handle: &AppHandle) {
    if OVERLAY_LISTENERS_REGISTERED
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }

    let handle_preview = app_handle.clone();
    app_handle.listen("overlay-preview-layout", move |event| {
        if let Ok(payload) = serde_json::from_str::<PreviewLayoutPayload>(event.payload()) {
            let h = handle_preview.clone();
            let _ = handle_preview.run_on_main_thread(move || {
                apply_preview_layout_on_main(&h, payload.visible, payload.width, payload.height);
            });
        }
    });

    let handle_capsule = app_handle.clone();
    app_handle.listen("overlay-capsule-width", move |event| {
        if let Ok(payload) = serde_json::from_str::<CapsuleWidthPayload>(event.payload()) {
            let clamped = payload
                .width
                .clamp(CAPSULE_NOTICE_MIN_WIDTH, CAPSULE_NOTICE_MAX_WIDTH);
            if let Ok(mut guard) = MEASURED_WIDE_CAPSULE_WIDTH.lock() {
                if guard.is_some_and(|prev| (prev - clamped).abs() < 1.0) {
                    return;
                }
                *guard = Some(clamped);
            }
            let h = handle_capsule.clone();
            let _ = handle_capsule.run_on_main_thread(move || {
                resize_wide_capsule_if_active(&h, clamped);
            });
        }
    });
}

fn resize_wide_capsule_if_active(app_handle: &AppHandle, width: f64) {
    if !OVERLAY_VISIBLE.load(Ordering::Relaxed) {
        return;
    }
    let current = CURRENT_OVERLAY_STATE
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    if !is_wide_capsule_state(&current) {
        return;
    }
    let Some(capsule_window) = app_handle.get_webview_window(CAPSULE_WINDOW_LABEL) else {
        return;
    };

    let height = CAPSULE_PILL_HEIGHT;

    #[cfg(target_os = "linux")]
    if LAYER_SHELL_ACTIVE.load(Ordering::SeqCst) {
        let position = settings::get_settings(app_handle).overlay_position;
        if let Ok(gtk_window) = capsule_window.gtk_window() {
            configure_layer_shell_surface(&gtk_window, position, width, height, 0.0);
        }
        return;
    }

    #[cfg(target_os = "windows")]
    {
        if let Err(error) = place_windows_capsule(app_handle, &capsule_window, width, height) {
            log::error!("Failed to resize wide capsule overlay: {error}");
        } else {
            reposition_preview_if_visible(app_handle);
        }
    }

    #[cfg(not(target_os = "windows"))]
    {
        if let Some(bounds) = calculate_capsule_position(app_handle, width, height) {
            let _move_guard = ProgrammaticMoveGuard::new();
            let scale = capsule_window.scale_factor().unwrap_or(1.0);
            if let Ok(mut last_pos) = LAST_PROGRAMMATIC_POS.lock() {
                *last_pos = Some((
                    (bounds.x * scale).round() as i32,
                    (bounds.y * scale).round() as i32,
                ));
            }
            let _ =
                capsule_window.set_size(tauri::Size::Logical(tauri::LogicalSize { width, height }));
            let _ = capsule_window.set_position(tauri::Position::Logical(tauri::LogicalPosition {
                x: bounds.x,
                y: bounds.y,
            }));
            if let Ok(mut guard) = CURRENT_CAPSULE_BOUNDS.lock() {
                *guard = Some(bounds);
            }
            reposition_preview_if_visible(app_handle);
        }
    }
}

/// Creates both the tight-fit frosted-glass capsule window (`recording_overlay`)
/// and the independent click-through preview window (`recording_preview`),
/// keeping both hidden by default.
#[cfg(not(target_os = "macos"))]
pub fn create_recording_overlay(app_handle: &AppHandle) {
    register_overlay_layout_listeners(app_handle);

    #[cfg(not(target_os = "linux"))]
    {
        if calculate_capsule_position(app_handle, CAPSULE_PILL_WIDTH, CAPSULE_PILL_HEIGHT).is_none()
        {
            debug!("Failed to determine overlay position, not creating overlay windows");
            return;
        }
    }

    #[cfg(target_os = "linux")]
    let resizable = !utils::is_wayland();
    #[cfg(not(target_os = "linux"))]
    let resizable = false;

    // ---- 1. Capsule window (`recording_overlay`) ----
    let mut capsule_builder = WebviewWindowBuilder::new(
        app_handle,
        CAPSULE_WINDOW_LABEL,
        tauri::WebviewUrl::App("src/overlay/index.html".into()),
    )
    .title("Recording")
    .resizable(resizable)
    .inner_size(
        {
            #[cfg(target_os = "windows")]
            {
                CAPSULE_PILL_WIDTH + WINDOWS_CAPSULE_OUTER_PAD * 2.0
            }
            #[cfg(not(target_os = "windows"))]
            {
                CAPSULE_PILL_WIDTH
            }
        },
        {
            #[cfg(target_os = "windows")]
            {
                CAPSULE_PILL_HEIGHT + WINDOWS_CAPSULE_OUTER_PAD * 2.0
            }
            #[cfg(not(target_os = "windows"))]
            {
                CAPSULE_PILL_HEIGHT
            }
        },
    )
    .shadow(false)
    .maximizable(false)
    .minimizable(false)
    .closable(false)
    .decorations(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .transparent(true)
    .focusable(false)
    .focused(false)
    .visible(false);

    if let Some(data_dir) = crate::portable::data_dir() {
        capsule_builder = capsule_builder.data_directory(data_dir.join("webview"));
    }

    match capsule_builder.build() {
        Ok(window) => {
            // Capsule is tight-fit with zero padding, so it stays directly
            // draggable without ever activating or stealing focus.
            let _ = window.set_ignore_cursor_events(false);

            #[cfg(target_os = "windows")]
            {
                apply_windows_noactivate(&window, false);
                if let Ok(hwnd) = window.hwnd() {
                    unsafe { disable_windows_capsule_dwm_border(hwnd) };
                }
            }

            #[cfg(target_os = "linux")]
            {
                let initialized =
                    init_gtk_layer_shell(&window, CAPSULE_PILL_WIDTH, CAPSULE_PILL_HEIGHT, 0.0);
                LAYER_SHELL_ACTIVE.store(initialized, Ordering::SeqCst);
                if initialized {
                    debug!("GTK layer shell initialized for capsule overlay window");
                } else {
                    debug!("GTK layer shell not available, falling back to regular window");
                    if let Ok(gtk_window) = window.gtk_window() {
                        use gtk::prelude::GtkWindowExt;
                        gtk_window.set_focus_on_map(false);
                    }
                }
            }

            debug!("Recording capsule overlay window created successfully (hidden)");
        }
        Err(e) => {
            debug!("Failed to create recording capsule overlay window: {}", e);
        }
    }

    // ---- 2. Detached live-preview window (`recording_preview`) ----
    // Uses native DWM rounded corners + shadow on Windows 11 (`shadow(true)`)
    // and is permanently 100% OS-level click-through.
    #[cfg(target_os = "windows")]
    let preview_shadow = true;
    #[cfg(not(target_os = "windows"))]
    let preview_shadow = false;

    let mut preview_builder = WebviewWindowBuilder::new(
        app_handle,
        PREVIEW_WINDOW_LABEL,
        tauri::WebviewUrl::App("src/overlay/index.html".into()),
    )
    .title("Recording Preview")
    .resizable(resizable)
    .inner_size(PREVIEW_MAX_WIDTH, PREVIEW_MAX_HEIGHT)
    .shadow(preview_shadow)
    .maximizable(false)
    .minimizable(false)
    .closable(false)
    .decorations(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .transparent(true)
    .focusable(false)
    .focused(false)
    .visible(false);

    if let Some(data_dir) = crate::portable::data_dir() {
        preview_builder = preview_builder.data_directory(data_dir.join("webview"));
    }

    match preview_builder.build() {
        Ok(window) => {
            let _ = window.set_ignore_cursor_events(true);

            #[cfg(target_os = "windows")]
            {
                apply_windows_noactivate(&window, true);
                if let Ok(hwnd) = window.hwnd() {
                    let is_dark = windows_system_is_dark();
                    unsafe { apply_windows_acrylic_hwnd(hwnd, true, is_dark) };
                }
            }

            #[cfg(target_os = "linux")]
            {
                let initialized = init_gtk_layer_shell(
                    &window,
                    PREVIEW_MAX_WIDTH,
                    PREVIEW_MAX_HEIGHT,
                    CAPSULE_PILL_HEIGHT + PREVIEW_GAP,
                );
                PREVIEW_LAYER_SHELL_ACTIVE.store(initialized, Ordering::SeqCst);
                if !initialized {
                    if let Ok(gtk_window) = window.gtk_window() {
                        use gtk::prelude::GtkWindowExt;
                        gtk_window.set_focus_on_map(false);
                    }
                }
            }

            debug!("Recording preview overlay window created successfully (hidden, click-through)");
        }
        Err(e) => {
            debug!("Failed to create recording preview overlay window: {}", e);
        }
    }
}

/// Creates both frosted-glass overlay panels and keeps them hidden by default (macOS).
#[cfg(target_os = "macos")]
pub fn create_recording_overlay(app_handle: &AppHandle) {
    register_overlay_layout_listeners(app_handle);

    if let Some(bounds) =
        calculate_capsule_position(app_handle, CAPSULE_PILL_WIDTH, CAPSULE_PILL_HEIGHT)
    {
        match PanelBuilder::<_, RecordingOverlayPanel>::new(app_handle, CAPSULE_WINDOW_LABEL)
            .url(WebviewUrl::App("src/overlay/index.html".into()))
            .title("Recording")
            .position(tauri::Position::Logical(tauri::LogicalPosition {
                x: bounds.x,
                y: bounds.y,
            }))
            .level(PanelLevel::Status)
            .size(tauri::Size::Logical(tauri::LogicalSize {
                width: CAPSULE_PILL_WIDTH,
                height: CAPSULE_PILL_HEIGHT,
            }))
            .has_shadow(true)
            .transparent(true)
            .no_activate(true)
            .corner_radius(CAPSULE_PILL_HEIGHT / 2.0)
            .style_mask(StyleMask::empty().borderless().nonactivating_panel())
            .with_window(|w| w.decorations(false).transparent(true).focusable(false))
            .collection_behavior(
                CollectionBehavior::new()
                    .can_join_all_spaces()
                    .full_screen_auxiliary(),
            )
            .build()
        {
            Ok(panel) => {
                if let Some(window) = app_handle.get_webview_window(CAPSULE_WINDOW_LABEL) {
                    let is_dark = matches!(window.theme(), Ok(tauri::Theme::Dark));
                    apply_macos_frosted_glass(&window, CAPSULE_PILL_HEIGHT / 2.0, is_dark);
                    let _ = window.set_ignore_cursor_events(false);
                }
                panel.hide();
            }
            Err(e) => {
                log::error!("Failed to create recording capsule panel: {}", e);
            }
        }

        match PanelBuilder::<_, RecordingPreviewPanel>::new(app_handle, PREVIEW_WINDOW_LABEL)
            .url(WebviewUrl::App("src/overlay/index.html".into()))
            .title("Recording Preview")
            .position(tauri::Position::Logical(tauri::LogicalPosition {
                x: bounds.x,
                y: bounds.y,
            }))
            .level(PanelLevel::Status)
            .size(tauri::Size::Logical(tauri::LogicalSize {
                width: PREVIEW_MAX_WIDTH,
                height: PREVIEW_MAX_HEIGHT,
            }))
            .has_shadow(true)
            .transparent(true)
            .no_activate(true)
            .corner_radius(PREVIEW_CORNER_RADIUS_MACOS)
            .style_mask(StyleMask::empty().borderless().nonactivating_panel())
            .with_window(|w| w.decorations(false).transparent(true).focusable(false))
            .collection_behavior(
                CollectionBehavior::new()
                    .can_join_all_spaces()
                    .full_screen_auxiliary(),
            )
            .build()
        {
            Ok(panel) => {
                if let Some(window) = app_handle.get_webview_window(PREVIEW_WINDOW_LABEL) {
                    let is_dark = matches!(window.theme(), Ok(tauri::Theme::Dark));
                    apply_macos_frosted_glass(&window, PREVIEW_CORNER_RADIUS_MACOS, is_dark);
                    let _ = window.set_ignore_cursor_events(true);
                }
                panel.hide();
            }
            Err(e) => {
                log::error!("Failed to create recording preview panel: {}", e);
            }
        }
    }
}

fn show_overlay_state(app_handle: &AppHandle, state: &str) {
    let settings = settings::get_settings(app_handle);
    if settings.overlay_style == OverlayStyle::None {
        return;
    }
    OVERLAY_SESSION_SHOWING.store(true, Ordering::SeqCst);
    OVERLAY_SESSION_LIVE.store(is_live_state(state), Ordering::SeqCst);

    let handle = app_handle.clone();
    let state = state.to_string();
    let _ = app_handle.run_on_main_thread(move || show_overlay_state_on_main(&handle, &state));
}

fn show_overlay_state_on_main(app_handle: &AppHandle, state: &str) {
    #[cfg(target_os = "linux")]
    let overlay_position = settings::get_settings(app_handle).overlay_position;

    if let Some(capsule_window) = app_handle.get_webview_window(CAPSULE_WINDOW_LABEL) {
        // Invalidate any delayed hide still in flight from a previous session.
        OVERLAY_SHOW_GENERATION.fetch_add(1, Ordering::SeqCst);

        // Idempotent guard: if we are already visible in `deactivated` state,
        // skip redundant resize/re-emit so toggling/pausing never double-bounces.
        let already_visible =
            OVERLAY_VISIBLE.load(Ordering::Relaxed) && capsule_window.is_visible().unwrap_or(false);
        let prev_state = CURRENT_OVERLAY_STATE
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        if state == DEACTIVATED_STATE && already_visible && prev_state == DEACTIVATED_STATE {
            hide_preview_on_main(app_handle);
            return;
        }

        if let Ok(mut guard) = CURRENT_OVERLAY_STATE.lock() {
            *guard = state.to_string();
        }
        if !is_wide_capsule_state(state) {
            if let Ok(mut guard) = MEASURED_WIDE_CAPSULE_WIDTH.lock() {
                *guard = None;
            }
        }

        // Always hide the detached preview window immediately when leaving live mode.
        if !is_live_state(state) {
            hide_preview_on_main(app_handle);
        }

        let measured_wide = MEASURED_WIDE_CAPSULE_WIDTH.lock().ok().and_then(|g| *g);
        let (width, height) = capsule_dimensions(state, measured_wide);

        // Emit state transition to the frontend FIRST (before moving/resizing
        // the native window) so React switches synchronously out of the old
        // icon/pill without painting the old frame at the new coordinates.
        let _ = app_handle.emit_to(CAPSULE_WINDOW_LABEL, "show-overlay", state);
        let _ = app_handle.emit_to(PREVIEW_WINDOW_LABEL, "show-overlay", state);

        #[cfg(target_os = "linux")]
        let shown_with_layer_shell = if LAYER_SHELL_ACTIVE.load(Ordering::SeqCst) {
            match capsule_window.gtk_window() {
                Ok(gtk_window) => {
                    configure_layer_shell_surface(&gtk_window, overlay_position, width, height, 0.0)
                }
                Err(error) => log::error!("Failed to access GTK capsule window: {error}"),
            }
            let _ = capsule_window.set_ignore_cursor_events(false);
            if !already_visible {
                let _ = capsule_window.show();
            }
            OVERLAY_VISIBLE.store(true, Ordering::Relaxed);
            true
        } else {
            false
        };
        #[cfg(not(target_os = "linux"))]
        let shown_with_layer_shell = false;

        if !shown_with_layer_shell {
            let _move_guard = ProgrammaticMoveGuard::new();
            let size_started = std::time::Instant::now();
            #[cfg(not(target_os = "windows"))]
            let _ =
                capsule_window.set_size(tauri::Size::Logical(tauri::LogicalSize { width, height }));
            #[cfg(target_os = "windows")]
            WINDOWS_OVERLAY_MODE.store(
                if state == DEACTIVATED_STATE {
                    WINDOWS_OVERLAY_MODE_DEACTIVATED
                } else if is_wide_capsule_state(state) {
                    WINDOWS_OVERLAY_MODE_WIDE
                } else {
                    WINDOWS_OVERLAY_MODE_COMPACT
                },
                Ordering::Relaxed,
            );
            let size_elapsed = size_started.elapsed();

            let pos_started = std::time::Instant::now();
            #[cfg(not(target_os = "windows"))]
            let set_pos_elapsed = if let Some(bounds) =
                calculate_capsule_position(app_handle, width, height)
            {
                let set_pos_started = std::time::Instant::now();
                let scale = capsule_window.scale_factor().unwrap_or(1.0);
                if let Ok(mut last_pos) = LAST_PROGRAMMATIC_POS.lock() {
                    *last_pos = Some((
                        (bounds.x * scale).round() as i32,
                        (bounds.y * scale).round() as i32,
                    ));
                }
                let _ =
                    capsule_window.set_position(tauri::Position::Logical(tauri::LogicalPosition {
                        x: bounds.x,
                        y: bounds.y,
                    }));
                #[cfg(target_os = "macos")]
                {
                    let radius = height / 2.0;
                    let is_dark = matches!(capsule_window.theme(), Ok(tauri::Theme::Dark));
                    apply_macos_frosted_glass(&capsule_window, radius, is_dark);
                }
                if let Ok(mut guard) = CURRENT_CAPSULE_BOUNDS.lock() {
                    *guard = Some(bounds);
                }
                set_pos_started.elapsed()
            } else {
                std::time::Duration::ZERO
            };
            #[cfg(target_os = "windows")]
            let set_pos_elapsed = {
                let set_pos_started = std::time::Instant::now();
                if let Err(error) =
                    place_windows_capsule(app_handle, &capsule_window, width, height)
                {
                    log::error!("Failed to place recording capsule: {error}");
                }
                set_pos_started.elapsed()
            };
            let pos_calc_elapsed = pos_started.elapsed() - set_pos_elapsed;

            let show_started = std::time::Instant::now();
            if !already_visible {
                let _ = capsule_window.show();
            }
            let show_elapsed = show_started.elapsed();

            OVERLAY_VISIBLE.store(true, Ordering::Relaxed);
            let _ = capsule_window.set_ignore_cursor_events(false);

            #[cfg(target_os = "windows")]
            {
                force_window_topmost(&capsule_window, false);
                // Re-assert bounds only on initial show() (crossing DPI boundary
                // can trigger WM_DPICHANGED reflow on first map). Skipping the
                // redundant second SetWindowPos when already visible prevents
                // visual jitter during state transitions.
                if !already_visible {
                    if let Err(error) =
                        place_windows_capsule(app_handle, &capsule_window, width, height)
                    {
                        log::error!("Failed to re-assert recording capsule position: {error}");
                    }
                }
            }

            if is_live_state(state) {
                reposition_preview_if_visible(app_handle);
            }

            log::debug!(
                "overlay '{}': set_size={:?} pos_calc={:?} set_pos={:?} show={:?}",
                state,
                size_elapsed,
                pos_calc_elapsed,
                set_pos_elapsed,
                show_elapsed
            );
        }
    }
}

/// Notify the visible recording overlay that the input stream has delivered its
/// first sample chunk.
pub fn emit_recording_ready(app_handle: &AppHandle) {
    if !OVERLAY_ENABLED.load(Ordering::Relaxed) {
        return;
    }

    let handle = app_handle.clone();
    let _ = app_handle.run_on_main_thread(move || {
        let _ = handle.emit_to(CAPSULE_WINDOW_LABEL, "recording-ready", ());
    });
}

/// Shows the recording overlay window with fade-in animation
pub fn show_recording_overlay(app_handle: &AppHandle) {
    show_overlay_state(app_handle, "recording");
}

/// Shows the streaming overlay that displays live transcription text in the
/// detached frosted-glass preview window above/below the capsule.
pub fn show_streaming_overlay(app_handle: &AppHandle) {
    show_overlay_state(app_handle, "streaming");
}

/// Shows the transcribing overlay window
pub fn show_transcribing_overlay(app_handle: &AppHandle) {
    show_overlay_state(app_handle, "transcribing");
}

/// Shows the processing overlay window
pub fn show_processing_overlay(app_handle: &AppHandle) {
    show_overlay_state(app_handle, "processing");
}

/// Shows the circular Hands-Free deactivated capsule (zero mic capture).
/// Does not mark `OVERLAY_SESSION_SHOWING` as active.
pub fn show_deactivated_overlay(app_handle: &AppHandle) {
    let settings = settings::get_settings(app_handle);
    if settings.overlay_style == OverlayStyle::None || !settings.hands_free_mode {
        return;
    }
    OVERLAY_SESSION_SHOWING.store(false, Ordering::SeqCst);
    OVERLAY_SESSION_LIVE.store(false, Ordering::SeqCst);

    let handle = app_handle.clone();
    let _ = app_handle.run_on_main_thread(move || {
        show_overlay_state_on_main(&handle, DEACTIVATED_STATE);
    });
}

/// Shows a brief non-intrusive badge indicating the transcript was safely
/// copied to the clipboard because the active window changed mid-dictation.
pub fn show_focus_copied_overlay(app_handle: &AppHandle) {
    if !OVERLAY_ENABLED.load(Ordering::Relaxed) {
        hide_recording_overlay(app_handle);
        return;
    }
    OVERLAY_SESSION_SHOWING.store(false, Ordering::SeqCst);
    OVERLAY_SESSION_LIVE.store(false, Ordering::SeqCst);

    let handle = app_handle.clone();
    let _ = app_handle.run_on_main_thread(move || {
        show_overlay_state_on_main(&handle, FOCUS_COPIED_STATE);

        let generation = OVERLAY_SHOW_GENERATION.load(Ordering::SeqCst);
        OVERLAY_NOTICE_GENERATION.store(generation, Ordering::SeqCst);
        std::thread::spawn(move || {
            std::thread::sleep(FOCUS_COPIED_HOLD);
            if OVERLAY_SHOW_GENERATION.load(Ordering::SeqCst) == generation {
                hide_recording_overlay(&handle);
            }
        });
    });
}

/// Shows `notice` in place of the session's overlay and fades it after
/// [`NOTICE_HOLD`] unless something newer has shown.
pub fn show_overlay_notice(app_handle: &AppHandle, notice: &Notice) {
    if !OVERLAY_ENABLED.load(Ordering::Relaxed) {
        hide_recording_overlay(app_handle);
        return;
    }
    OVERLAY_SESSION_SHOWING.store(false, Ordering::SeqCst);

    let state = notice_state(OVERLAY_SESSION_LIVE.load(Ordering::SeqCst));
    let handle = app_handle.clone();
    let notice = notice.clone();
    let _ = app_handle.run_on_main_thread(move || {
        let _ = handle.emit_to(CAPSULE_WINDOW_LABEL, "overlay-notice", notice.clone());
        let _ = handle.emit_to(PREVIEW_WINDOW_LABEL, "overlay-notice", notice);
        show_overlay_state_on_main(&handle, state);

        let generation = OVERLAY_SHOW_GENERATION.load(Ordering::SeqCst);
        OVERLAY_NOTICE_GENERATION.store(generation, Ordering::SeqCst);
        std::thread::spawn(move || {
            std::thread::sleep(NOTICE_HOLD);
            if OVERLAY_SHOW_GENERATION.load(Ordering::SeqCst) == generation {
                hide_recording_overlay(&handle);
            }
        });
    });
}

/// Hides the notice early, unless a new session has replaced it.
pub fn dismiss_overlay_notice(app_handle: &AppHandle) {
    let shown = OVERLAY_SHOW_GENERATION.load(Ordering::SeqCst);
    if OVERLAY_NOTICE_GENERATION.load(Ordering::SeqCst) == shown {
        hide_recording_overlay(app_handle);
    }
}

pub fn is_session_showing() -> bool {
    OVERLAY_SESSION_SHOWING.load(Ordering::SeqCst)
}

/// Updates the overlay windows' position based on current settings.
pub fn update_overlay_position(app_handle: &AppHandle) {
    let handle = app_handle.clone();
    let _ = app_handle.run_on_main_thread(move || update_overlay_position_on_main(&handle));
}

fn update_overlay_position_on_main(app_handle: &AppHandle) {
    reset_custom_overlay_position();
    if let Some(capsule_window) = app_handle.get_webview_window(CAPSULE_WINDOW_LABEL) {
        let position = settings::get_settings(app_handle).overlay_position;
        let _ = app_handle.emit_to(CAPSULE_WINDOW_LABEL, "overlay-position-changed", position);
        let _ = app_handle.emit_to(PREVIEW_WINDOW_LABEL, "overlay-position-changed", position);

        #[cfg(target_os = "linux")]
        if LAYER_SHELL_ACTIVE.load(Ordering::SeqCst) {
            if let Ok(gtk_window) = capsule_window.gtk_window() {
                configure_layer_shell_position(&gtk_window, position, 0.0);
            }
            if PREVIEW_LAYER_SHELL_ACTIVE.load(Ordering::SeqCst) {
                if let Some(preview_window) = app_handle.get_webview_window(PREVIEW_WINDOW_LABEL) {
                    if let Ok(gtk_window) = preview_window.gtk_window() {
                        configure_layer_shell_position(
                            &gtk_window,
                            position,
                            CAPSULE_PILL_HEIGHT + PREVIEW_GAP,
                        );
                    }
                }
            }
            return;
        }

        let current_state = CURRENT_OVERLAY_STATE
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let measured_wide = MEASURED_WIDE_CAPSULE_WIDTH.lock().ok().and_then(|g| *g);
        let (width, height) = if current_state.is_empty() {
            #[cfg(target_os = "windows")]
            {
                match WINDOWS_OVERLAY_MODE.load(Ordering::Relaxed) {
                    WINDOWS_OVERLAY_MODE_DEACTIVATED => (CAPSULE_DEACT_SIZE, CAPSULE_DEACT_SIZE),
                    WINDOWS_OVERLAY_MODE_WIDE => (
                        measured_wide.unwrap_or(CAPSULE_NOTICE_DEFAULT_WIDTH),
                        CAPSULE_PILL_HEIGHT,
                    ),
                    _ => (CAPSULE_PILL_WIDTH, CAPSULE_PILL_HEIGHT),
                }
            }
            #[cfg(not(target_os = "windows"))]
            {
                (CAPSULE_PILL_WIDTH, CAPSULE_PILL_HEIGHT)
            }
        } else {
            capsule_dimensions(&current_state, measured_wide)
        };

        #[cfg(target_os = "windows")]
        {
            if let Err(error) = place_windows_capsule(app_handle, &capsule_window, width, height) {
                log::error!("Failed to update recording capsule position: {error}");
            }
        }

        #[cfg(not(target_os = "windows"))]
        {
            if let Some(bounds) = calculate_capsule_position(app_handle, width, height) {
                let _move_guard = ProgrammaticMoveGuard::new();
                let scale = capsule_window.scale_factor().unwrap_or(1.0);
                if let Ok(mut last_pos) = LAST_PROGRAMMATIC_POS.lock() {
                    *last_pos = Some((
                        (bounds.x * scale).round() as i32,
                        (bounds.y * scale).round() as i32,
                    ));
                }
                let _ =
                    capsule_window.set_position(tauri::Position::Logical(tauri::LogicalPosition {
                        x: bounds.x,
                        y: bounds.y,
                    }));
                if let Ok(mut guard) = CURRENT_CAPSULE_BOUNDS.lock() {
                    *guard = Some(bounds);
                }
            }
        }

        reposition_preview_if_visible(app_handle);
    }
}

/// Generation counter bumped every time the overlay is shown.
static OVERLAY_SHOW_GENERATION: AtomicU64 = AtomicU64::new(0);

/// The show generation of the latest notice; it's on screen while this matches
/// `OVERLAY_SHOW_GENERATION`.
static OVERLAY_NOTICE_GENERATION: AtomicU64 = AtomicU64::new(u64::MAX);

/// Set while the overlay shows a recording or transcribing session.
static OVERLAY_SESSION_SHOWING: AtomicBool = AtomicBool::new(false);

/// Whether the overlay's current session uses the Live window.
static OVERLAY_SESSION_LIVE: AtomicBool = AtomicBool::new(false);

/// Hides the recording overlay window with fade-out animation, or returns it
/// to the circular Hands-Free `deactivated` capsule when `hands_free_mode` is enabled.
pub fn hide_recording_overlay(app_handle: &AppHandle) {
    let settings = settings::get_settings(app_handle);
    if settings.hands_free_mode && settings.overlay_style != OverlayStyle::None {
        if crate::hands_free::is_active() {
            OVERLAY_SESSION_SHOWING.store(false, Ordering::SeqCst);
            OVERLAY_SESSION_LIVE.store(false, Ordering::SeqCst);
            let h = app_handle.clone();
            let _ = app_handle.run_on_main_thread(move || hide_preview_on_main(&h));
            let _ = app_handle.emit_to(PREVIEW_WINDOW_LABEL, "hide-overlay", ());
            return;
        }
        if let Some(audio_manager) =
            app_handle.try_state::<std::sync::Arc<crate::managers::audio::AudioRecordingManager>>()
        {
            if !audio_manager.is_recording() {
                audio_manager.stop_microphone_stream();
            }
        }
        show_deactivated_overlay(app_handle);
        return;
    }
    force_hide_recording_overlay(app_handle);
}

/// Unconditionally hides both the capsule and preview overlay windows.
pub fn force_hide_recording_overlay(app_handle: &AppHandle) {
    OVERLAY_SESSION_SHOWING.store(false, Ordering::SeqCst);
    OVERLAY_SESSION_LIVE.store(false, Ordering::SeqCst);

    let handle_for_preview = app_handle.clone();
    let _ = app_handle.run_on_main_thread(move || hide_preview_on_main(&handle_for_preview));
    let _ = app_handle.emit_to(PREVIEW_WINDOW_LABEL, "hide-overlay", ());

    if let Some(capsule_window) = app_handle.get_webview_window(CAPSULE_WINDOW_LABEL) {
        let scheduled_at = OVERLAY_SHOW_GENERATION.load(Ordering::SeqCst);
        let _ = app_handle.emit_to(CAPSULE_WINDOW_LABEL, "hide-overlay", ());
        let window_clone = capsule_window.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(220));
            if OVERLAY_SHOW_GENERATION.load(Ordering::SeqCst) != scheduled_at {
                log::debug!("Skipping stale overlay hide: a newer session is showing the overlay");
                return;
            }
            OVERLAY_VISIBLE.store(false, Ordering::Relaxed);
            if let Ok(mut guard) = CURRENT_OVERLAY_STATE.lock() {
                guard.clear();
            }
            let _ = window_clone.hide();
        });
    }
}

static OVERLAY_ENABLED: AtomicBool = AtomicBool::new(false);

#[cfg(target_os = "linux")]
static LAYER_SHELL_ACTIVE: AtomicBool = AtomicBool::new(false);
#[cfg(target_os = "linux")]
static PREVIEW_LAYER_SHELL_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Update the cached overlay-enabled flag.
pub fn update_overlay_enabled_cache(enabled: bool) {
    OVERLAY_ENABLED.store(enabled, Ordering::Relaxed);
}

pub fn emit_levels(app_handle: &AppHandle, levels: &[f32]) {
    if !OVERLAY_ENABLED.load(Ordering::Relaxed) {
        return;
    }

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let last = LAST_MIC_LEVEL_EMIT.load(Ordering::Relaxed);
    if now.saturating_sub(last) < EMIT_THROTTLE_MS {
        return;
    }
    LAST_MIC_LEVEL_EMIT.store(now, Ordering::Relaxed);

    let _ = app_handle.emit_to(CAPSULE_WINDOW_LABEL, "mic-level", levels);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capsule_dimensions_are_tight_fit_without_shadow_padding() {
        assert_eq!(
            capsule_dimensions(DEACTIVATED_STATE, None),
            (CAPSULE_DEACT_SIZE, CAPSULE_DEACT_SIZE)
        );
        assert_eq!(
            capsule_dimensions("recording", None),
            (CAPSULE_PILL_WIDTH, CAPSULE_PILL_HEIGHT)
        );
        assert_eq!(
            capsule_dimensions("streaming", None),
            (CAPSULE_PILL_WIDTH, CAPSULE_PILL_HEIGHT)
        );
        assert_eq!(
            capsule_dimensions(FOCUS_COPIED_STATE, None),
            (CAPSULE_NOTICE_DEFAULT_WIDTH, CAPSULE_PILL_HEIGHT)
        );
        assert_eq!(
            capsule_dimensions(NOTICE_STATE, Some(168.0)),
            (168.0, CAPSULE_PILL_HEIGHT)
        );
        assert_eq!(
            capsule_dimensions(LIVE_NOTICE_STATE, Some(400.0)),
            (CAPSULE_NOTICE_MAX_WIDTH, CAPSULE_PILL_HEIGHT)
        );
        assert_eq!(
            capsule_dimensions(NOTICE_STATE, Some(40.0)),
            (CAPSULE_NOTICE_MIN_WIDTH, CAPSULE_PILL_HEIGHT)
        );
    }

    #[test]
    fn a_notice_keeps_live_flag_of_its_session() {
        for (session, live) in [("streaming", true), ("recording", false)] {
            assert_eq!(is_live_state(session), live);
            assert_eq!(is_live_state(notice_state(live)), live);
        }
    }

    #[test]
    fn custom_anchor_morphs_symmetrically_between_deactivated_circle_and_pill() {
        // User drags the 34x34 deactivated circle to (1200, 800).
        let anchor = custom_anchor_from_bounds(1200.0, 800.0, 34.0, 34.0);
        assert_eq!(anchor.center_x, 1217.0);
        assert_eq!(anchor.center_y, 817.0);

        // Expanding to 112x26 pill keeps the exact center (1217, 817) — zero jump!
        let (px, py) = bounds_from_custom_anchor(anchor, 112.0, 26.0, 0.0, 0.0, 1920.0, 1080.0);
        assert_eq!((px, py), (1161.0, 804.0));
        assert_eq!(px + 112.0 / 2.0, anchor.center_x);
        assert_eq!(py + 26.0 / 2.0, anchor.center_y);

        // Shrinking back to 34x34 returns to the exact original coordinates.
        let (dx, dy) = bounds_from_custom_anchor(anchor, 34.0, 34.0, 0.0, 0.0, 1920.0, 1080.0);
        assert_eq!((dx, dy), (1200.0, 800.0));
    }

    #[test]
    fn preview_places_above_bottom_capsule_and_below_top_capsule_with_gap() {
        let bottom_capsule = CapsuleBounds {
            x: 904.0,
            y: 1006.0,
            width: 112.0,
            height: 26.0,
            content_scale: 1.0,
            monitor_x: 0.0,
            monitor_y: 0.0,
            monitor_width: 1920.0,
            monitor_height: 1080.0,
            monitor_scale: 1.0,
        };
        let (px, py) =
            compute_preview_position(bottom_capsule, 240.0, 48.0, OverlayPosition::Bottom, false);
        assert_eq!(px, 840.0); // horizontally centered over capsule center (960)
        assert_eq!(py, 1006.0 - PREVIEW_GAP - 48.0);

        let top_capsule = CapsuleBounds {
            y: 18.0,
            ..bottom_capsule
        };
        let (tpx, tpy) =
            compute_preview_position(top_capsule, 240.0, 48.0, OverlayPosition::Top, false);
        assert_eq!(tpx, 840.0);
        assert_eq!(tpy, 18.0 + 26.0 + PREVIEW_GAP);
    }

    #[test]
    fn preview_flips_below_when_capsule_is_dragged_near_top_edge_and_clamps_horizontally() {
        let capsule_near_top_right = CapsuleBounds {
            x: 1800.0,
            y: 20.0,
            width: 112.0,
            height: 26.0,
            content_scale: 1.0,
            monitor_x: 0.0,
            monitor_y: 0.0,
            monitor_width: 1920.0,
            monitor_height: 1080.0,
            monitor_scale: 1.0,
        };
        let (px, py) = compute_preview_position(
            capsule_near_top_right,
            320.0,
            60.0,
            OverlayPosition::Bottom,
            true,
        );
        // Not enough room above y=20, so preview flips below the capsule.
        assert_eq!(py, 20.0 + 26.0 + PREVIEW_GAP);
        // Clamped inside monitor right edge with 8px margin.
        assert_eq!(px, 1920.0 - 320.0 - PREVIEW_MONITOR_MARGIN);
    }

    #[test]
    fn preview_aligns_edges_for_left_and_right_dock_presets() {
        let left_capsule = CapsuleBounds {
            x: 30.0,
            y: 1006.0,
            width: 112.0,
            height: 26.0,
            content_scale: 1.0,
            monitor_x: 0.0,
            monitor_y: 0.0,
            monitor_width: 1920.0,
            monitor_height: 1080.0,
            monitor_scale: 1.0,
        };
        let (lx, _) = compute_preview_position(
            left_capsule,
            260.0,
            48.0,
            OverlayPosition::BottomLeft,
            false,
        );
        assert_eq!(lx, 30.0);

        let right_capsule = CapsuleBounds {
            x: 1920.0 - 30.0 - 112.0,
            ..left_capsule
        };
        let (rx, _) = compute_preview_position(
            right_capsule,
            260.0,
            48.0,
            OverlayPosition::BottomRight,
            false,
        );
        assert_eq!(rx + 260.0, 1920.0 - 30.0);
    }

    #[test]
    fn six_grid_docked_x_aligns_left_center_and_right() {
        assert_eq!(
            docked_x(
                0.0,
                1920.0,
                CAPSULE_PILL_WIDTH,
                OVERLAY_SIDE_OFFSET,
                OverlayPosition::TopLeft
            ),
            OVERLAY_SIDE_OFFSET
        );
        assert_eq!(
            docked_x(
                0.0,
                1920.0,
                CAPSULE_PILL_WIDTH,
                OVERLAY_SIDE_OFFSET,
                OverlayPosition::Bottom
            ),
            (1920.0 - CAPSULE_PILL_WIDTH) / 2.0
        );
        assert_eq!(
            docked_x(
                0.0,
                1920.0,
                CAPSULE_PILL_WIDTH,
                OVERLAY_SIDE_OFFSET,
                OverlayPosition::BottomRight
            ),
            1920.0 - CAPSULE_PILL_WIDTH - OVERLAY_SIDE_OFFSET
        );
    }

    #[test]
    fn monitor_hit_test_uses_half_open_physical_bounds() {
        let position = PhysicalPosition::new(-2560, -200);
        let size = PhysicalSize::new(2560, 1440);

        assert!(is_mouse_within_monitor((-2560, -200), &position, &size));
        assert!(is_mouse_within_monitor((-1, 1239), &position, &size));
        assert!(!is_mouse_within_monitor((0, 0), &position, &size));
        assert!(!is_mouse_within_monitor((-1, 1240), &position, &size));
    }

    #[test]
    fn windows_overlay_bounds_support_all_six_dock_presets() {
        let monitor_position = PhysicalPosition::new(1920, 0);
        let monitor_size = PhysicalSize::new(3840, 2160);
        let scale = 1.5;

        let (lx, ty, w, h) = windows_overlay_bounds(
            monitor_position,
            monitor_size,
            scale,
            1.0,
            CAPSULE_PILL_WIDTH,
            CAPSULE_PILL_HEIGHT,
            OverlayPosition::TopLeft,
        );
        assert_eq!((w, h), (192, 39));
        assert_eq!(lx, 1920 + (OVERLAY_SIDE_OFFSET * scale).round() as i32);
        assert_eq!(ty, (OVERLAY_TOP_OFFSET * scale).round() as i32);

        let (cx, ty_center, _, _) = windows_overlay_bounds(
            monitor_position,
            monitor_size,
            scale,
            1.0,
            CAPSULE_PILL_WIDTH,
            CAPSULE_PILL_HEIGHT,
            OverlayPosition::Top,
        );
        assert_eq!(cx, 1920 + (3840 - 192) / 2);
        assert_eq!(ty_center, ty);

        let (rx_top, ty_right, _, _) = windows_overlay_bounds(
            monitor_position,
            monitor_size,
            scale,
            1.0,
            CAPSULE_PILL_WIDTH,
            CAPSULE_PILL_HEIGHT,
            OverlayPosition::TopRight,
        );
        assert_eq!(
            rx_top,
            1920 + 3840 - 192 - (OVERLAY_SIDE_OFFSET * scale).round() as i32
        );
        assert_eq!(ty_right, ty);

        let expected_by = 2160 - 39 - (OVERLAY_BOTTOM_OFFSET * scale).round() as i32;
        let (rx, by, _, _) = windows_overlay_bounds(
            monitor_position,
            monitor_size,
            scale,
            1.0,
            CAPSULE_PILL_WIDTH,
            CAPSULE_PILL_HEIGHT,
            OverlayPosition::BottomRight,
        );
        assert_eq!(rx, rx_top);
        assert_eq!(by, expected_by);
    }

    #[test]
    fn windows_acrylic_tint_uses_adaptive_obsidian_and_pearl_alpha() {
        let (r_l, g_l, b_l, a_l) = windows_acrylic_tint(true, false);
        assert!(r_l < 30 && g_l < 30 && b_l < 30);
        assert!(a_l >= 170);

        let (r_d, g_d, b_d, a_d) = windows_acrylic_tint(true, true);
        assert!(r_d > 220 && g_d > 220 && b_d > 220);
        assert!(a_d >= 190);
    }

    #[test]
    fn windows_capsule_padding_round_trips_visible_bounds_and_center() {
        let scale = 1.5;
        let (wx, wy, ww, wh) = windows_pad_capsule_rect(1000, 900, 192, 39, scale);
        assert_eq!((wx, wy, ww, wh), (979, 879, 234, 81));
        let (vx, vy, vw, vh) =
            windows_unpad_capsule_bounds(wx as f64, wy as f64, ww as f64, wh as f64, scale);
        assert_eq!((vx, vy, vw, vh), (1000.0, 900.0, 192.0, 39.0));
        assert_eq!(
            custom_anchor_from_bounds(wx as f64, wy as f64, ww as f64, wh as f64),
            custom_anchor_from_bounds(vx, vy, vw, vh)
        );
    }
}
