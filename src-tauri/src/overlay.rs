use crate::input;
use crate::notices::Notice;
use crate::settings;
use crate::settings::{OverlayPosition, OverlayStyle};
use serde::{Deserialize, Serialize};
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
use tauri::WebviewUrl;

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

// Native overlay window sizes (logical points).
//
// The overlay is split into two independent overlay windows:
//   1. `recording_overlay` (capsule): tight-fit on macOS/Linux; on Windows it
//      adds 14px symmetric transparent outer padding so CSS pill/circle arcs
//      and ambient shadows never clip, with a cursor hit watcher toggling
//      OS click-through (`WS_EX_TRANSPARENT`) outside the visible capsule.
//   2. `recording_preview` (detached live-preview bubble): permanently 100%
//      click-through, positioned 8px above/below the capsule. On Windows it
//      keeps a fixed full-capacity transparent HWND so CSS grows the bubble
//      at 60fps without per-token WebView2 swapchain resize lag.
//
// On Windows these logical dimensions are multiplied by `scale * text_scale`
// (see `windows_text_scale_factor`), which WebView2 applies as a document zoom.
const CAPSULE_PILL_WIDTH: f64 = 128.0;
const CAPSULE_PILL_HEIGHT: f64 = 26.0;
const CAPSULE_DEACT_SIZE: f64 = CAPSULE_PILL_HEIGHT;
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
/// Symmetric transparent outer padding (logical px on each side) for fixed
/// preview stages (Windows & macOS) so CSS rounded corners and soft shadows
/// never clip while morphing at 60fps.
#[cfg(any(test, target_os = "macos"))]
const PREVIEW_FIXED_STAGE_OUTER_PAD: f64 = 14.0;
/// Delay before tightening the OS capsule window after notifying the frontend
/// of a narrowing transition (`pill -> deactivated`, `notice -> pill/deactivated`)
/// so the 240ms CSS width morph completes with zero clipping or jump.
const CAPSULE_SHRINK_SETTLE_MS: u64 = 260;
/// Delay before hiding the OS preview stage after notifying the frontend so
/// its 140ms CSS exit fade completes without clipping.
const PREVIEW_EXIT_FADE_MS: u64 = 160;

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

/// Returns true when the visible capsule window is narrowing at equal height
/// (e.g. `128x26` pill -> `26x26` deactivated circle) so we should keep the
/// wider OS window open while CSS morphs, then tighten after `CAPSULE_SHRINK_SETTLE_MS`.
fn should_defer_capsule_shrink(
    already_visible: bool,
    current_window_size: Option<(f64, f64)>,
    target_width: f64,
    target_height: f64,
) -> bool {
    if !already_visible {
        return false;
    }
    match current_window_size {
        Some((cur_w, cur_h)) => target_width + 0.5 < cur_w && (target_height - cur_h).abs() < 0.5,
        None => false,
    }
}

/// Horizontal alignment of the CSS capsule inside its OS window so shrinking
/// and expanding keep the anchored edge (or custom drag center) rock-steady.
fn capsule_horizontal_alignment(
    overlay_position: OverlayPosition,
    is_custom: bool,
) -> PreviewHorizontalPlacement {
    if is_custom {
        return PreviewHorizontalPlacement::Center;
    }
    match overlay_position {
        OverlayPosition::TopLeft | OverlayPosition::BottomLeft => PreviewHorizontalPlacement::Left,
        OverlayPosition::TopRight | OverlayPosition::BottomRight => {
            PreviewHorizontalPlacement::Right
        }
        OverlayPosition::Top | OverlayPosition::Bottom => PreviewHorizontalPlacement::Center,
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
    /// Vertical center of the user-dragged capsule so `26x26 <-> 128x26`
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
enum PreviewVerticalPlacement {
    Above,
    Below,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
enum PreviewHorizontalPlacement {
    Left,
    Center,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
struct PreviewPlacementPayload {
    vertical: PreviewVerticalPlacement,
    horizontal: PreviewHorizontalPlacement,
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

/// Current logical `(width, height)` of the OS capsule window (excluding outer
/// shadow padding), used to coordinate smooth deferred shrinking.
static CURRENT_CAPSULE_WINDOW_SIZE: Mutex<Option<(f64, f64)>> = Mutex::new(None);

/// Last emitted capsule horizontal alignment (`left` / `center` / `right`).
static LAST_CAPSULE_ALIGNMENT: Mutex<Option<PreviewHorizontalPlacement>> = Mutex::new(None);

/// True while a deferred capsule shrink tighten timer is in flight (the OS
/// window is still wider than the visible CSS capsule).
static CAPSULE_SHRINK_IN_FLIGHT: AtomicBool = AtomicBool::new(false);

fn emit_capsule_alignment(app_handle: &AppHandle, force: bool) {
    let overlay_position = settings::get_settings(app_handle).overlay_position;
    let is_custom = CUSTOM_OVERLAY_ANCHOR.lock().ok().and_then(|g| *g).is_some();
    let alignment = capsule_horizontal_alignment(overlay_position, is_custom);
    let prev = LAST_CAPSULE_ALIGNMENT.lock().ok().and_then(|g| *g);
    if force || prev != Some(alignment) {
        if let Ok(mut guard) = LAST_CAPSULE_ALIGNMENT.lock() {
            *guard = Some(alignment);
        }
        let _ = app_handle.emit_to(CAPSULE_WINDOW_LABEL, "overlay-capsule-alignment", alignment);
    }
}

/// Computes the visible horizontal center of a capsule inside a wider OS window
/// during a deferred shrink so mid-morph dragging never jumps horizontally.
fn visible_center_during_shrink(
    win_x: f64,
    win_w: f64,
    pad: f64,
    target_w: f64,
    alignment: PreviewHorizontalPlacement,
) -> f64 {
    match alignment {
        PreviewHorizontalPlacement::Left => win_x + pad + target_w / 2.0,
        PreviewHorizontalPlacement::Right => win_x + win_w - pad - target_w / 2.0,
        PreviewHorizontalPlacement::Center => win_x + win_w / 2.0,
    }
}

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
const WINDOWS_OVERLAY_MODE_COMPACT: u8 = 0;
#[cfg(target_os = "windows")]
const WINDOWS_OVERLAY_MODE_DEACTIVATED: u8 = 1;
#[cfg(target_os = "windows")]
const WINDOWS_OVERLAY_MODE_WIDE: u8 = 2;

#[cfg(target_os = "windows")]
static WINDOWS_OVERLAY_MODE: AtomicU8 = AtomicU8::new(WINDOWS_OVERLAY_MODE_COMPACT);

#[cfg(target_os = "windows")]
const WINDOWS_CURSOR_POLL_MS: u64 = 25;
#[cfg(target_os = "windows")]
const WINDOWS_CURSOR_IDLE_POLL_MS: u64 = 120;
#[cfg(target_os = "windows")]
const WINDOWS_DRAG_GRACE_MS: u64 = 250;
#[cfg(any(test, target_os = "windows"))]
#[allow(dead_code)]
const WINDOWS_CAPSULE_HIT_SLACK: f64 = 2.0;

#[cfg(target_os = "windows")]
static WINDOWS_CAPSULE_CLICK_THROUGH: AtomicBool = AtomicBool::new(true);
#[cfg(target_os = "windows")]
static WINDOWS_HIT_WATCHER_STARTED: AtomicBool = AtomicBool::new(false);
#[cfg(target_os = "windows")]
static LAST_USER_DRAG_MS: AtomicU64 = AtomicU64::new(0);
#[cfg(target_os = "windows")]
static WINDOWS_PREVIEW_VISIBLE: AtomicBool = AtomicBool::new(false);
#[cfg(target_os = "windows")]
static LAST_WINDOWS_PREVIEW_STATE: Mutex<Option<(i32, i32, i32, i32, PreviewPlacementPayload)>> =
    Mutex::new(None);

#[cfg(target_os = "macos")]
static MACOS_PREVIEW_VISIBLE: AtomicBool = AtomicBool::new(false);
#[cfg(target_os = "macos")]
static LAST_MACOS_PREVIEW_STATE: Mutex<Option<(i32, i32, i32, i32, PreviewPlacementPayload)>> =
    Mutex::new(None);

/// Generation counter bumped whenever the preview stage is shown so stale
/// delayed hides from a previous fade-out never clobber a newly opened session.
static PREVIEW_SHOW_GENERATION: AtomicU64 = AtomicU64::new(0);

/// Exact rounded-capsule (stadium / circle) hit test against the visible
/// Windows capsule bounds (physical pixels), with a tiny grab slack so users
/// can drag easily while the 14px transparent outer padding stays click-through.
#[cfg(any(test, target_os = "windows"))]
#[allow(dead_code)]
fn point_in_capsule_bounds(px: f64, py: f64, bounds: CapsuleBounds) -> bool {
    let slack = WINDOWS_CAPSULE_HIT_SLACK * bounds.content_scale;
    let left = bounds.x - slack;
    let top = bounds.y - slack;
    let width = bounds.width + slack * 2.0;
    let height = bounds.height + slack * 2.0;
    if px < left || px > left + width || py < top || py > top + height {
        return false;
    }
    let radius = (width.min(height) / 2.0).max(1.0);
    let cy = top + height / 2.0;
    let left_cx = left + radius;
    let right_cx = left + width - radius;
    let clamped_cx = px.clamp(left_cx, right_cx);
    let dx = px - clamped_cx;
    let dy = py - cy;
    dx * dx + dy * dy <= radius * radius
}

#[cfg(target_os = "windows")]
fn set_windows_capsule_click_through(
    capsule_window: &tauri::webview::WebviewWindow,
    click_through: bool,
) {
    WINDOWS_CAPSULE_CLICK_THROUGH.store(click_through, Ordering::SeqCst);
    let _ = capsule_window.set_ignore_cursor_events(click_through);
    apply_windows_noactivate(capsule_window, click_through);
}

#[cfg(target_os = "windows")]
fn should_windows_capsule_click_through(app_handle: &AppHandle) -> bool {
    let in_drag_grace = now_millis().saturating_sub(LAST_USER_DRAG_MS.load(Ordering::Relaxed))
        < WINDOWS_DRAG_GRACE_MS;
    if in_drag_grace {
        return false;
    }
    let bounds = CURRENT_CAPSULE_BOUNDS.lock().ok().and_then(|g| *g);
    if let Some(bounds) = bounds {
        if let Some((mx, my)) = input::get_cursor_position(app_handle) {
            return !point_in_capsule_bounds(mx as f64, my as f64, bounds);
        }
    }
    true
}

#[cfg(target_os = "windows")]
fn ensure_windows_capsule_hit_watcher(app_handle: &AppHandle) {
    if WINDOWS_HIT_WATCHER_STARTED
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }

    let handle = app_handle.clone();
    std::thread::spawn(move || loop {
        if !OVERLAY_VISIBLE.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(WINDOWS_CURSOR_IDLE_POLL_MS));
            continue;
        }

        let should_click_through = should_windows_capsule_click_through(&handle);
        if should_click_through != WINDOWS_CAPSULE_CLICK_THROUGH.load(Ordering::SeqCst) {
            WINDOWS_CAPSULE_CLICK_THROUGH.store(should_click_through, Ordering::SeqCst);
            let h = handle.clone();
            let _ = handle.run_on_main_thread(move || {
                if let Some(window) = h.get_webview_window(CAPSULE_WINDOW_LABEL) {
                    let current = WINDOWS_CAPSULE_CLICK_THROUGH.load(Ordering::SeqCst);
                    set_windows_capsule_click_through(&window, current);
                }
            });
        }

        std::thread::sleep(Duration::from_millis(WINDOWS_CURSOR_POLL_MS));
    });
}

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

/// Computes `(x, y, placement)` for the detached preview window relative to the
/// capsule's current bounds, keeping a clean `PREVIEW_GAP` between them,
/// flipping above or below automatically if the capsule is dragged close to a
/// monitor edge, and clamping horizontally within the monitor.
///
/// The returned `PreviewPlacementPayload` reports the actual resolved vertical
/// side (`above` / `below`) and horizontal alignment (`left` / `center` / `right`)
/// so the fixed-size Windows preview WebView anchors its bubble flush against
/// the capsule even after dragging or edge auto-flipping.
fn compute_preview_placement(
    capsule: CapsuleBounds,
    preview_width: f64,
    preview_height: f64,
    overlay_position: OverlayPosition,
    is_custom_dragged: bool,
) -> (f64, f64, PreviewPlacementPayload) {
    let gap = PREVIEW_GAP * capsule.content_scale;
    let margin = PREVIEW_MONITOR_MARGIN * capsule.monitor_scale;

    let (raw_x, base_horizontal) =
        if is_custom_dragged || (!overlay_position.is_left() && !overlay_position.is_right()) {
            (
                capsule.x + (capsule.width - preview_width) / 2.0,
                PreviewHorizontalPlacement::Center,
            )
        } else if overlay_position.is_left() {
            (capsule.x, PreviewHorizontalPlacement::Left)
        } else {
            (
                capsule.x + capsule.width - preview_width,
                PreviewHorizontalPlacement::Right,
            )
        };

    let min_x = capsule.monitor_x + margin;
    let max_x = (capsule.monitor_x + capsule.monitor_width - preview_width - margin).max(min_x);
    let x = raw_x.clamp(min_x, max_x);

    let horizontal = if base_horizontal == PreviewHorizontalPlacement::Center {
        if raw_x < min_x - 1.0 {
            PreviewHorizontalPlacement::Left
        } else if raw_x > max_x + 1.0 {
            PreviewHorizontalPlacement::Right
        } else {
            PreviewHorizontalPlacement::Center
        }
    } else {
        base_horizontal
    };

    let above_y = capsule.y - gap - preview_height;
    let below_y = capsule.y + capsule.height + gap;
    let min_y = capsule.monitor_y + margin;
    let max_y = (capsule.monitor_y + capsule.monitor_height - preview_height - margin).max(min_y);

    let prefer_below = overlay_position.is_top();
    let (raw_y, vertical) = if prefer_below {
        if below_y + preview_height <= capsule.monitor_y + capsule.monitor_height - margin {
            (below_y, PreviewVerticalPlacement::Below)
        } else if above_y >= min_y {
            (above_y, PreviewVerticalPlacement::Above)
        } else {
            (below_y, PreviewVerticalPlacement::Below)
        }
    } else if above_y >= min_y {
        (above_y, PreviewVerticalPlacement::Above)
    } else if below_y + preview_height <= capsule.monitor_y + capsule.monitor_height - margin {
        (below_y, PreviewVerticalPlacement::Below)
    } else {
        (above_y, PreviewVerticalPlacement::Above)
    };

    (
        x,
        raw_y.clamp(min_y, max_y),
        PreviewPlacementPayload {
            vertical,
            horizontal,
        },
    )
}

#[cfg(any(test, not(any(target_os = "windows", target_os = "macos"))))]
fn compute_preview_position(
    capsule: CapsuleBounds,
    preview_width: f64,
    preview_height: f64,
    overlay_position: OverlayPosition,
    is_custom_dragged: bool,
) -> (f64, f64) {
    let (x, y, _) = compute_preview_placement(
        capsule,
        preview_width,
        preview_height,
        overlay_position,
        is_custom_dragged,
    );
    (x, y)
}

/// Computes the fixed full-capacity transparent stage rect `(x, y, width, height)`
/// (including `PREVIEW_FIXED_STAGE_OUTER_PAD` on all four sides) and resolved
/// bubble alignment for macOS (and unit tests).
#[cfg(any(test, target_os = "macos"))]
fn compute_fixed_stage_preview_rect(
    capsule: CapsuleBounds,
    overlay_position: OverlayPosition,
    is_custom_dragged: bool,
) -> (f64, f64, f64, f64, PreviewPlacementPayload) {
    let (px, py, placement) = compute_preview_placement(
        capsule,
        PREVIEW_MAX_WIDTH,
        PREVIEW_MAX_HEIGHT,
        overlay_position,
        is_custom_dragged,
    );
    let pad = PREVIEW_FIXED_STAGE_OUTER_PAD;
    (
        px - pad,
        py - pad,
        PREVIEW_MAX_WIDTH + pad * 2.0,
        PREVIEW_MAX_HEIGHT + pad * 2.0,
        placement,
    )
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

/// Disables DWM's rectangular border and corner rounding on transparent
/// Windows overlay HWNDs so WebView2's transparent compositor and CSS
/// `border-radius` + ambient shadow render cleanly without clipping or lag.
#[cfg(target_os = "windows")]
unsafe fn disable_windows_dwm_border(hwnd: windows::Win32::Foundation::HWND) {
    const DWMWA_WINDOW_CORNER_PREFERENCE: u32 = 33;
    const DWMWCP_DONOTROUND: u32 = 1;
    const DWMWA_BORDER_COLOR: u32 = 34;
    const DWMWA_COLOR_NONE: u32 = 0xFFFFFFFE;

    let _ = set_windows_dwm_u32(hwnd, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_DONOTROUND);
    let _ = set_windows_dwm_u32(hwnd, DWMWA_BORDER_COLOR, DWMWA_COLOR_NONE);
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
fn force_window_topmost(window: &tauri::webview::WebviewWindow) {
    use windows::Win32::UI::WindowsAndMessaging::{
        SetWindowPos, HWND_TOPMOST, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE,
        SWP_SHOWWINDOW,
    };

    let win = window.clone();
    let _ = window.run_on_main_thread(move || {
        if let Ok(hwnd) = win.hwnd() {
            unsafe {
                // Read the latest desired state inside the main-thread closure so a
                // cursor watcher update queued after show cannot be overwritten by a
                // stale captured value.
                let click_through = WINDOWS_CAPSULE_CLICK_THROUGH.load(Ordering::SeqCst);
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

    let was_shrinking = CAPSULE_SHRINK_IN_FLIGHT.swap(false, Ordering::SeqCst);
    let prev_alignment = LAST_CAPSULE_ALIGNMENT
        .lock()
        .ok()
        .and_then(|g| *g)
        .unwrap_or(PreviewHorizontalPlacement::Center);

    let anchor = if was_shrinking {
        let current_state = CURRENT_OVERLAY_STATE
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let measured_wide = MEASURED_WIDE_CAPSULE_WIDTH.lock().ok().and_then(|g| *g);
        let (target_w, _) = capsule_dimensions(&current_state, measured_wide);
        #[cfg(target_os = "windows")]
        let pad = (WINDOWS_CAPSULE_OUTER_PAD * content_scale).round();
        #[cfg(not(target_os = "windows"))]
        let pad = 0.0;
        let scaled_target_w = target_w * content_scale;
        CustomCapsuleAnchor {
            center_x: visible_center_during_shrink(gx, gw, pad, scaled_target_w, prev_alignment),
            center_y: gy + gh / 2.0,
        }
    } else {
        custom_anchor_from_bounds(gx, gy, gw, gh)
    };

    #[cfg(target_os = "windows")]
    LAST_USER_DRAG_MS.store(now_millis(), Ordering::Relaxed);
    if let Ok(mut guard) = CUSTOM_OVERLAY_ANCHOR.lock() {
        *guard = Some(anchor);
    }
    emit_capsule_alignment(app_handle, false);
    if let Ok(mut last_pos) = LAST_PROGRAMMATIC_POS.lock() {
        *last_pos = None;
    }

    if was_shrinking {
        // Cancel the pre-drag tighten timer and schedule a fresh tighten around
        // the newly dragged anchor once dragging settles.
        let generation = OVERLAY_SHOW_GENERATION.fetch_add(1, Ordering::SeqCst) + 1;
        let current_state = CURRENT_OVERLAY_STATE
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let measured_wide = MEASURED_WIDE_CAPSULE_WIDTH.lock().ok().and_then(|g| *g);
        let (tw, th) = capsule_dimensions(&current_state, measured_wide);
        schedule_capsule_tighten(app_handle, generation, tw, th);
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
        let top_offset =
            (OVERLAY_TOP_OFFSET * scale).max(WINDOWS_CAPSULE_OUTER_PAD * content_scale);
        (monitor_position.y as f64 + top_offset).round() as i32
    } else {
        (monitor_position.y as f64 + monitor_size.height as f64
            - height as f64
            - OVERLAY_BOTTOM_OFFSET * scale)
            .round() as i32
    };

    (x, y, width, height)
}

/// Computes the target visible `CapsuleBounds` on Windows for a given logical
/// capsule size without touching the HWND.
#[cfg(target_os = "windows")]
fn compute_windows_capsule_bounds(
    app_handle: &AppHandle,
    logical_width: f64,
    logical_height: f64,
) -> Result<(CapsuleBounds, f64), String> {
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

    Ok((
        CapsuleBounds {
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
        },
        text_scale,
    ))
}

/// Moves, sizes, and disables DWM borders on the transparent Windows capsule
/// HWND in one native `SetWindowPos` call.
#[cfg(target_os = "windows")]
fn place_windows_capsule(
    app_handle: &AppHandle,
    capsule_window: &tauri::webview::WebviewWindow,
    logical_width: f64,
    logical_height: f64,
) -> Result<CapsuleBounds, String> {
    use windows::Win32::UI::WindowsAndMessaging::{SetWindowPos, SWP_NOACTIVATE, SWP_NOZORDER};

    let (bounds, text_scale) =
        compute_windows_capsule_bounds(app_handle, logical_width, logical_height)?;
    let hwnd = capsule_window
        .hwnd()
        .map_err(|error| format!("failed to get capsule window handle: {error}"))?;

    let (win_x, win_y, win_w, win_h) = windows_pad_capsule_rect(
        bounds.x as i32,
        bounds.y as i32,
        bounds.width as i32,
        bounds.height as i32,
        bounds.content_scale,
    );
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
        disable_windows_dwm_border(hwnd);
    }

    if let Ok(mut guard) = CURRENT_CAPSULE_BOUNDS.lock() {
        *guard = Some(bounds);
    }
    if let Ok(mut guard) = CURRENT_CAPSULE_WINDOW_SIZE.lock() {
        *guard = Some((logical_width, logical_height));
    }

    log::debug!(
        "windows capsule bounds: x={} y={} width={} height={} scale={} text_scale={}",
        bounds.x as i32,
        bounds.y as i32,
        bounds.width as i32,
        bounds.height as i32,
        bounds.monitor_scale,
        text_scale
    );
    Ok(bounds)
}

/// Computes and stores the target visible `CapsuleBounds` on Windows without
/// resizing the HWND yet (used during deferred shrink morphs so cursor hit
/// testing and preview anchoring update immediately while CSS finishes shrinking).
#[cfg(target_os = "windows")]
fn update_windows_capsule_bounds_only(
    app_handle: &AppHandle,
    logical_width: f64,
    logical_height: f64,
) -> Option<CapsuleBounds> {
    let (bounds, _) =
        compute_windows_capsule_bounds(app_handle, logical_width, logical_height).ok()?;
    if let Ok(mut guard) = CURRENT_CAPSULE_BOUNDS.lock() {
        *guard = Some(bounds);
    }
    Some(bounds)
}

/// Sizes and positions the tight-fit capsule window on macOS and non-layer-shell
/// Linux, recording visible bounds and logical window size.
#[cfg(not(target_os = "windows"))]
fn place_non_windows_capsule(
    app_handle: &AppHandle,
    capsule_window: &tauri::webview::WebviewWindow,
    width: f64,
    height: f64,
) -> Option<CapsuleBounds> {
    let bounds = calculate_capsule_position(app_handle, width, height)?;

    let _move_guard = ProgrammaticMoveGuard::new();
    let scale = capsule_window.scale_factor().unwrap_or(1.0);
    if let Ok(mut last_pos) = LAST_PROGRAMMATIC_POS.lock() {
        *last_pos = Some((
            (bounds.x * scale).round() as i32,
            (bounds.y * scale).round() as i32,
        ));
    }
    let _ = capsule_window.set_size(tauri::Size::Logical(tauri::LogicalSize { width, height }));
    let _ = capsule_window.set_position(tauri::Position::Logical(tauri::LogicalPosition {
        x: bounds.x,
        y: bounds.y,
    }));
    if let Ok(mut guard) = CURRENT_CAPSULE_BOUNDS.lock() {
        *guard = Some(bounds);
    }
    if let Ok(mut guard) = CURRENT_CAPSULE_WINDOW_SIZE.lock() {
        *guard = Some((width, height));
    }
    Some(bounds)
}

/// Schedules tightening the OS capsule window after `CAPSULE_SHRINK_SETTLE_MS`
/// once the 240ms CSS width morph has finished, guarded by `generation`.
fn schedule_capsule_tighten(app_handle: &AppHandle, generation: u64, width: f64, height: f64) {
    CAPSULE_SHRINK_IN_FLIGHT.store(true, Ordering::SeqCst);
    let handle = app_handle.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(CAPSULE_SHRINK_SETTLE_MS));
        if OVERLAY_SHOW_GENERATION.load(Ordering::SeqCst) != generation
            || !OVERLAY_VISIBLE.load(Ordering::Relaxed)
        {
            return;
        }
        let h = handle.clone();
        let _ = handle.run_on_main_thread(move || {
            if OVERLAY_SHOW_GENERATION.load(Ordering::SeqCst) != generation
                || !OVERLAY_VISIBLE.load(Ordering::Relaxed)
            {
                return;
            }
            CAPSULE_SHRINK_IN_FLIGHT.store(false, Ordering::SeqCst);
            let Some(win) = h.get_webview_window(CAPSULE_WINDOW_LABEL) else {
                return;
            };
            #[cfg(target_os = "linux")]
            if LAYER_SHELL_ACTIVE.load(Ordering::SeqCst) {
                let pos = settings::get_settings(&h).overlay_position;
                if let Ok(gtk_window) = win.gtk_window() {
                    configure_layer_shell_surface(&gtk_window, pos, width, height, 0.0);
                }
                if let Ok(mut guard) = CURRENT_CAPSULE_WINDOW_SIZE.lock() {
                    *guard = Some((width, height));
                }
                return;
            }
            #[cfg(target_os = "windows")]
            {
                if let Err(error) = place_windows_capsule(&h, &win, width, height) {
                    log::error!("Failed to tighten recording capsule: {error}");
                } else {
                    let click_through = should_windows_capsule_click_through(&h);
                    set_windows_capsule_click_through(&win, click_through);
                }
            }
            #[cfg(not(target_os = "windows"))]
            {
                let _ = place_non_windows_capsule(&h, &win, width, height);
            }
            let current_state = CURRENT_OVERLAY_STATE
                .lock()
                .map(|g| g.clone())
                .unwrap_or_default();
            if is_live_state(&current_state) {
                reposition_preview_if_visible(&h);
            }
        });
    });
}

/// Positions the fixed-size transparent click-through preview HWND relative to
/// the visible capsule bounds, synchronizes the resolved bubble alignment with
/// the frontend, and synchronously asserts `HWND_TOPMOST` without stealing
/// focus. Keeping the Windows preview HWND at full `(PREVIEW_MAX_WIDTH x
/// PREVIEW_MAX_HEIGHT) + outer pad` eliminates per-token WebView2 swapchain
/// resize lag / single-char clipping while CSS `fit-content` grows the bubble.
#[cfg(target_os = "windows")]
fn place_windows_preview(
    app_handle: &AppHandle,
    preview_window: &tauri::webview::WebviewWindow,
    capsule: CapsuleBounds,
) -> Result<(), String> {
    use windows::Win32::UI::WindowsAndMessaging::{
        SetWindowPos, HWND_TOPMOST, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_SHOWWINDOW,
    };

    let overlay_position = settings::get_settings(app_handle).overlay_position;
    let is_custom = CUSTOM_OVERLAY_ANCHOR.lock().ok().and_then(|g| *g).is_some();

    let vis_w = (PREVIEW_MAX_WIDTH * capsule.content_scale).round().max(1.0) as i32;
    let vis_h = (PREVIEW_MAX_HEIGHT * capsule.content_scale)
        .round()
        .max(1.0) as i32;
    let (px, py, placement) = compute_preview_placement(
        capsule,
        vis_w as f64,
        vis_h as f64,
        overlay_position,
        is_custom,
    );
    let (win_x, win_y, win_w, win_h) = windows_pad_capsule_rect(
        px.round() as i32,
        py.round() as i32,
        vis_w,
        vis_h,
        capsule.content_scale,
    );

    let next_state = (win_x, win_y, win_w, win_h, placement);
    let prev_state = LAST_WINDOWS_PREVIEW_STATE.lock().ok().and_then(|g| *g);
    let already_shown = WINDOWS_PREVIEW_VISIBLE.load(Ordering::SeqCst);
    if already_shown && prev_state == Some(next_state) {
        return Ok(());
    }

    if prev_state.map(|(_, _, _, _, p)| p) != Some(placement) {
        let _ = app_handle.emit_to(PREVIEW_WINDOW_LABEL, "overlay-preview-placement", placement);
    }

    let hwnd = preview_window
        .hwnd()
        .map_err(|error| format!("failed to get preview window handle: {error}"))?;

    // Show directly via Win32 `SetWindowPos(..., SWP_NOACTIVATE | SWP_SHOWWINDOW)`
    // instead of `preview_window.show()` so `tao` never calls `ShowWindow(SW_SHOW)`
    // or clobbers `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`. `hide_preview_on_main`
    // pairs this with an explicit `ShowWindow(hwnd, SW_HIDE)` so hiding never
    // becomes a no-op when `tao`'s cached `WindowFlags::VISIBLE` stays `false`.
    unsafe {
        let mut flags = SWP_NOACTIVATE | SWP_SHOWWINDOW;
        if ensure_windows_noactivate_hwnd(hwnd, true) {
            flags |= SWP_FRAMECHANGED;
        }
        SetWindowPos(hwnd, Some(HWND_TOPMOST), win_x, win_y, win_w, win_h, flags)
            .map_err(|error| format!("failed to set preview bounds: {error}"))?;
        disable_windows_dwm_border(hwnd);
    }
    WINDOWS_PREVIEW_VISIBLE.store(true, Ordering::SeqCst);
    if let Ok(mut guard) = LAST_WINDOWS_PREVIEW_STATE.lock() {
        *guard = Some(next_state);
    }
    Ok(())
}

/// Positions the fixed full-capacity transparent click-through preview panel
/// on macOS relative to the capsule, syncs resolved bubble alignment to the
/// frontend, and deduplicates native `set_size`/`set_position` calls so CSS
/// morphs the bubble smoothly at 60fps without per-token NSWindow resizing.
#[cfg(target_os = "macos")]
fn place_macos_preview(
    app_handle: &AppHandle,
    preview_window: &tauri::webview::WebviewWindow,
    capsule: CapsuleBounds,
) {
    let overlay_position = settings::get_settings(app_handle).overlay_position;
    let is_custom = CUSTOM_OVERLAY_ANCHOR.lock().ok().and_then(|g| *g).is_some();

    let (stage_x, stage_y, stage_w, stage_h, placement) =
        compute_fixed_stage_preview_rect(capsule, overlay_position, is_custom);

    let next_state = (
        stage_x.round() as i32,
        stage_y.round() as i32,
        stage_w.round() as i32,
        stage_h.round() as i32,
        placement,
    );
    let prev_state = LAST_MACOS_PREVIEW_STATE.lock().ok().and_then(|g| *g);
    let already_shown = MACOS_PREVIEW_VISIBLE.load(Ordering::SeqCst);
    if already_shown && prev_state == Some(next_state) {
        return;
    }

    if prev_state.map(|(_, _, _, _, p)| p) != Some(placement) {
        let _ = app_handle.emit_to(PREVIEW_WINDOW_LABEL, "overlay-preview-placement", placement);
    }

    let size_changed = prev_state
        .map(|(_, _, w, h, _)| w != next_state.2 || h != next_state.3)
        .unwrap_or(true);
    if size_changed {
        let _ = preview_window.set_size(tauri::Size::Logical(tauri::LogicalSize {
            width: stage_w,
            height: stage_h,
        }));
    }
    let _ = preview_window.set_position(tauri::Position::Logical(tauri::LogicalPosition {
        x: stage_x,
        y: stage_y,
    }));
    let _ = preview_window.set_ignore_cursor_events(true);
    if !already_shown {
        let _ = preview_window.show();
    }
    MACOS_PREVIEW_VISIBLE.store(true, Ordering::SeqCst);
    if let Ok(mut guard) = LAST_MACOS_PREVIEW_STATE.lock() {
        *guard = Some(next_state);
    }
}

/// Immediately hides the detached preview window and clears its active layout.
fn hide_preview_on_main(app_handle: &AppHandle) {
    if let Ok(mut layout) = PREVIEW_LAYOUT.lock() {
        layout.visible = false;
    }
    #[cfg(target_os = "windows")]
    {
        WINDOWS_PREVIEW_VISIBLE.store(false, Ordering::SeqCst);
        if let Ok(mut guard) = LAST_WINDOWS_PREVIEW_STATE.lock() {
            *guard = None;
        }
    }
    #[cfg(target_os = "macos")]
    {
        MACOS_PREVIEW_VISIBLE.store(false, Ordering::SeqCst);
        if let Ok(mut guard) = LAST_MACOS_PREVIEW_STATE.lock() {
            *guard = None;
        }
    }
    if let Some(preview_window) = app_handle.get_webview_window(PREVIEW_WINDOW_LABEL) {
        let _ = preview_window.hide();
        #[cfg(target_os = "windows")]
        if let Ok(hwnd) = preview_window.hwnd() {
            use windows::Win32::UI::WindowsAndMessaging::{ShowWindow, SW_HIDE};
            unsafe {
                let _ = ShowWindow(hwnd, SW_HIDE);
            }
        }
    }
}

/// Schedules hiding the preview OS window after `PREVIEW_EXIT_FADE_MS` so the
/// frontend CSS exit animation finishes cleanly. Stale hides are skipped if a
/// new preview session starts in the meantime.
fn schedule_preview_hide(app_handle: &AppHandle) {
    let scheduled_at = PREVIEW_SHOW_GENERATION.load(Ordering::SeqCst);
    let handle = app_handle.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(PREVIEW_EXIT_FADE_MS));
        if PREVIEW_SHOW_GENERATION.load(Ordering::SeqCst) != scheduled_at
            || OVERLAY_SESSION_LIVE.load(Ordering::SeqCst)
        {
            return;
        }
        let h = handle.clone();
        let _ = handle.run_on_main_thread(move || {
            if PREVIEW_SHOW_GENERATION.load(Ordering::SeqCst) != scheduled_at
                || OVERLAY_SESSION_LIVE.load(Ordering::SeqCst)
            {
                return;
            }
            hide_preview_on_main(&h);
        });
    });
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

    PREVIEW_SHOW_GENERATION.fetch_add(1, Ordering::SeqCst);

    #[cfg(target_os = "windows")]
    {
        let _ = (clamped_w, clamped_h);
        if let Err(error) = place_windows_preview(app_handle, &preview_window, capsule) {
            log::error!("Failed to place preview overlay: {error}");
        }
    }

    #[cfg(target_os = "macos")]
    {
        let _ = (clamped_w, clamped_h);
        place_macos_preview(app_handle, &preview_window, capsule);
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        let was_visible = preview_window.is_visible().unwrap_or(false);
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
    if !OVERLAY_SESSION_LIVE.load(Ordering::SeqCst) {
        return;
    }
    #[cfg(target_os = "windows")]
    {
        if !layout.visible && !WINDOWS_PREVIEW_VISIBLE.load(Ordering::SeqCst) {
            return;
        }
        let handle = app_handle.clone();
        let _ = app_handle.run_on_main_thread(move || {
            if !OVERLAY_VISIBLE.load(Ordering::Relaxed)
                || !OVERLAY_SESSION_LIVE.load(Ordering::SeqCst)
            {
                return;
            }
            if let (Some(preview_window), Some(capsule)) = (
                handle.get_webview_window(PREVIEW_WINDOW_LABEL),
                CURRENT_CAPSULE_BOUNDS.lock().ok().and_then(|g| *g),
            ) {
                if let Err(error) = place_windows_preview(&handle, &preview_window, capsule) {
                    log::error!("Failed to reposition preview overlay: {error}");
                }
            }
        });
        return;
    }
    #[cfg(target_os = "macos")]
    {
        if !layout.visible && !MACOS_PREVIEW_VISIBLE.load(Ordering::SeqCst) {
            return;
        }
        let handle = app_handle.clone();
        let _ = app_handle.run_on_main_thread(move || {
            if !OVERLAY_VISIBLE.load(Ordering::Relaxed)
                || !OVERLAY_SESSION_LIVE.load(Ordering::SeqCst)
            {
                return;
            }
            if let (Some(preview_window), Some(capsule)) = (
                handle.get_webview_window(PREVIEW_WINDOW_LABEL),
                CURRENT_CAPSULE_BOUNDS.lock().ok().and_then(|g| *g),
            ) {
                place_macos_preview(&handle, &preview_window, capsule);
            }
        });
        return;
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if !layout.visible {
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
        if let Ok(mut guard) = CURRENT_CAPSULE_WINDOW_SIZE.lock() {
            *guard = Some((width, height));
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
        if place_non_windows_capsule(app_handle, &capsule_window, width, height).is_some() {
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
            #[cfg(not(target_os = "windows"))]
            {
                // Tight-fit with zero padding on macOS/Linux, so it stays
                // directly draggable without stealing focus.
                let _ = window.set_ignore_cursor_events(false);
            }

            #[cfg(target_os = "windows")]
            {
                // Windows capsule has 14px transparent outer padding, so start
                // click-through and let the cursor hit watcher unlock dragging
                // only while the pointer is inside the visible capsule shape.
                set_windows_capsule_click_through(&window, true);
                ensure_windows_capsule_hit_watcher(app_handle);
                if let Ok(hwnd) = window.hwnd() {
                    unsafe { disable_windows_dwm_border(hwnd) };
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
    // Permanently 100% OS-level click-through. On Windows it stays at a fixed
    // full-capacity transparent size with 14px outer shadow padding so CSS
    // grows the bubble at 60fps without per-token HWND/WebView2 resize lag.
    let mut preview_builder = WebviewWindowBuilder::new(
        app_handle,
        PREVIEW_WINDOW_LABEL,
        tauri::WebviewUrl::App("src/overlay/index.html".into()),
    )
    .title("Recording Preview")
    .resizable(resizable)
    .inner_size(
        {
            #[cfg(target_os = "windows")]
            {
                PREVIEW_MAX_WIDTH + WINDOWS_CAPSULE_OUTER_PAD * 2.0
            }
            #[cfg(not(target_os = "windows"))]
            {
                PREVIEW_MAX_WIDTH
            }
        },
        {
            #[cfg(target_os = "windows")]
            {
                PREVIEW_MAX_HEIGHT + WINDOWS_CAPSULE_OUTER_PAD * 2.0
            }
            #[cfg(not(target_os = "windows"))]
            {
                PREVIEW_MAX_HEIGHT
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
        preview_builder = preview_builder.data_directory(data_dir.join("webview"));
    }

    match preview_builder.build() {
        Ok(window) => {
            let _ = window.set_ignore_cursor_events(true);

            #[cfg(target_os = "windows")]
            {
                apply_windows_noactivate(&window, true);
                if let Ok(hwnd) = window.hwnd() {
                    unsafe { disable_windows_dwm_border(hwnd) };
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
            .has_shadow(false)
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
                width: PREVIEW_MAX_WIDTH + PREVIEW_FIXED_STAGE_OUTER_PAD * 2.0,
                height: PREVIEW_MAX_HEIGHT + PREVIEW_FIXED_STAGE_OUTER_PAD * 2.0,
            }))
            .has_shadow(false)
            .transparent(true)
            .no_activate(true)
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
        // Idempotent guard: if we are already visible in `deactivated` state,
        // skip redundant resize/re-emit (and preserve any in-flight tighten
        // timer) so toggling/pausing never double-bounces or stalls tightening.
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

        // Invalidate any delayed hide or shrink tighten still in flight.
        let generation = OVERLAY_SHOW_GENERATION.fetch_add(1, Ordering::SeqCst) + 1;

        if let Ok(mut guard) = CURRENT_OVERLAY_STATE.lock() {
            *guard = state.to_string();
        }
        if !is_wide_capsule_state(state) {
            if let Ok(mut guard) = MEASURED_WIDE_CAPSULE_WIDTH.lock() {
                *guard = None;
            }
        }

        let measured_wide = MEASURED_WIDE_CAPSULE_WIDTH.lock().ok().and_then(|g| *g);
        let (width, height) = capsule_dimensions(state, measured_wide);
        let prev_window_size = CURRENT_CAPSULE_WINDOW_SIZE.lock().ok().and_then(|g| *g);
        let defer_shrink =
            should_defer_capsule_shrink(already_visible, prev_window_size, width, height);

        emit_capsule_alignment(app_handle, !already_visible);

        // When leaving live mode, let the preview's 140ms CSS fade-out run
        // before hiding the OS stage window.
        if !is_live_state(state) {
            schedule_preview_hide(app_handle);
        }

        if defer_shrink {
            // Emit state transition FIRST and keep the wider OS window open so
            // CSS morphs smoothly at 60fps without clipping, then tighten the OS
            // window cleanly after `CAPSULE_SHRINK_SETTLE_MS`.
            let _ = app_handle.emit_to(CAPSULE_WINDOW_LABEL, "show-overlay", state);
            let _ = app_handle.emit_to(PREVIEW_WINDOW_LABEL, "show-overlay", state);

            #[cfg(target_os = "windows")]
            {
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
                let target_bounds = update_windows_capsule_bounds_only(app_handle, width, height);
                let click_through = should_windows_capsule_click_through(app_handle);
                set_windows_capsule_click_through(&capsule_window, click_through);
                if is_live_state(state) {
                    if let (Some(preview_window), Some(capsule_bounds)) = (
                        app_handle.get_webview_window(PREVIEW_WINDOW_LABEL),
                        target_bounds,
                    ) {
                        if let Err(error) =
                            place_windows_preview(app_handle, &preview_window, capsule_bounds)
                        {
                            log::error!("Failed to show preview overlay: {error}");
                        }
                    }
                }
            }
            #[cfg(not(target_os = "windows"))]
            {
                if let Some(bounds) = calculate_capsule_position(app_handle, width, height) {
                    if let Ok(mut guard) = CURRENT_CAPSULE_BOUNDS.lock() {
                        *guard = Some(bounds);
                    }
                }
            }
            if is_live_state(state) {
                reposition_preview_if_visible(app_handle);
            }

            schedule_capsule_tighten(app_handle, generation, width, height);
            return;
        }

        CAPSULE_SHRINK_IN_FLIGHT.store(false, Ordering::SeqCst);

        // On initial show, emit before resizing/showing so React mounts the
        // target state before the window maps. When already visible and
        // expanding (e.g. `26x26 -> 128x26`), resize the OS window FIRST so the
        // wider canvas is ready before CSS starts animating outward.
        if !already_visible {
            let _ = app_handle.emit_to(CAPSULE_WINDOW_LABEL, "show-overlay", state);
            let _ = app_handle.emit_to(PREVIEW_WINDOW_LABEL, "show-overlay", state);
        }

        #[cfg(target_os = "linux")]
        let shown_with_layer_shell = if LAYER_SHELL_ACTIVE.load(Ordering::SeqCst) {
            match capsule_window.gtk_window() {
                Ok(gtk_window) => {
                    configure_layer_shell_surface(&gtk_window, overlay_position, width, height, 0.0)
                }
                Err(error) => log::error!("Failed to access GTK capsule window: {error}"),
            }
            if let Ok(mut guard) = CURRENT_CAPSULE_WINDOW_SIZE.lock() {
                *guard = Some((width, height));
            }
            let _ = capsule_window.set_ignore_cursor_events(false);
            if !already_visible {
                let _ = capsule_window.show();
            } else {
                let _ = app_handle.emit_to(CAPSULE_WINDOW_LABEL, "show-overlay", state);
                let _ = app_handle.emit_to(PREVIEW_WINDOW_LABEL, "show-overlay", state);
            }
            OVERLAY_VISIBLE.store(true, Ordering::Relaxed);
            true
        } else {
            false
        };
        #[cfg(not(target_os = "linux"))]
        let shown_with_layer_shell = false;

        if !shown_with_layer_shell {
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

            let pos_started = std::time::Instant::now();
            #[cfg(not(target_os = "windows"))]
            let set_pos_elapsed = {
                let set_pos_started = std::time::Instant::now();
                let _ = place_non_windows_capsule(app_handle, &capsule_window, width, height);
                set_pos_started.elapsed()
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

            if already_visible {
                let _ = app_handle.emit_to(CAPSULE_WINDOW_LABEL, "show-overlay", state);
                let _ = app_handle.emit_to(PREVIEW_WINDOW_LABEL, "show-overlay", state);
            }

            let show_started = std::time::Instant::now();
            if !already_visible {
                let _ = capsule_window.show();
            }
            let show_elapsed = show_started.elapsed();

            OVERLAY_VISIBLE.store(true, Ordering::Relaxed);
            #[cfg(not(target_os = "windows"))]
            let _ = capsule_window.set_ignore_cursor_events(false);

            #[cfg(target_os = "windows")]
            {
                ensure_windows_capsule_hit_watcher(app_handle);
                let click_through = should_windows_capsule_click_through(app_handle);
                set_windows_capsule_click_through(&capsule_window, click_through);
                force_window_topmost(&capsule_window);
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
                if is_live_state(state) {
                    if let (Some(preview_window), Some(capsule_bounds)) = (
                        app_handle.get_webview_window(PREVIEW_WINDOW_LABEL),
                        CURRENT_CAPSULE_BOUNDS.lock().ok().and_then(|g| *g),
                    ) {
                        if let Err(error) =
                            place_windows_preview(app_handle, &preview_window, capsule_bounds)
                        {
                            log::error!("Failed to show preview overlay: {error}");
                        }
                    }
                }
            }

            if is_live_state(state) {
                reposition_preview_if_visible(app_handle);
            }

            log::debug!(
                "overlay '{}': pos_calc={:?} place={:?} show={:?}",
                state,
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
    OVERLAY_SHOW_GENERATION.fetch_add(1, Ordering::SeqCst);
    CAPSULE_SHRINK_IN_FLIGHT.store(false, Ordering::SeqCst);
    if let Some(capsule_window) = app_handle.get_webview_window(CAPSULE_WINDOW_LABEL) {
        let position = settings::get_settings(app_handle).overlay_position;
        emit_capsule_alignment(app_handle, true);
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
            let _ = place_non_windows_capsule(app_handle, &capsule_window, width, height);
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
            let _ = app_handle.emit_to(PREVIEW_WINDOW_LABEL, "hide-overlay", ());
            schedule_preview_hide(app_handle);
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

    let _ = app_handle.emit_to(PREVIEW_WINDOW_LABEL, "hide-overlay", ());
    schedule_preview_hide(app_handle);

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
            if let Ok(mut guard) = CURRENT_CAPSULE_WINDOW_SIZE.lock() {
                *guard = None;
            }
            CAPSULE_SHRINK_IN_FLIGHT.store(false, Ordering::SeqCst);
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
    fn deactivated_capsule_matches_pill_height() {
        let (deact_w, deact_h) = capsule_dimensions(DEACTIVATED_STATE, None);
        let (_, pill_h) = capsule_dimensions("recording", None);
        assert_eq!(deact_w, deact_h);
        assert_eq!(deact_h, pill_h);
        assert_eq!(deact_h, CAPSULE_PILL_HEIGHT);
    }

    #[test]
    fn custom_anchor_morphs_symmetrically_between_deactivated_circle_and_pill() {
        // User drags the 26x26 deactivated circle to (1200, 800).
        let anchor =
            custom_anchor_from_bounds(1200.0, 800.0, CAPSULE_DEACT_SIZE, CAPSULE_DEACT_SIZE);
        assert_eq!(anchor.center_x, 1213.0);
        assert_eq!(anchor.center_y, 813.0);

        // Expanding to 128x26 pill keeps exact center AND exact top y (800.0) — equal height, zero jump!
        let (px, py) = bounds_from_custom_anchor(
            anchor,
            CAPSULE_PILL_WIDTH,
            CAPSULE_PILL_HEIGHT,
            0.0,
            0.0,
            1920.0,
            1080.0,
        );
        assert_eq!((px, py), (1149.0, 800.0));
        assert_eq!(px + CAPSULE_PILL_WIDTH / 2.0, anchor.center_x);
        assert_eq!(py + CAPSULE_PILL_HEIGHT / 2.0, anchor.center_y);

        // Shrinking back to 26x26 returns to the exact original coordinates with zero vertical shift.
        let (dx, dy) = bounds_from_custom_anchor(
            anchor,
            CAPSULE_DEACT_SIZE,
            CAPSULE_DEACT_SIZE,
            0.0,
            0.0,
            1920.0,
            1080.0,
        );
        assert_eq!((dx, dy), (1200.0, 800.0));
    }

    #[test]
    fn defer_capsule_shrink_only_when_visible_and_narrowing_at_equal_height() {
        assert!(should_defer_capsule_shrink(
            true,
            Some((CAPSULE_PILL_WIDTH, CAPSULE_PILL_HEIGHT)),
            CAPSULE_DEACT_SIZE,
            CAPSULE_DEACT_SIZE,
        ));
        assert!(!should_defer_capsule_shrink(
            false,
            Some((CAPSULE_PILL_WIDTH, CAPSULE_PILL_HEIGHT)),
            CAPSULE_DEACT_SIZE,
            CAPSULE_DEACT_SIZE,
        ));
        assert!(!should_defer_capsule_shrink(
            true,
            None,
            CAPSULE_DEACT_SIZE,
            CAPSULE_DEACT_SIZE,
        ));
        assert!(!should_defer_capsule_shrink(
            true,
            Some((CAPSULE_PILL_WIDTH, CAPSULE_PILL_HEIGHT + 4.0)),
            CAPSULE_DEACT_SIZE,
            CAPSULE_DEACT_SIZE,
        ));
        assert!(!should_defer_capsule_shrink(
            true,
            Some((CAPSULE_PILL_WIDTH, CAPSULE_PILL_HEIGHT)),
            CAPSULE_PILL_WIDTH - 0.5,
            CAPSULE_PILL_HEIGHT,
        ));
        assert!(!should_defer_capsule_shrink(
            true,
            Some((CAPSULE_DEACT_SIZE, CAPSULE_DEACT_SIZE)),
            CAPSULE_PILL_WIDTH,
            CAPSULE_PILL_HEIGHT,
        ));
        assert!(!should_defer_capsule_shrink(
            true,
            Some((CAPSULE_PILL_WIDTH, CAPSULE_PILL_HEIGHT)),
            CAPSULE_PILL_WIDTH,
            CAPSULE_PILL_HEIGHT,
        ));
    }

    #[test]
    fn capsule_alignment_follows_dock_and_centers_on_custom_anchor() {
        assert_eq!(
            capsule_horizontal_alignment(OverlayPosition::TopLeft, false),
            PreviewHorizontalPlacement::Left
        );
        assert_eq!(
            capsule_horizontal_alignment(OverlayPosition::BottomLeft, false),
            PreviewHorizontalPlacement::Left
        );
        assert_eq!(
            capsule_horizontal_alignment(OverlayPosition::TopRight, false),
            PreviewHorizontalPlacement::Right
        );
        assert_eq!(
            capsule_horizontal_alignment(OverlayPosition::BottomRight, false),
            PreviewHorizontalPlacement::Right
        );
        assert_eq!(
            capsule_horizontal_alignment(OverlayPosition::Top, false),
            PreviewHorizontalPlacement::Center
        );
        assert_eq!(
            capsule_horizontal_alignment(OverlayPosition::Bottom, false),
            PreviewHorizontalPlacement::Center
        );
        for pos in [
            OverlayPosition::TopLeft,
            OverlayPosition::Top,
            OverlayPosition::TopRight,
            OverlayPosition::BottomLeft,
            OverlayPosition::Bottom,
            OverlayPosition::BottomRight,
        ] {
            assert_eq!(
                capsule_horizontal_alignment(pos, true),
                PreviewHorizontalPlacement::Center
            );
        }
    }

    #[test]
    fn visible_center_during_shrink_preserves_anchored_circle_center() {
        // 128px window at x=30 (pad=0), shrinking to 26px circle.
        assert_eq!(
            visible_center_during_shrink(30.0, 128.0, 0.0, 26.0, PreviewHorizontalPlacement::Left),
            43.0
        );
        assert_eq!(
            visible_center_during_shrink(30.0, 128.0, 0.0, 26.0, PreviewHorizontalPlacement::Right),
            145.0
        );
        assert_eq!(
            visible_center_during_shrink(
                30.0,
                128.0,
                0.0,
                26.0,
                PreviewHorizontalPlacement::Center
            ),
            94.0
        );
        // Windows 14px pad: win_x=16, win_w=156 -> left visible edge is 30, right is 158.
        assert_eq!(
            visible_center_during_shrink(16.0, 156.0, 14.0, 26.0, PreviewHorizontalPlacement::Left),
            43.0
        );
        assert_eq!(
            visible_center_during_shrink(
                16.0,
                156.0,
                14.0,
                26.0,
                PreviewHorizontalPlacement::Right
            ),
            145.0
        );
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

    #[test]
    fn preview_placement_tracks_drag_centering_edge_flip_and_horizontal_clamp() {
        // Bottom-left preset dragged to center of screen -> centered above capsule.
        let dragged_center = CapsuleBounds {
            x: 900.0,
            y: 500.0,
            width: 128.0,
            height: 26.0,
            content_scale: 1.0,
            monitor_x: 0.0,
            monitor_y: 0.0,
            monitor_width: 1920.0,
            monitor_height: 1080.0,
            monitor_scale: 1.0,
        };
        let (_, _, p_center) = compute_preview_placement(
            dragged_center,
            480.0,
            156.0,
            OverlayPosition::BottomLeft,
            true,
        );
        assert_eq!(
            p_center,
            PreviewPlacementPayload {
                vertical: PreviewVerticalPlacement::Above,
                horizontal: PreviewHorizontalPlacement::Center,
            }
        );

        // Bottom preset dragged near top edge -> auto-flips below capsule.
        let dragged_top = CapsuleBounds {
            x: 900.0,
            y: 50.0,
            ..dragged_center
        };
        let (_, _, p_flipped) =
            compute_preview_placement(dragged_top, 480.0, 156.0, OverlayPosition::Bottom, true);
        assert_eq!(
            p_flipped,
            PreviewPlacementPayload {
                vertical: PreviewVerticalPlacement::Below,
                horizontal: PreviewHorizontalPlacement::Center,
            }
        );

        // Dragged near right monitor edge -> clamped to right and aligned right.
        let dragged_right = CapsuleBounds {
            x: 1780.0,
            y: 500.0,
            ..dragged_center
        };
        let (_, _, p_right) =
            compute_preview_placement(dragged_right, 480.0, 156.0, OverlayPosition::Bottom, true);
        assert_eq!(p_right.horizontal, PreviewHorizontalPlacement::Right);
    }

    #[test]
    fn windows_capsule_hit_test_passes_through_outer_padding_and_hits_visible_pill() {
        let bounds = CapsuleBounds {
            x: 900.0,
            y: 1006.0,
            width: 128.0,
            height: 26.0,
            content_scale: 1.0,
            monitor_x: 0.0,
            monitor_y: 0.0,
            monitor_width: 1920.0,
            monitor_height: 1080.0,
            monitor_scale: 1.0,
        };
        // Center and inner ends of visible capsule hit.
        assert!(point_in_capsule_bounds(964.0, 1019.0, bounds));
        assert!(point_in_capsule_bounds(902.0, 1019.0, bounds));
        assert!(point_in_capsule_bounds(1026.0, 1019.0, bounds));

        // 14px transparent outer padding (including Win11 taskbar overlap below) misses -> click-through.
        assert!(!point_in_capsule_bounds(964.0, 1006.0 + 26.0 + 6.0, bounds));
        assert!(!point_in_capsule_bounds(964.0, 1006.0 - 6.0, bounds));
        assert!(!point_in_capsule_bounds(900.0 - 6.0, 1019.0, bounds));
        // Rounded corner outside the pill arc also misses.
        assert!(!point_in_capsule_bounds(898.5, 1004.5, bounds));
    }

    #[test]
    fn windows_top_dock_never_clips_outer_padding_under_high_text_scale() {
        let monitor_position = PhysicalPosition::new(0, 0);
        let monitor_size = PhysicalSize::new(1920, 1080);
        let scale = 1.0;
        let text_scale = 2.0; // content_scale = 2.0 -> outer pad = 28px > 18px default top offset
        let (x, y, w, h) = windows_overlay_bounds(
            monitor_position,
            monitor_size,
            scale,
            text_scale,
            CAPSULE_PILL_WIDTH,
            CAPSULE_PILL_HEIGHT,
            OverlayPosition::Top,
        );
        let (_, win_y, _, _) = windows_pad_capsule_rect(x, y, w, h, scale * text_scale);
        assert!(win_y >= monitor_position.y);
    }

    #[test]
    fn fixed_stage_preview_rect_adds_symmetric_outer_pad_and_anchors_below_top_capsule() {
        let capsule = CapsuleBounds {
            x: 896.0,
            y: 52.0,
            width: CAPSULE_PILL_WIDTH,
            height: CAPSULE_PILL_HEIGHT,
            content_scale: 1.0,
            monitor_x: 0.0,
            monitor_y: 0.0,
            monitor_width: 1920.0,
            monitor_height: 1080.0,
            monitor_scale: 1.0,
        };
        let (x, y, w, h, placement) =
            compute_fixed_stage_preview_rect(capsule, OverlayPosition::Top, false);
        assert_eq!(w, PREVIEW_MAX_WIDTH + PREVIEW_FIXED_STAGE_OUTER_PAD * 2.0);
        assert_eq!(h, PREVIEW_MAX_HEIGHT + PREVIEW_FIXED_STAGE_OUTER_PAD * 2.0);
        assert_eq!(placement.vertical, PreviewVerticalPlacement::Below);
        assert_eq!(placement.horizontal, PreviewHorizontalPlacement::Center);
        let inner_top = y + PREVIEW_FIXED_STAGE_OUTER_PAD;
        assert!((inner_top - (capsule.y + capsule.height + PREVIEW_GAP)).abs() < 0.01);
        let stage_center = x + w / 2.0;
        let capsule_center = capsule.x + capsule.width / 2.0;
        assert!((stage_center - capsule_center).abs() < 0.01);
    }
}
