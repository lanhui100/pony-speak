use crate::input;
use crate::notices::Notice;
use crate::settings;
use crate::settings::{OverlayPosition, OverlayStyle};
#[cfg(target_os = "windows")]
use std::sync::atomic::AtomicU8;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, PhysicalSize};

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

// Native overlay window sizes (logical points). One window is reused for every
// state and resized in `show_overlay_state`; each size includes symmetric 14px
// inset padding around the rendered capsule/bubble (see `.ov-stage` in
// RecordingOverlay.css) so the soft ambient shadow never clips against the
// WebView frame. Because the overlay window is 100% OS-level click-through,
// this transparent safety margin never blocks pointer events underneath.
//
// On Windows these sizes are additionally multiplied by the accessibility text
// scale (see windows_text_scale_factor), which WebView2 applies as a zoom.
//
// Compact overlay (Minimal / transcribing / processing / notices): 26px pill +
// 28px vertical shadow slack + extra width for notice/copied text.
const OVERLAY_WIDTH: f64 = 280.0;
const OVERLAY_HEIGHT: f64 = 62.0;

// Circular Hands-Free deactivated dark microphone capsule (34x34 circle + 16px
// symmetric shadow slack on each side).
const OVERLAY_DEACTIVATED_WIDTH: f64 = 66.0;
const OVERLAY_DEACTIVATED_HEIGHT: f64 = 66.0;

// Detached preview bubble (up to ~76px) + 8px gap + 26px pill + 28px padding.
const OVERLAY_STREAM_WIDTH: f64 = 416.0;
const OVERLAY_STREAM_HEIGHT: f64 = 152.0;

const NOTICE_STATE: &str = "notice";
const LIVE_NOTICE_STATE: &str = "live_notice";
const DEACTIVATED_STATE: &str = "deactivated";
const FOCUS_COPIED_STATE: &str = "focus_copied";

/// How long a notice holds before the overlay fades it.
const NOTICE_HOLD: Duration = Duration::from_secs(4);

/// How long the focus-changed clipboard badge holds before hiding or returning
/// to Hands-Free deactivated state.
const FOCUS_COPIED_HOLD: Duration = Duration::from_secs(3);

fn is_live_state(state: &str) -> bool {
    state == "streaming" || state == LIVE_NOTICE_STATE
}

/// The notice form that matches the session it replaces, so the window never
/// changes size for one. A notice with no session gets the compact form.
fn notice_state(session_is_live: bool) -> &'static str {
    if session_is_live {
        LIVE_NOTICE_STATE
    } else {
        NOTICE_STATE
    }
}

/// Overlay window size (logical) for a given UI state.
fn overlay_dimensions(state: &str) -> (f64, f64) {
    if is_live_state(state) {
        (OVERLAY_STREAM_WIDTH, OVERLAY_STREAM_HEIGHT)
    } else if state == DEACTIVATED_STATE {
        (OVERLAY_DEACTIVATED_WIDTH, OVERLAY_DEACTIVATED_HEIGHT)
    } else {
        (OVERLAY_WIDTH, OVERLAY_HEIGHT)
    }
}

static LAST_MIC_LEVEL_EMIT: AtomicU64 = AtomicU64::new(0);
const EMIT_THROTTLE_MS: u64 = 33; // ~30 FPS

#[cfg(target_os = "macos")]
const OVERLAY_TOP_OFFSET: f64 = 38.0;
#[cfg(any(target_os = "windows", target_os = "linux"))]
const OVERLAY_TOP_OFFSET: f64 = 4.0;

#[cfg(target_os = "macos")]
const OVERLAY_BOTTOM_OFFSET: f64 = 8.0;

#[cfg(any(target_os = "windows", target_os = "linux"))]
const OVERLAY_BOTTOM_OFFSET: f64 = 34.0;

/// Horizontal inset from the left/right monitor edge for corner dock presets
/// (`top_left`, `top_right`, `bottom_left`, `bottom_right`).
const OVERLAY_SIDE_OFFSET: f64 = 16.0;

/// Enforces OS-level mouse click-through on the overlay window so clicks over
/// or around the capsule always pass through to the underlying application.
fn apply_click_through(overlay_window: &tauri::webview::WebviewWindow) {
    let _ = overlay_window.set_ignore_cursor_events(true);
}

/// Configures the edge and offset of a GTK layer surface. gtk-layer-shell
/// commits anchor and margin changes itself, including while the surface is
/// mapped, so changing position does not require a manual hide/show cycle.
#[cfg(target_os = "linux")]
fn configure_layer_shell_position(gtk_window: &gtk::ApplicationWindow, position: OverlayPosition) {
    let (edge, opposite_edge, margin) = if position.is_top() {
        (Edge::Top, Edge::Bottom, OVERLAY_TOP_OFFSET)
    } else {
        (Edge::Bottom, Edge::Top, OVERLAY_BOTTOM_OFFSET)
    };

    gtk_window.set_anchor(edge, true);
    gtk_window.set_anchor(opposite_edge, false);
    gtk_window.set_layer_shell_margin(edge, margin.round() as i32);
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

/// Configures a GTK layer surface before it is shown.
///
/// Tauri's normal `set_size` path calls `gtk_window_resize`, but layer surfaces
/// derive their dimensions from GTK's size request. gtk-layer-shell documents
/// the `set_size_request` + `resize(1, 1)` sequence for forcing a new size.
#[cfg(target_os = "linux")]
fn configure_layer_shell_surface(
    gtk_window: &gtk::ApplicationWindow,
    position: OverlayPosition,
    width: f64,
    height: f64,
) {
    use gtk::prelude::{GtkWindowExt, WidgetExt};

    configure_layer_shell_position(gtk_window, position);

    gtk_window.set_size_request(
        width.round().max(1.0) as i32,
        height.round().max(1.0) as i32,
    );
    gtk_window.resize(1, 1);
}

/// Initializes GTK layer shell for Linux overlay window
/// Returns true if layer shell was successfully initialized, false otherwise
#[cfg(target_os = "linux")]
fn init_gtk_layer_shell(overlay_window: &tauri::webview::WebviewWindow) -> bool {
    if utils::env_flag_enabled("PONY_SPEAK_NO_GTK_LAYER_SHELL") {
        debug!("Skipping GTK layer shell init (PONY_SPEAK_NO_GTK_LAYER_SHELL is enabled)");
        return false;
    }

    if !gtk_layer_shell::is_supported() {
        return false;
    }

    // Try to get the GTK window from the Tauri webview
    if let Ok(gtk_window) = overlay_window.gtk_window() {
        gtk_window.init_layer_shell();
        gtk_window.set_layer(Layer::Overlay);
        gtk_window.set_keyboard_mode(KeyboardMode::None);
        gtk_window.set_exclusive_zone(0);

        let overlay_position = settings::get_settings(overlay_window.app_handle()).overlay_position;
        configure_layer_shell_surface(&gtk_window, overlay_position, OVERLAY_WIDTH, OVERLAY_HEIGHT);

        let initialized = gtk_window.is_layer_window();
        LAYER_SHELL_ACTIVE.store(initialized, Ordering::SeqCst);
        return initialized;
    }
    false
}

/// Applies `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT` on `hwnd`
/// (must run on UI thread) so the overlay never steals focus and is 100% mouse click-through.
/// Returns `true` if the extended style changed so callers can pass `SWP_FRAMECHANGED`.
#[cfg(target_os = "windows")]
unsafe fn ensure_windows_noactivate_hwnd(hwnd: windows::Win32::Foundation::HWND) -> bool {
    use windows::Win32::UI::WindowsAndMessaging::{
        GetWindowLongW, SetWindowLongW, GWL_EXSTYLE, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
        WS_EX_TRANSPARENT,
    };

    let ex_style = GetWindowLongW(hwnd, GWL_EXSTYLE);
    let desired = ex_style
        | (WS_EX_NOACTIVATE.0 as i32)
        | (WS_EX_TOOLWINDOW.0 as i32)
        | (WS_EX_TRANSPARENT.0 as i32);
    if desired != ex_style {
        let _ = SetWindowLongW(hwnd, GWL_EXSTYLE, desired);
        true
    } else {
        false
    }
}

/// Ensures the Windows overlay window has `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT`
/// so the overlay never steals focus and passes all pointer events straight through.
#[cfg(target_os = "windows")]
fn apply_windows_noactivate(overlay_window: &tauri::webview::WebviewWindow) {
    use windows::Win32::UI::WindowsAndMessaging::{
        SetWindowPos, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER,
    };

    let overlay_for_closure = overlay_window.clone();
    let _ = overlay_window.run_on_main_thread(move || {
        if let Ok(hwnd) = overlay_for_closure.hwnd() {
            unsafe {
                if ensure_windows_noactivate_hwnd(hwnd) {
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

/// Forces a window to be topmost using Win32 API (Windows only)
/// This is more reliable than Tauri's set_always_on_top which can be overridden
#[cfg(target_os = "windows")]
fn force_overlay_topmost(overlay_window: &tauri::webview::WebviewWindow) {
    use windows::Win32::UI::WindowsAndMessaging::{
        SetWindowPos, HWND_TOPMOST, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE,
        SWP_SHOWWINDOW,
    };

    let overlay_for_closure = overlay_window.clone();
    let _ = overlay_window.run_on_main_thread(move || {
        if let Ok(hwnd) = overlay_for_closure.hwnd() {
            unsafe {
                let mut flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW;
                if ensure_windows_noactivate_hwnd(hwnd) {
                    flags |= SWP_FRAMECHANGED;
                }
                // Force Z-order: make this window topmost without changing size/pos or stealing focus
                let _ = SetWindowPos(hwnd, Some(HWND_TOPMOST), 0, 0, 0, 0, flags);
            }
        }
    });
}

fn get_monitor_with_cursor(app_handle: &AppHandle) -> Option<tauri::Monitor> {
    if let Some(mouse_location) = input::get_cursor_position(app_handle) {
        if let Ok(monitors) = app_handle.available_monitors() {
            for monitor in monitors {
                // On Windows both the cursor (enigo -> GetCursorPos) and the
                // monitor bounds are physical pixels, so compare them directly.
                #[cfg(target_os = "windows")]
                if is_mouse_within_monitor(mouse_location, monitor.position(), monitor.size()) {
                    return Some(monitor);
                }

                // macOS/Linux: enigo returns logical coords, so scale the bounds down.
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

/// Returns overlay position in logical coordinates (points on macOS).
///
/// The Bottom anchor uses the macOS work area (visibleFrame) so the overlay
/// tracks the Dock — above it when shown, at the screen edge when hidden.
/// This relies on tauri 2.11's work_area.position.y fix (#14655). Top and
/// the other platforms keep full monitor bounds plus the fixed offsets
/// (work_area is unreliable on Wayland; Windows' offset clears the taskbar).
fn calculate_overlay_position(
    app_handle: &AppHandle,
    width: f64,
    height: f64,
) -> Option<(f64, f64)> {
    let monitor = get_monitor_with_cursor(app_handle)?;
    let scale = monitor.scale_factor();
    let monitor_x = monitor.position().x as f64 / scale;
    let monitor_y = monitor.position().y as f64 / scale;
    let monitor_width = monitor.size().width as f64 / scale;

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
        // work_area.position shares monitor.position's global coordinate
        // space, so no monitor offset is added.
        #[cfg(target_os = "macos")]
        let bottom = {
            let wa = monitor.work_area();
            (wa.position.y as f64 + wa.size.height as f64) / scale
        };
        #[cfg(not(target_os = "macos"))]
        let bottom = monitor_y + monitor.size().height as f64 / scale;

        bottom - height - OVERLAY_BOTTOM_OFFSET
    };

    Some((x, y))
}

/// Current overlay window size in logical units (points), for repositioning
/// without assuming a fixed size (compact vs. streaming).
#[cfg(not(target_os = "windows"))]
fn current_overlay_logical_size(window: &tauri::webview::WebviewWindow) -> Option<(f64, f64)> {
    let size = window.inner_size().ok()?;
    let scale = window.scale_factor().ok()?;
    Some((size.width as f64 / scale, size.height as f64 / scale))
}

#[cfg(target_os = "windows")]
const WINDOWS_OVERLAY_MODE_COMPACT: u8 = 0;
#[cfg(target_os = "windows")]
const WINDOWS_OVERLAY_MODE_STREAMING: u8 = 1;
#[cfg(target_os = "windows")]
const WINDOWS_OVERLAY_MODE_DEACTIVATED: u8 = 2;

#[cfg(target_os = "windows")]
static WINDOWS_OVERLAY_MODE: AtomicU8 = AtomicU8::new(WINDOWS_OVERLAY_MODE_COMPACT);

/// Windows accessibility text size (Settings > Accessibility > Text size), a
/// separate axis from display scaling that WebView2 applies as a document zoom.
#[cfg(target_os = "windows")]
fn windows_text_scale_factor() -> f64 {
    // Absent until the user moves the slider off 100%; stored as a percentage.
    winreg::RegKey::predef(winreg::enums::HKEY_CURRENT_USER)
        .open_subkey(r"Software\Microsoft\Accessibility")
        .and_then(|key| key.get_value::<u32, _>("TextScaleFactor"))
        .map(|percent| (percent as f64 / 100.0).clamp(1.0, 2.25))
        .unwrap_or(1.0)
}

/// Overlay rectangle in the destination monitor's physical pixels, so nothing
/// is converted through the window's previous-monitor DPI.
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
    // Grow the window with the text scale; offsets stay DPI-only since the
    // card sits flush against the window's screen-edge side.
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

/// Moves and sizes the overlay in one native SetWindowPos, bypassing tao's
/// current-DPI logical conversion that mislands cross-monitor moves.
#[cfg(target_os = "windows")]
fn place_windows_overlay(
    app_handle: &AppHandle,
    overlay_window: &tauri::webview::WebviewWindow,
    logical_width: f64,
    logical_height: f64,
) -> Result<(), String> {
    use windows::Win32::UI::WindowsAndMessaging::{SetWindowPos, SWP_NOACTIVATE, SWP_NOZORDER};

    let monitor = get_monitor_with_cursor(app_handle)
        .ok_or_else(|| "failed to determine the monitor containing the overlay".to_string())?;
    let text_scale = windows_text_scale_factor();
    let (x, y, width, height) = windows_overlay_bounds(
        *monitor.position(),
        *monitor.size(),
        monitor.scale_factor(),
        text_scale,
        logical_width,
        logical_height,
        settings::get_settings(app_handle).overlay_position,
    );
    let hwnd = overlay_window
        .hwnd()
        .map_err(|error| format!("failed to get overlay window handle: {error}"))?;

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
        .map_err(|error| format!("failed to set overlay bounds: {error}"))?;
    }

    log::debug!(
        "windows overlay bounds: x={} y={} width={} height={} scale={} text_scale={}",
        x,
        y,
        width,
        height,
        monitor.scale_factor(),
        text_scale
    );
    Ok(())
}

/// Creates the recording overlay window and keeps it hidden by default
#[cfg(not(target_os = "macos"))]
pub fn create_recording_overlay(app_handle: &AppHandle) {
    // On Linux (Wayland), monitor detection often fails, but we don't need exact coordinates
    // for Layer Shell as we use anchors. On other platforms, we require a monitor.
    #[cfg(not(target_os = "linux"))]
    {
        let position = calculate_overlay_position(app_handle, OVERLAY_WIDTH, OVERLAY_HEIGHT);
        if position.is_none() {
            debug!("Failed to determine overlay position, not creating overlay window");
            return;
        }
    }

    // On X11 the overlay must stay resizable. tao turns resizing off on the
    // first map, and GTK then sizes a non-resizable window to its content's
    // natural size, which WebKitWebView reports as 200px tall.
    #[cfg(target_os = "linux")]
    let resizable = !utils::is_wayland();
    #[cfg(not(target_os = "linux"))]
    let resizable = false;

    // Position starts unset — update_overlay_position() sets the correct
    // LogicalPosition before the overlay is shown.
    let mut builder = WebviewWindowBuilder::new(
        app_handle,
        "recording_overlay",
        tauri::WebviewUrl::App("src/overlay/index.html".into()),
    )
    .title("Recording")
    .resizable(resizable)
    .inner_size(OVERLAY_WIDTH, OVERLAY_HEIGHT)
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
        builder = builder.data_directory(data_dir.join("webview"));
    }

    #[allow(unused_variables)]
    match builder.build() {
        Ok(window) => {
            apply_click_through(&window);

            #[cfg(target_os = "windows")]
            {
                apply_windows_noactivate(&window);
            }

            #[cfg(target_os = "linux")]
            {
                // Try to initialize GTK layer shell, ignore errors if compositor doesn't support it
                if init_gtk_layer_shell(&window) {
                    debug!("GTK layer shell initialized for overlay window");
                } else {
                    debug!("GTK layer shell not available, falling back to regular window");
                    // X11 fallback: otherwise the WM activates the overlay on map and steals focus (#2316)
                    if let Ok(gtk_window) = window.gtk_window() {
                        use gtk::prelude::GtkWindowExt;
                        gtk_window.set_focus_on_map(false);
                    }
                }
            }

            debug!("Recording overlay window created successfully (hidden, click-through)");
        }
        Err(e) => {
            debug!("Failed to create recording overlay window: {}", e);
        }
    }
}

/// Creates the recording overlay panel and keeps it hidden by default (macOS)
#[cfg(target_os = "macos")]
pub fn create_recording_overlay(app_handle: &AppHandle) {
    if let Some((x, y)) = calculate_overlay_position(app_handle, OVERLAY_WIDTH, OVERLAY_HEIGHT) {
        // PanelBuilder creates a Tauri window then converts it to NSPanel.
        // The window remains registered, so get_webview_window() still works.
        match PanelBuilder::<_, RecordingOverlayPanel>::new(app_handle, "recording_overlay")
            .url(WebviewUrl::App("src/overlay/index.html".into()))
            .title("Recording")
            .position(tauri::Position::Logical(tauri::LogicalPosition { x, y }))
            .level(PanelLevel::Status)
            .size(tauri::Size::Logical(tauri::LogicalSize {
                width: OVERLAY_WIDTH,
                height: OVERLAY_HEIGHT,
            }))
            .has_shadow(false)
            .transparent(true)
            .no_activate(true)
            .corner_radius(0.0)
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
                if let Some(window) = app_handle.get_webview_window("recording_overlay") {
                    apply_click_through(&window);
                }
                panel.hide();
            }
            Err(e) => {
                log::error!("Failed to create recording overlay panel: {}", e);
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
    // Size the overlay for this state (compact vs. streaming), then position it.
    let (width, height) = overlay_dimensions(state);
    if let Some(overlay_window) = app_handle.get_webview_window("recording_overlay") {
        // Invalidate any delayed hide still in flight from a previous session
        // (see `hide_recording_overlay`).
        OVERLAY_SHOW_GENERATION.fetch_add(1, Ordering::SeqCst);

        // Always re-assert native click-through before showing.
        apply_click_through(&overlay_window);

        #[cfg(target_os = "linux")]
        let shown_with_layer_shell = if LAYER_SHELL_ACTIVE.load(Ordering::SeqCst) {
            let position = settings::get_settings(app_handle).overlay_position;
            match overlay_window.gtk_window() {
                Ok(gtk_window) => {
                    configure_layer_shell_surface(&gtk_window, position, width, height)
                }
                Err(error) => log::error!("Failed to access GTK overlay window: {error}"),
            }
            let _ = overlay_window.show();
            apply_click_through(&overlay_window);
            true
        } else {
            false
        };
        #[cfg(not(target_os = "linux"))]
        let shown_with_layer_shell = false;

        if !shown_with_layer_shell {
            let size_started = std::time::Instant::now();
            #[cfg(not(target_os = "windows"))]
            let _ =
                overlay_window.set_size(tauri::Size::Logical(tauri::LogicalSize { width, height }));
            #[cfg(target_os = "windows")]
            WINDOWS_OVERLAY_MODE.store(
                if is_live_state(state) {
                    WINDOWS_OVERLAY_MODE_STREAMING
                } else if state == DEACTIVATED_STATE {
                    WINDOWS_OVERLAY_MODE_DEACTIVATED
                } else {
                    WINDOWS_OVERLAY_MODE_COMPACT
                },
                Ordering::Relaxed,
            );
            let size_elapsed = size_started.elapsed();

            let pos_started = std::time::Instant::now();
            #[cfg(not(target_os = "windows"))]
            let set_pos_elapsed =
                if let Some((x, y)) = calculate_overlay_position(app_handle, width, height) {
                    let set_pos_started = std::time::Instant::now();
                    let _ = overlay_window
                        .set_position(tauri::Position::Logical(tauri::LogicalPosition { x, y }));
                    set_pos_started.elapsed()
                } else {
                    std::time::Duration::ZERO
                };
            #[cfg(target_os = "windows")]
            let set_pos_elapsed = {
                let set_pos_started = std::time::Instant::now();
                if let Err(error) =
                    place_windows_overlay(app_handle, &overlay_window, width, height)
                {
                    log::error!("Failed to place recording overlay: {error}");
                }
                set_pos_started.elapsed()
            };
            let pos_calc_elapsed = pos_started.elapsed() - set_pos_elapsed;

            let show_started = std::time::Instant::now();
            let _ = overlay_window.show();
            let show_elapsed = show_started.elapsed();

            // Re-assert click-through after show() as well (macOS/Linux safety).
            apply_click_through(&overlay_window);

            // On Windows, aggressively re-assert "topmost" in the native Z-order after showing
            #[cfg(target_os = "windows")]
            force_overlay_topmost(&overlay_window);

            // Re-assert bounds after show(): the pre-show move crosses the DPI
            // boundary, and tao's WM_DPICHANGED reflow clobbers the first placement.
            #[cfg(target_os = "windows")]
            if let Err(error) = place_windows_overlay(app_handle, &overlay_window, width, height) {
                log::error!("Failed to re-assert recording overlay position: {error}");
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

        let _ = overlay_window.emit("show-overlay", state);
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
        let _ = handle.emit_to("recording_overlay", "recording-ready", ());
    });
}

/// Shows the recording overlay window with fade-in animation
pub fn show_recording_overlay(app_handle: &AppHandle) {
    show_overlay_state(app_handle, "recording");
}

/// Shows the larger streaming overlay that displays live transcription text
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
        let _ = handle.emit_to("recording_overlay", "overlay-notice", notice);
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

/// Updates the overlay window position based on current settings
pub fn update_overlay_position(app_handle: &AppHandle) {
    let handle = app_handle.clone();
    let _ = app_handle.run_on_main_thread(move || update_overlay_position_on_main(&handle));
}

fn update_overlay_position_on_main(app_handle: &AppHandle) {
    if let Some(overlay_window) = app_handle.get_webview_window("recording_overlay") {
        let position = settings::get_settings(app_handle).overlay_position;
        let _ = app_handle.emit_to("recording_overlay", "overlay-position-changed", position);

        #[cfg(target_os = "linux")]
        if LAYER_SHELL_ACTIVE.load(Ordering::SeqCst) {
            match overlay_window.gtk_window() {
                Ok(gtk_window) => configure_layer_shell_position(&gtk_window, position),
                Err(error) => log::error!("Failed to access GTK overlay window: {error}"),
            }
            apply_click_through(&overlay_window);
            return;
        }

        #[cfg(target_os = "windows")]
        {
            let state = match WINDOWS_OVERLAY_MODE.load(Ordering::Relaxed) {
                WINDOWS_OVERLAY_MODE_STREAMING => "streaming",
                WINDOWS_OVERLAY_MODE_DEACTIVATED => DEACTIVATED_STATE,
                _ => "recording",
            };
            let (width, height) = overlay_dimensions(state);
            if let Err(error) = place_windows_overlay(app_handle, &overlay_window, width, height) {
                log::error!("Failed to update recording overlay position: {error}");
            }
        }

        #[cfg(not(target_os = "windows"))]
        {
            let (width, height) = current_overlay_logical_size(&overlay_window)
                .unwrap_or((OVERLAY_WIDTH, OVERLAY_HEIGHT));
            if let Some((x, y)) = calculate_overlay_position(app_handle, width, height) {
                let _ = overlay_window
                    .set_position(tauri::Position::Logical(tauri::LogicalPosition { x, y }));
            }
        }

        apply_click_through(&overlay_window);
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

/// Unconditionally hides the recording overlay window with fade-out animation
/// (used when Hands-Free mode is turned off or overlay is disabled).
pub fn force_hide_recording_overlay(app_handle: &AppHandle) {
    OVERLAY_SESSION_SHOWING.store(false, Ordering::SeqCst);
    OVERLAY_SESSION_LIVE.store(false, Ordering::SeqCst);
    if let Some(overlay_window) = app_handle.get_webview_window("recording_overlay") {
        let scheduled_at = OVERLAY_SHOW_GENERATION.load(Ordering::SeqCst);
        let _ = overlay_window.emit("hide-overlay", ());
        let window_clone = overlay_window.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            if OVERLAY_SHOW_GENERATION.load(Ordering::SeqCst) != scheduled_at {
                log::debug!("Skipping stale overlay hide: a newer session is showing the overlay");
                return;
            }
            let _ = window_clone.hide();
        });
    }
}

static OVERLAY_ENABLED: AtomicBool = AtomicBool::new(false);

#[cfg(target_os = "linux")]
static LAYER_SHELL_ACTIVE: AtomicBool = AtomicBool::new(false);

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

    let _ = app_handle.emit_to("recording_overlay", "mic-level", levels);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn six_grid_docked_x_aligns_left_center_and_right() {
        assert_eq!(
            docked_x(
                0.0,
                1920.0,
                OVERLAY_WIDTH,
                OVERLAY_SIDE_OFFSET,
                OverlayPosition::TopLeft
            ),
            16.0
        );
        assert_eq!(
            docked_x(
                0.0,
                1920.0,
                OVERLAY_WIDTH,
                OVERLAY_SIDE_OFFSET,
                OverlayPosition::Bottom
            ),
            (1920.0 - OVERLAY_WIDTH) / 2.0
        );
        assert_eq!(
            docked_x(
                0.0,
                1920.0,
                OVERLAY_WIDTH,
                OVERLAY_SIDE_OFFSET,
                OverlayPosition::BottomRight
            ),
            1920.0 - OVERLAY_WIDTH - 16.0
        );
    }

    #[test]
    fn deactivated_state_uses_deactivated_dimensions() {
        assert_eq!(
            overlay_dimensions(DEACTIVATED_STATE),
            (OVERLAY_DEACTIVATED_WIDTH, OVERLAY_DEACTIVATED_HEIGHT)
        );
        assert!(!is_live_state(DEACTIVATED_STATE));
        assert_eq!(
            overlay_dimensions(FOCUS_COPIED_STATE),
            (OVERLAY_WIDTH, OVERLAY_HEIGHT)
        );
    }

    #[test]
    fn a_notice_keeps_the_size_of_its_session() {
        for (session, live) in [("streaming", true), ("recording", false)] {
            assert_eq!(
                overlay_dimensions(notice_state(is_live_state(session))),
                overlay_dimensions(session)
            );
            assert_eq!(is_live_state(session), live);
        }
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
            OVERLAY_WIDTH,
            OVERLAY_HEIGHT,
            OverlayPosition::TopLeft,
        );
        assert_eq!((w, h), (420, 93));
        assert_eq!(lx, 1920 + 24);
        assert_eq!(ty, (OVERLAY_TOP_OFFSET * scale).round() as i32);

        let (cx, ty_center, _, _) = windows_overlay_bounds(
            monitor_position,
            monitor_size,
            scale,
            1.0,
            OVERLAY_WIDTH,
            OVERLAY_HEIGHT,
            OverlayPosition::Top,
        );
        assert_eq!(cx, 1920 + (3840 - 420) / 2);
        assert_eq!(ty_center, ty);

        let (rx_top, ty_right, _, _) = windows_overlay_bounds(
            monitor_position,
            monitor_size,
            scale,
            1.0,
            OVERLAY_WIDTH,
            OVERLAY_HEIGHT,
            OverlayPosition::TopRight,
        );
        assert_eq!(rx_top, 1920 + 3840 - 420 - 24);
        assert_eq!(ty_right, ty);

        let expected_by = 2160 - 93 - (OVERLAY_BOTTOM_OFFSET * scale).round() as i32;

        let (lx_bot, by_left, _, _) = windows_overlay_bounds(
            monitor_position,
            monitor_size,
            scale,
            1.0,
            OVERLAY_WIDTH,
            OVERLAY_HEIGHT,
            OverlayPosition::BottomLeft,
        );
        assert_eq!(lx_bot, lx);
        assert_eq!(by_left, expected_by);

        let (cx_bot, by_center, _, _) = windows_overlay_bounds(
            monitor_position,
            monitor_size,
            scale,
            1.0,
            OVERLAY_WIDTH,
            OVERLAY_HEIGHT,
            OverlayPosition::Bottom,
        );
        assert_eq!(cx_bot, cx);
        assert_eq!(by_center, expected_by);

        let (rx, by, _, _) = windows_overlay_bounds(
            monitor_position,
            monitor_size,
            scale,
            1.0,
            OVERLAY_WIDTH,
            OVERLAY_HEIGHT,
            OverlayPosition::BottomRight,
        );
        assert_eq!(rx, rx_top);
        assert_eq!(by, expected_by);
    }

    #[test]
    fn windows_overlay_bounds_grow_with_text_scale_without_moving_bottom_edge() {
        let monitor_position = PhysicalPosition::new(-2560, -200);
        let monitor_size = PhysicalSize::new(2560, 1440);

        let (_, y1, _, h1) = windows_overlay_bounds(
            monitor_position,
            monitor_size,
            1.25,
            1.0,
            OVERLAY_STREAM_WIDTH,
            OVERLAY_STREAM_HEIGHT,
            OverlayPosition::Bottom,
        );
        let (_, y2, _, h2) = windows_overlay_bounds(
            monitor_position,
            monitor_size,
            1.25,
            1.1,
            OVERLAY_STREAM_WIDTH,
            OVERLAY_STREAM_HEIGHT,
            OverlayPosition::Bottom,
        );
        assert_eq!(y1 + h1, y2 + h2);
    }
}
