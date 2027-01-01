//! Detect the currently focused desktop application so LLM post-processing can
//! adapt tone and formatting (e.g., casual in IM chat, code-preserving in IDEs,
//! formal in email/documents).

use std::path::Path;

/// Privacy-safe coarse category for a foreground application.
/// Used for OTLP/Langfuse telemetry so arbitrary process names or window titles
/// never leave the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ActiveAppCategory {
    Chat,
    Ide,
    Email,
    Docs,
    Browser,
    #[default]
    Other,
}

impl ActiveAppCategory {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Ide => "ide",
            Self::Email => "email",
            Self::Docs => "docs",
            Self::Browser => "browser",
            Self::Other => "other",
        }
    }
}

/// Snapshot of the foreground desktop window captured when an utterance begins.
/// Bound to each utterance so rapid window switches or overlapping async
/// post-processing never clobber context or paste into the wrong window.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct ActiveWindowContext {
    pub app_name: Option<String>,
    /// Foreground window title (e.g. Windows `GetWindowTextW`). Never logged,
    /// injected verbatim into prompts, or sent to telemetry; used locally for
    /// browser scene classification and (when screen OCR is opted in for
    /// IDE/Docs windows) extracting sanitized project/file identifier terms.
    pub window_title: Option<String>,
    /// Platform foreground window handle (Windows `HWND` as `isize`, `None` on
    /// platforms that do not expose a comparable handle).
    pub window_handle: Option<isize>,
}

impl std::fmt::Debug for ActiveWindowContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let redacted_title = self
            .window_title
            .as_ref()
            .map(|t| format!("<redacted len={}>", t.chars().count()));
        f.debug_struct("ActiveWindowContext")
            .field("app_name", &self.app_name)
            .field("window_title", &redacted_title)
            .field("window_handle", &self.window_handle)
            .finish()
    }
}

impl ActiveWindowContext {
    /// Coarse process-level category used by UIA focus-editability checks.
    pub fn category(&self) -> ActiveAppCategory {
        classify_app_category(self.app_name.as_deref())
    }

    /// Scene category used for LLM polishing and telemetry. Refines `Browser`
    /// using local tab title keywords while keeping process-level `category()`
    /// unchanged for focus-editability safety.
    pub fn polish_category(&self) -> ActiveAppCategory {
        classify_window_category(self.app_name.as_deref(), self.window_title.as_deref())
    }
}

/// Returns `true` when `name` refers to this app itself and should be ignored
/// as a foreground target context.
pub fn is_self_app_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "pony-speak" | "pony_speak" | "pony speak" | "pony"
    )
}

/// Extract a clean application name from an executable path (e.g.
/// `C:\Program Files\...\Code.exe` -> `Code`).
fn extract_raw_stem(path: &str) -> Option<&str> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Support both Windows backslash and POSIX slash paths on any host OS.
    let file_name = trimmed.rsplit(['\\', '/']).next()?;
    let stem = Path::new(file_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(file_name)
        .trim();
    if stem.is_empty() {
        None
    } else {
        Some(stem)
    }
}

/// Returns `true` if `path` points to this application's own executable.
pub fn is_self_executable_path(path: &str) -> bool {
    extract_raw_stem(path).is_some_and(is_self_app_name)
}

pub fn extract_app_name_from_path(path: &str) -> Option<String> {
    let stem = extract_raw_stem(path)?;
    if is_self_app_name(stem) {
        None
    } else {
        Some(stem.to_string())
    }
}

/// Classify a foreground application name into a whitelisted coarse category
/// suitable for telemetry and per-app polishing policy.
pub fn classify_app_category(app_name: Option<&str>) -> ActiveAppCategory {
    let Some(name) = app_name else {
        return ActiveAppCategory::Other;
    };
    let lower = name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return ActiveAppCategory::Other;
    }

    match lower.as_str() {
        "wechat" | "weixin" | "qq" | "tim" | "feishu" | "lark" | "dingtalk" | "slack"
        | "discord" | "telegram" | "teams" | "ms-teams" | "whatsapp" | "messages" | "wecom"
        | "wxwork" => ActiveAppCategory::Chat,
        "code" | "code - insiders" | "vscodium" | "codium" | "cursor" | "windsurf" | "zed"
        | "trae" | "kiro" | "antigravity" | "claude" | "chatgpt" | "workbuddy" | "neovide"
        | "idea" | "idea64" | "pycharm" | "pycharm64" | "goland" | "goland64" | "clion"
        | "clion64" | "webstorm" | "webstorm64" | "rider" | "rider64" | "rustrover"
        | "rustrover64" | "devenv" | "xcode" | "windowsterminal" | "wt" | "powershell" | "pwsh"
        | "cmd" | "terminal" | "iterm2" | "alacritty" | "wezterm" | "wezterm-gui" | "warp"
        | "ghostty" | "kitty" | "mintty" | "rio" | "tabby" | "conemu64" => ActiveAppCategory::Ide,
        "outlook" | "olk" | "thunderbird" | "foxmail" | "mail" => ActiveAppCategory::Email,
        "winword" | "word" | "wps" | "notion" | "obsidian" | "typora" | "pages" | "soffice" => {
            ActiveAppCategory::Docs
        }
        "chrome" | "msedge" | "firefox" | "brave" | "safari" | "arc" | "opera" | "vivaldi" => {
            ActiveAppCategory::Browser
        }
        _ => ActiveAppCategory::Other,
    }
}

fn contains_ascii_word(haystack: &str, word: &str) -> bool {
    let bytes = haystack.as_bytes();
    let wlen = word.len();
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(word) {
        let abs = start + pos;
        let before_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
        let after = abs + wlen;
        let after_ok = after == bytes.len() || !bytes[after].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        start = abs + wlen;
    }
    false
}

/// Classify a browser window/tab title locally into a coarse scene category.
/// Check document/mail keywords before generic chat names (e.g. "飞书文档" -> Docs).
pub fn classify_browser_title(title: &str) -> ActiveAppCategory {
    let lower = title.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return ActiveAppCategory::Browser;
    }

    if lower.contains("google docs")
        || lower.contains("飞书云文档")
        || lower.contains("飞书文档")
        || lower.contains("飞书多维表格")
        || lower.contains("feishu docs")
        || lower.contains("lark docs")
        || lower.contains("notion")
        || lower.contains("confluence")
        || lower.contains("yuque")
        || lower.contains("语雀")
        || lower.contains("腾讯文档")
        || lower.contains("石墨文档")
        || lower.contains("overleaf")
        || lower.contains("dropbox paper")
    {
        return ActiveAppCategory::Docs;
    }

    if lower.contains("gmail")
        || lower.contains("outlook")
        || lower.contains("proton mail")
        || lower.contains("fastmail")
        || lower.contains("qq邮箱")
        || lower.contains("网易邮箱")
        || lower.contains("163邮箱")
        || lower.contains("126邮箱")
        || lower.contains("foxmail")
        || lower.contains("收件箱")
        || lower.contains(" - mail")
    {
        return ActiveAppCategory::Email;
    }

    if lower.contains("微信")
        || lower.contains("wechat")
        || lower.contains("飞书")
        || lower.contains("feishu")
        || lower.contains("larksuite")
        || contains_ascii_word(&lower, "lark")
        || lower.contains("钉钉")
        || lower.contains("dingtalk")
        || lower.contains("slack")
        || lower.contains("discord")
        || lower.contains("telegram")
        || lower.contains("whatsapp")
        || lower.contains("microsoft teams")
        || lower.contains("messenger")
    {
        return ActiveAppCategory::Chat;
    }

    if lower.contains("github")
        || lower.contains("gitlab")
        || lower.contains("bitbucket")
        || lower.contains("stack overflow")
        || lower.contains("chatgpt")
        || lower.contains("claude")
        || lower.contains("gemini")
        || lower.contains("deepseek")
        || lower.contains("perplexity")
        || lower.contains("jupyter")
        || lower.contains("colab")
        || lower.contains("codespaces")
        || lower.contains("langfuse")
        || lower.contains("grafana")
        || lower.contains(" - linear")
        || lower.contains("linear.app")
        || lower.contains("jira")
        || lower.contains("vscode")
        || lower.contains("visual studio code")
    {
        return ActiveAppCategory::Ide;
    }

    ActiveAppCategory::Browser
}

/// Classify a foreground window into a coarse scene category, refining browser
/// tabs with local title keywords when available.
pub fn classify_window_category(
    app_name: Option<&str>,
    window_title: Option<&str>,
) -> ActiveAppCategory {
    let base = classify_app_category(app_name);
    if base == ActiveAppCategory::Browser {
        window_title
            .map(classify_browser_title)
            .unwrap_or(ActiveAppCategory::Browser)
    } else {
        base
    }
}

/// Map a coarse scene category to a concise style hint for LLM post-processing.
pub fn style_hint_for_category(category: ActiveAppCategory) -> Option<&'static str> {
    match category {
        ActiveAppCategory::Chat => Some(
            "当前在即时通讯聊天软件中输入：保持简短、自然、偏口语化，不必过度书面或正式，无需添加客套话。",
        ),
        ActiveAppCategory::Ide => Some(
            "当前在代码编辑器、技术工具或 AI 对话中输入：精准保留英文技术术语、API/变量名、命令与符号原样，表达简洁准确。",
        ),
        ActiveAppCategory::Email | ActiveAppCategory::Docs => Some(
            "当前在邮件或文档编辑器中输入：语气偏专业、得体、书面化，注意分段与清晰的结构化表达。",
        ),
        ActiveAppCategory::Browser | ActiveAppCategory::Other => None,
    }
}

/// Map a semantic Decision 2 `scene` classification to a concise, non-expansive
/// polish style hint injected into `<app_context>` (user message prefix, preserving
/// static `system_prompt` KV-cache). Returns `None` for `"general"` or unknown
/// scenes so static app-category hints and intent profiles are preserved rather
/// than downgraded.
pub fn style_hint_for_decision_scene(scene: &str) -> Option<&'static str> {
    match scene.trim().to_ascii_lowercase().as_str() {
        "coding" => Some(
            "当前为编程/技术场景：精准保留英文技术术语、API/变量名、命令与符号原样，表达简洁准确，不擅自增删技术细节。",
        ),
        "chat" => Some(
            "当前为即时聊天场景：保持简短、自然、偏口语化，不必过度书面或正式，无需添加客套话。",
        ),
        "writing" => Some(
            "当前为文档/邮件写作场景：语气得体、书面清晰，注意合理分段与条理，不改变原意或扩写未提及内容。",
        ),
        "ai_prompt" => Some(
            "当前为向 AI 提问或下达指令场景：完整保留用户的需求意图、约束条件与关键术语，表达清晰有条理，不擅自替用户改写或发散需求。",
        ),
        _ => None,
    }
}

/// Map a foreground application name to a concise style hint for LLM
/// post-processing.
pub fn infer_app_style_hint(app_name: &str) -> Option<&'static str> {
    style_hint_for_category(classify_app_category(Some(app_name)))
}

/// Map a foreground window (app name + optional local title) to a concise style
/// hint for LLM post-processing without ever exposing the raw window title.
pub fn infer_window_style_hint(
    app_name: Option<&str>,
    window_title: Option<&str>,
) -> Option<&'static str> {
    style_hint_for_category(classify_window_category(app_name, window_title))
}

/// Capture both the foreground application name and opaque window handle in a
/// single OS query so focus checks remain consistent with the captured app.
#[cfg(target_os = "windows")]
pub fn capture_active_window() -> ActiveWindowContext {
    use windows::core::PWSTR;
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32,
        PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowTextW, GetWindowThreadProcessId,
    };

    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.is_invalid() {
            return ActiveWindowContext::default();
        }
        let raw_hwnd = hwnd.0 as isize;
        let mut pid: u32 = 0;
        if GetWindowThreadProcessId(hwnd, Some(&mut pid)) == 0 || pid == 0 {
            return ActiveWindowContext {
                app_name: None,
                window_title: None,
                window_handle: Some(raw_hwnd),
            };
        }
        let Ok(handle) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else {
            return ActiveWindowContext {
                app_name: None,
                window_title: None,
                window_handle: Some(raw_hwnd),
            };
        };
        let mut buf = [0u16; 1024];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(
            handle,
            PROCESS_NAME_WIN32,
            PWSTR(buf.as_mut_ptr()),
            &mut len,
        )
        .is_ok();
        let _ = CloseHandle(handle);
        if !ok || len == 0 {
            return ActiveWindowContext {
                app_name: None,
                window_title: None,
                window_handle: Some(raw_hwnd),
            };
        }
        let used = (len as usize).min(buf.len());
        let full_path = String::from_utf16_lossy(&buf[..used]);
        if is_self_executable_path(&full_path) {
            // When Pony Speak itself is focused, treat the whole context as empty
            // so we neither pollute app hints nor bind our own overlay HWND.
            return ActiveWindowContext::default();
        }
        let app_name = extract_app_name_from_path(&full_path);
        let mut title_buf = [0u16; 512];
        let title_len = GetWindowTextW(hwnd, &mut title_buf);
        let window_title = if title_len > 0 {
            let used = (title_len as usize).min(title_buf.len());
            let trimmed = String::from_utf16_lossy(&title_buf[..used])
                .trim()
                .to_string();
            (!trimmed.is_empty()).then_some(trimmed)
        } else {
            None
        };
        ActiveWindowContext {
            app_name,
            window_title,
            window_handle: Some(raw_hwnd),
        }
    }
}

/// Return the current foreground window handle (`HWND` as `isize` on Windows).
#[cfg(target_os = "windows")]
pub fn get_foreground_window_handle() -> Option<isize> {
    use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.is_invalid() {
            None
        } else {
            Some(hwnd.0 as isize)
        }
    }
}

/// Must be called on the macOS main thread (`NSWorkspace::frontmostApplication`
/// is not thread-safe).
#[cfg(target_os = "macos")]
pub fn capture_active_window() -> ActiveWindowContext {
    ActiveWindowContext {
        app_name: get_active_app_name(),
        window_title: None,
        window_handle: None,
    }
}

#[cfg(not(target_os = "windows"))]
pub fn get_foreground_window_handle() -> Option<isize> {
    None
}

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
pub fn capture_active_window() -> ActiveWindowContext {
    ActiveWindowContext::default()
}

/// Return the name of the currently focused desktop application, if available.
#[cfg(target_os = "windows")]
pub fn get_active_app_name() -> Option<String> {
    capture_active_window().app_name
}

/// Must be called on the macOS main thread (`NSWorkspace::frontmostApplication`
/// is not thread-safe).
#[cfg(target_os = "macos")]
pub fn get_active_app_name() -> Option<String> {
    use objc2_app_kit::NSWorkspace;

    let workspace = NSWorkspace::sharedWorkspace();
    let app = workspace.frontmostApplication()?;
    let name = app.localizedName()?;
    let s = name.to_string();
    let trimmed = s.trim();
    if trimmed.is_empty() || is_self_app_name(trimmed) {
        None
    } else {
        Some(trimmed.to_string())
    }
}

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
pub fn get_active_app_name() -> Option<String> {
    None
}

/// Must be called on the macOS main thread (`NSWorkspace::frontmostApplication`
/// is not thread-safe). Returns the frontmost external application's PID.
#[cfg(target_os = "macos")]
pub fn get_active_app_pid() -> Option<i32> {
    use objc2_app_kit::NSWorkspace;

    let workspace = NSWorkspace::sharedWorkspace();
    let app = workspace.frontmostApplication()?;
    if let Some(name) = app.localizedName() {
        if is_self_app_name(&name.to_string()) {
            return None;
        }
    }
    let pid = app.processIdentifier();
    (pid > 0).then_some(pid)
}

#[cfg(not(target_os = "macos"))]
pub fn get_active_app_pid() -> Option<i32> {
    None
}

/// Returns `true` for dedicated terminal emulators whose primary viewport
/// always accepts text input even when GPU-rendered (no Win32 caret or UIA
/// text patterns, e.g. Alacritty, WezTerm, mintty, Warp).
pub fn is_terminal_app(app_name: Option<&str>) -> bool {
    let Some(name) = app_name else {
        return false;
    };
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "windowsterminal"
            | "wt"
            | "powershell"
            | "pwsh"
            | "cmd"
            | "alacritty"
            | "wezterm"
            | "wezterm-gui"
            | "mintty"
            | "warp"
    )
}

/// Whether the currently focused UI element in the foreground window accepts
/// direct text input (editable UI Automation control or active Win32 caret).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FocusEditability {
    /// Confirmed editable text input.
    Editable,
    /// Confirmed non-editable (e.g. desktop, read-only document, button, explorer list).
    NotEditable,
    /// Could not determine reliably (non-Windows platform, OS query error, or timeout).
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(any(test, target_os = "windows")), allow(dead_code))]
pub(crate) enum UiaControlKind {
    Edit,
    ComboBox,
    Document,
    Text,
    CustomOrPane,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(any(test, target_os = "windows")), allow(dead_code))]
pub(crate) struct UiaFocusSignals {
    pub is_enabled: bool,
    pub control_kind: UiaControlKind,
    /// `Some(true)` if ValuePattern is supported and read-only,
    /// `Some(false)` if ValuePattern is supported and writable,
    /// `None` if ValuePattern is not supported.
    pub value_read_only: Option<bool>,
    pub has_text_edit_pattern: bool,
    pub has_text_pattern: bool,
    pub has_active_caret: bool,
    pub app_category: ActiveAppCategory,
    pub is_terminal: bool,
}

/// Pure classifier for Windows UI Automation + caret focus signals.
#[cfg_attr(not(any(test, target_os = "windows")), allow(dead_code))]
pub(crate) fn classify_uia_focus_editability(signals: UiaFocusSignals) -> FocusEditability {
    if !signals.is_enabled {
        return FocusEditability::NotEditable;
    }

    // Explicit read-only ValuePattern always wins (prevents ES_READONLY caret false positives).
    if signals.value_read_only == Some(true) {
        return FocusEditability::NotEditable;
    }

    match signals.control_kind {
        UiaControlKind::Edit => FocusEditability::Editable,
        UiaControlKind::ComboBox => {
            if signals.value_read_only == Some(false)
                || signals.has_text_edit_pattern
                || signals.has_active_caret
            {
                FocusEditability::Editable
            } else {
                FocusEditability::NotEditable
            }
        }
        UiaControlKind::Document => {
            if signals.value_read_only == Some(false) || signals.has_text_edit_pattern {
                FocusEditability::Editable
            } else if signals.has_text_pattern
                && matches!(
                    signals.app_category,
                    ActiveAppCategory::Ide | ActiveAppCategory::Docs | ActiveAppCategory::Chat
                )
            {
                // Rich desktop editors (VS Code, Word, Electron chat) often
                // expose Document + TextPattern without ValuePattern.
                FocusEditability::Editable
            } else if signals.is_terminal {
                FocusEditability::Editable
            } else {
                FocusEditability::NotEditable
            }
        }
        UiaControlKind::Text => {
            // Windows Terminal's TermControl reports UIA_TextControlTypeId + TextPattern
            // (and never ValuePattern). Keep static Text labels in Browser/Explorer blocked.
            if (signals.has_text_pattern && signals.app_category == ActiveAppCategory::Ide)
                || signals.is_terminal
            {
                FocusEditability::Editable
            } else {
                FocusEditability::NotEditable
            }
        }
        UiaControlKind::CustomOrPane => {
            if signals.value_read_only == Some(false)
                || signals.has_text_edit_pattern
                || signals.has_active_caret
                || signals.is_terminal
            {
                FocusEditability::Editable
            } else {
                FocusEditability::NotEditable
            }
        }
        UiaControlKind::Other => {
            if signals.is_terminal && !signals.has_text_pattern && signals.value_read_only.is_none()
            {
                // GPU-rendered terminals (Alacritty, WezTerm, Warp) expose a bare Window control.
                FocusEditability::Editable
            } else {
                FocusEditability::NotEditable
            }
        }
    }
}

/// Decide whether focus-change protection should fall back to clipboard-only copy.
///
/// - When the foreground window did not change (neither during recording nor
///   after stop), always paste directly.
/// - When the foreground window changed at any point (during recording or
///   during post-stop transcription/polishing), allow direct paste if the new
///   focused control is confirmed editable; otherwise fall back to clipboard
///   copy so we never blindly paste into desktop, File Explorer, or read-only surfaces.
pub fn should_block_paste_on_focus_change(
    focus_changed: bool,
    focus_editability: FocusEditability,
) -> bool {
    focus_changed && focus_editability != FocusEditability::Editable
}

/// Probe Win32 `GetGUIThreadInfo` for a visible, non-empty caret in `hwnd`'s thread.
#[cfg(target_os = "windows")]
fn has_active_win32_caret(hwnd: windows::Win32::Foundation::HWND) -> bool {
    use windows::Win32::UI::WindowsAndMessaging::{
        GetGUIThreadInfo, GetWindowThreadProcessId, GUITHREADINFO, GUI_CARETBLINKING,
    };

    unsafe {
        if hwnd.is_invalid() {
            return false;
        }
        let thread_id = GetWindowThreadProcessId(hwnd, None);
        if thread_id == 0 {
            return false;
        }
        let mut gui_info = GUITHREADINFO {
            cbSize: std::mem::size_of::<GUITHREADINFO>() as u32,
            ..Default::default()
        };
        if GetGUIThreadInfo(thread_id, &mut gui_info).is_ok()
            && !gui_info.hwndCaret.is_invalid()
            && (gui_info.rcCaret.right > gui_info.rcCaret.left
                || gui_info.rcCaret.bottom > gui_info.rcCaret.top)
        {
            // Require either active blinking or a valid focused caret rect.
            let _ = GUI_CARETBLINKING;
            return true;
        }
        false
    }
}

/// Detect whether the currently focused UI element in the foreground window
/// accepts text input.
///
/// Runs UI Automation on a dedicated, bounded-timeout (250ms) MTA worker thread
/// so a hung foreground application can never stall the paste pipeline or conflict
/// with STA apartments. Falls back to Win32 `GetGUIThreadInfo` caret detection
/// only when UIA fails or times out.
#[cfg(target_os = "windows")]
pub fn detect_foreground_focus_editability() -> FocusEditability {
    use std::sync::mpsc;
    use std::time::Duration;
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER,
        COINIT_MULTITHREADED,
    };
    use windows::Win32::UI::Accessibility::{
        CUIAutomation, IUIAutomation, IUIAutomationTextEditPattern, IUIAutomationTextPattern,
        IUIAutomationValuePattern, UIA_ComboBoxControlTypeId, UIA_CustomControlTypeId,
        UIA_DocumentControlTypeId, UIA_EditControlTypeId, UIA_PaneControlTypeId,
        UIA_TextControlTypeId, UIA_TextEditPatternId, UIA_TextPatternId, UIA_ValuePatternId,
    };
    use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;

    const UIA_PROBE_TIMEOUT: Duration = Duration::from_millis(250);

    // Snapshot foreground app & caret once before spawning the bounded UIA probe.
    let active_ctx = capture_active_window();
    // If Pony Speak itself is focused, never treat it as an external editable target.
    if active_ctx.window_handle.is_none() && active_ctx.app_name.is_none() {
        return FocusEditability::NotEditable;
    }
    let app_category = active_ctx.category();
    let is_terminal = is_terminal_app(active_ctx.app_name.as_deref());
    let has_active_caret = unsafe { has_active_win32_caret(GetForegroundWindow()) };

    let (tx, rx) = mpsc::sync_channel(1);
    let spawn_res = std::thread::Builder::new()
        .name("uia-focus-probe".into())
        .spawn(move || {
            struct ComGuard(bool);
            impl Drop for ComGuard {
                fn drop(&mut self) {
                    if self.0 {
                        unsafe {
                            CoUninitialize();
                        }
                    }
                }
            }

            let result = unsafe {
                let co_init_hr = CoInitializeEx(None, COINIT_MULTITHREADED);
                if co_init_hr.is_err() {
                    log::debug!("UIA CoInitializeEx failed: {:?}", co_init_hr);
                    return;
                }
                let _com_guard = ComGuard(true);

                let automation: IUIAutomation =
                    match CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER) {
                        Ok(a) => a,
                        Err(e) => {
                            log::debug!("UIA CoCreateInstance failed: {e}");
                            return;
                        }
                    };

                let element = match automation.GetFocusedElement() {
                    Ok(el) => el,
                    Err(e) => {
                        log::debug!("UIA GetFocusedElement failed: {e}");
                        return;
                    }
                };

                let is_enabled = element
                    .CurrentIsEnabled()
                    .map(|b| b.as_bool())
                    .unwrap_or(true);

                let control_type = match element.CurrentControlType() {
                    Ok(ct) => ct,
                    Err(e) => {
                        log::debug!("UIA CurrentControlType failed: {e}");
                        return;
                    }
                };

                let control_kind = if control_type == UIA_EditControlTypeId {
                    UiaControlKind::Edit
                } else if control_type == UIA_ComboBoxControlTypeId {
                    UiaControlKind::ComboBox
                } else if control_type == UIA_DocumentControlTypeId {
                    UiaControlKind::Document
                } else if control_type == UIA_TextControlTypeId {
                    UiaControlKind::Text
                } else if control_type == UIA_CustomControlTypeId
                    || control_type == UIA_PaneControlTypeId
                {
                    UiaControlKind::CustomOrPane
                } else {
                    UiaControlKind::Other
                };

                let value_read_only = element
                    .GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                    .ok()
                    .and_then(|pattern| pattern.CurrentIsReadOnly().ok())
                    .map(|b| b.as_bool());

                let has_text_edit_pattern = element
                    .GetCurrentPatternAs::<IUIAutomationTextEditPattern>(UIA_TextEditPatternId)
                    .is_ok();
                let has_text_pattern = element
                    .GetCurrentPatternAs::<IUIAutomationTextPattern>(UIA_TextPatternId)
                    .is_ok();

                classify_uia_focus_editability(UiaFocusSignals {
                    is_enabled,
                    control_kind,
                    value_read_only,
                    has_text_edit_pattern,
                    has_text_pattern,
                    has_active_caret,
                    app_category,
                    is_terminal,
                })
            };
            let _ = tx.send(result);
        });

    if spawn_res.is_ok() {
        if let Ok(editability) = rx.recv_timeout(UIA_PROBE_TIMEOUT) {
            return editability;
        }
        log::debug!("UIA focus editability probe timed out or failed; using fallback");
    }

    // Fallback when UIA is unavailable or timed out.
    if has_active_caret || is_terminal {
        FocusEditability::Editable
    } else {
        FocusEditability::Unknown
    }
}

#[cfg(not(target_os = "windows"))]
pub fn detect_foreground_focus_editability() -> FocusEditability {
    FocusEditability::Unknown
}

#[cfg(test)]
mod tests {
    use super::{
        classify_app_category, extract_app_name_from_path, infer_app_style_hint, ActiveAppCategory,
    };

    #[test]
    fn extracts_app_name_from_windows_and_posix_paths() {
        assert_eq!(
            extract_app_name_from_path(
                r"C:\Users\me\AppData\Local\Programs\Microsoft VS Code\Code.exe"
            ),
            Some("Code".to_string())
        );
        assert_eq!(
            extract_app_name_from_path(r"C:\Program Files\Tencent\WeChat\WeChat.exe"),
            Some("WeChat".to_string())
        );
        assert_eq!(
            extract_app_name_from_path("/Applications/Slack.app/Contents/MacOS/Slack"),
            Some("Slack".to_string())
        );
        assert_eq!(extract_app_name_from_path("   "), None);
    }

    #[test]
    fn classifies_app_categories_safely() {
        assert_eq!(
            classify_app_category(Some("WeChat")),
            ActiveAppCategory::Chat
        );
        assert_eq!(classify_app_category(Some("Code")), ActiveAppCategory::Ide);
        assert_eq!(
            classify_app_category(Some("OUTLOOK")),
            ActiveAppCategory::Email
        );
        assert_eq!(
            classify_app_category(Some("Notion")),
            ActiveAppCategory::Docs
        );
        assert_eq!(
            classify_app_category(Some("chrome")),
            ActiveAppCategory::Browser
        );
        assert_eq!(
            classify_app_category(Some("SecretInternalTool")),
            ActiveAppCategory::Other
        );
        assert_eq!(classify_app_category(None), ActiveAppCategory::Other);
    }

    #[test]
    fn infers_style_hints_for_known_apps() {
        assert!(infer_app_style_hint("WeChat").unwrap().contains("即时通讯"));
        assert!(infer_app_style_hint("Code").unwrap().contains("代码编辑器"));
        assert!(infer_app_style_hint("OUTLOOK")
            .unwrap()
            .contains("邮件或文档"));
        assert_eq!(infer_app_style_hint("chrome"), None);
    }

    #[test]
    fn ignores_self_app_names() {
        assert!(super::is_self_app_name("Pony Speak"));
        assert!(super::is_self_app_name("pony-speak"));
        assert_eq!(extract_app_name_from_path(r"C:\Apps\pony-speak.exe"), None);
    }

    #[test]
    fn classifies_uia_editable_and_non_editable_controls() {
        use super::{
            classify_uia_focus_editability, FocusEditability, UiaControlKind, UiaFocusSignals,
        };

        // Standard writable edit control
        assert_eq!(
            classify_uia_focus_editability(UiaFocusSignals {
                is_enabled: true,
                control_kind: UiaControlKind::Edit,
                value_read_only: Some(false),
                has_text_edit_pattern: false,
                has_text_pattern: true,
                has_active_caret: true,
                app_category: ActiveAppCategory::Browser,
                is_terminal: false,
            }),
            FocusEditability::Editable
        );

        // Read-only edit control with caret still blocked (ES_READONLY protection)
        assert_eq!(
            classify_uia_focus_editability(UiaFocusSignals {
                is_enabled: true,
                control_kind: UiaControlKind::Edit,
                value_read_only: Some(true),
                has_text_edit_pattern: false,
                has_text_pattern: true,
                has_active_caret: true,
                app_category: ActiveAppCategory::Browser,
                is_terminal: false,
            }),
            FocusEditability::NotEditable
        );

        // Read-only browser document (clicked webpage background)
        assert_eq!(
            classify_uia_focus_editability(UiaFocusSignals {
                is_enabled: true,
                control_kind: UiaControlKind::Document,
                value_read_only: None,
                has_text_edit_pattern: false,
                has_text_pattern: true,
                has_active_caret: false,
                app_category: ActiveAppCategory::Browser,
                is_terminal: false,
            }),
            FocusEditability::NotEditable
        );

        // Browser contenteditable document with TextEditPattern
        assert_eq!(
            classify_uia_focus_editability(UiaFocusSignals {
                is_enabled: true,
                control_kind: UiaControlKind::Document,
                value_read_only: None,
                has_text_edit_pattern: true,
                has_text_pattern: true,
                has_active_caret: false,
                app_category: ActiveAppCategory::Browser,
                is_terminal: false,
            }),
            FocusEditability::Editable
        );

        // Windows Terminal TermControl (UIA_TextControlTypeId + TextPattern)
        assert_eq!(
            classify_uia_focus_editability(UiaFocusSignals {
                is_enabled: true,
                control_kind: UiaControlKind::Text,
                value_read_only: None,
                has_text_edit_pattern: false,
                has_text_pattern: true,
                has_active_caret: false,
                app_category: ActiveAppCategory::Ide,
                is_terminal: true,
            }),
            FocusEditability::Editable
        );

        // Static Text label in Browser/Explorer remains NotEditable
        assert_eq!(
            classify_uia_focus_editability(UiaFocusSignals {
                is_enabled: true,
                control_kind: UiaControlKind::Text,
                value_read_only: None,
                has_text_edit_pattern: false,
                has_text_pattern: true,
                has_active_caret: false,
                app_category: ActiveAppCategory::Browser,
                is_terminal: false,
            }),
            FocusEditability::NotEditable
        );

        // GPU-rendered terminal (Alacritty / WezTerm) exposing bare Window control
        assert_eq!(
            classify_uia_focus_editability(UiaFocusSignals {
                is_enabled: true,
                control_kind: UiaControlKind::Other,
                value_read_only: None,
                has_text_edit_pattern: false,
                has_text_pattern: false,
                has_active_caret: false,
                app_category: ActiveAppCategory::Ide,
                is_terminal: true,
            }),
            FocusEditability::Editable
        );

        // Editable ComboBox (e.g. browser address bar) vs dropdown-only ComboBox
        assert_eq!(
            classify_uia_focus_editability(UiaFocusSignals {
                is_enabled: true,
                control_kind: UiaControlKind::ComboBox,
                value_read_only: Some(false),
                has_text_edit_pattern: false,
                has_text_pattern: false,
                has_active_caret: false,
                app_category: ActiveAppCategory::Browser,
                is_terminal: false,
            }),
            FocusEditability::Editable
        );
        assert_eq!(
            classify_uia_focus_editability(UiaFocusSignals {
                is_enabled: true,
                control_kind: UiaControlKind::ComboBox,
                value_read_only: Some(true),
                has_text_edit_pattern: false,
                has_text_pattern: false,
                has_active_caret: false,
                app_category: ActiveAppCategory::Other,
                is_terminal: false,
            }),
            FocusEditability::NotEditable
        );

        // Custom/Pane input with active caret or TextEditPattern vs plain container pane
        assert_eq!(
            classify_uia_focus_editability(UiaFocusSignals {
                is_enabled: true,
                control_kind: UiaControlKind::CustomOrPane,
                value_read_only: None,
                has_text_edit_pattern: false,
                has_text_pattern: false,
                has_active_caret: true,
                app_category: ActiveAppCategory::Chat,
                is_terminal: false,
            }),
            FocusEditability::Editable
        );
        assert_eq!(
            classify_uia_focus_editability(UiaFocusSignals {
                is_enabled: true,
                control_kind: UiaControlKind::CustomOrPane,
                value_read_only: None,
                has_text_edit_pattern: false,
                has_text_pattern: false,
                has_active_caret: false,
                app_category: ActiveAppCategory::Other,
                is_terminal: false,
            }),
            FocusEditability::NotEditable
        );

        // Non-editable controls (button / desktop list item) and disabled edit
        assert_eq!(
            classify_uia_focus_editability(UiaFocusSignals {
                is_enabled: true,
                control_kind: UiaControlKind::Other,
                value_read_only: Some(false),
                has_text_edit_pattern: false,
                has_text_pattern: false,
                has_active_caret: false,
                app_category: ActiveAppCategory::Other,
                is_terminal: false,
            }),
            FocusEditability::NotEditable
        );
        assert_eq!(
            classify_uia_focus_editability(UiaFocusSignals {
                is_enabled: false,
                control_kind: UiaControlKind::Edit,
                value_read_only: Some(false),
                has_text_edit_pattern: true,
                has_text_pattern: true,
                has_active_caret: true,
                app_category: ActiveAppCategory::Chat,
                is_terminal: false,
            }),
            FocusEditability::NotEditable
        );
    }

    #[test]
    fn focus_change_blocks_only_when_switched_to_non_editable_target() {
        use super::{should_block_paste_on_focus_change, FocusEditability};

        // Unchanged window never blocks
        assert!(!should_block_paste_on_focus_change(
            false,
            FocusEditability::NotEditable
        ));

        // Switched window + editable input -> paste directly
        assert!(!should_block_paste_on_focus_change(
            true,
            FocusEditability::Editable
        ));

        // Switched window + non-editable or unknown -> fall back to clipboard
        assert!(should_block_paste_on_focus_change(
            true,
            FocusEditability::NotEditable
        ));
        assert!(should_block_paste_on_focus_change(
            true,
            FocusEditability::Unknown
        ));
    }

    #[test]
    fn browser_tab_titles_refine_polish_category_without_affecting_process_category() {
        use super::{classify_browser_title, infer_window_style_hint, ActiveWindowContext};
        let docs_ctx = ActiveWindowContext {
            app_name: Some("chrome".to_string()),
            window_title: Some("Q4 规划 - 飞书云文档 - Google Chrome".to_string()),
            window_handle: Some(1),
        };
        assert_eq!(docs_ctx.category(), ActiveAppCategory::Browser);
        assert_eq!(docs_ctx.polish_category(), ActiveAppCategory::Docs);
        assert!(infer_window_style_hint(
            docs_ctx.app_name.as_deref(),
            docs_ctx.window_title.as_deref()
        )
        .unwrap()
        .contains("邮件或文档"));

        let chat_ctx = ActiveWindowContext {
            app_name: Some("msedge".to_string()),
            window_title: Some("研发群 - 飞书 - Microsoft Edge".to_string()),
            window_handle: Some(2),
        };
        assert_eq!(chat_ctx.category(), ActiveAppCategory::Browser);
        assert_eq!(chat_ctx.polish_category(), ActiveAppCategory::Chat);

        let mail_ctx = ActiveWindowContext {
            app_name: Some("chrome".to_string()),
            window_title: Some("收件箱 (3) - Gmail".to_string()),
            window_handle: Some(3),
        };
        assert_eq!(mail_ctx.polish_category(), ActiveAppCategory::Email);

        let tech_ctx = ActiveWindowContext {
            app_name: Some("chrome".to_string()),
            window_title: Some("lanhui100/pony-speak · GitHub".to_string()),
            window_handle: Some(4),
        };
        assert_eq!(tech_ctx.polish_category(), ActiveAppCategory::Ide);

        let ai_ctx = ActiveWindowContext {
            app_name: Some("chrome".to_string()),
            window_title: Some("Gemini - Google Chrome".to_string()),
            window_handle: Some(5),
        };
        assert_eq!(ai_ctx.polish_category(), ActiveAppCategory::Ide);

        // Avoid false positives on substrings like Clark/Skylark or Linear Algebra
        assert_eq!(
            classify_browser_title("Clark Kent - Wikipedia"),
            ActiveAppCategory::Browser
        );
        assert_eq!(
            classify_browser_title("Linear Algebra Notes"),
            ActiveAppCategory::Browser
        );
        assert_eq!(
            classify_browser_title("Roadmap - Feishu Docs"),
            ActiveAppCategory::Docs
        );
        // Debug formatting must never leak raw window_title
        let dbg = format!("{:?}", docs_ctx);
        assert!(!dbg.contains("Q4 规划"));
        assert!(dbg.contains("<redacted len="));

        let generic_ctx = ActiveWindowContext {
            app_name: Some("chrome".to_string()),
            window_title: Some("Hacker News - Google Chrome".to_string()),
            window_handle: Some(6),
        };
        assert_eq!(generic_ctx.polish_category(), ActiveAppCategory::Browser);
        assert!(infer_window_style_hint(
            generic_ctx.app_name.as_deref(),
            generic_ctx.window_title.as_deref()
        )
        .is_none());
    }

    #[test]
    fn style_hint_for_decision_scene_maps_four_specific_scenes_and_preserves_general_fallback() {
        use super::style_hint_for_decision_scene;
        assert!(style_hint_for_decision_scene("coding")
            .unwrap()
            .contains("编程"));
        assert!(style_hint_for_decision_scene("CHAT")
            .unwrap()
            .contains("聊天"));
        assert!(style_hint_for_decision_scene("writing")
            .unwrap()
            .contains("写作"));
        assert!(style_hint_for_decision_scene("ai_prompt")
            .unwrap()
            .contains("AI"));
        assert!(style_hint_for_decision_scene("general").is_none());
        assert!(style_hint_for_decision_scene("unknown").is_none());
    }
}
