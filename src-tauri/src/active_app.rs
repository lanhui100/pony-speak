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
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ActiveWindowContext {
    pub app_name: Option<String>,
    /// Platform foreground window handle (Windows `HWND` as `isize`, `None` on
    /// platforms that do not expose a comparable handle).
    pub window_handle: Option<isize>,
}

impl ActiveWindowContext {
    pub fn category(&self) -> ActiveAppCategory {
        classify_app_category(self.app_name.as_deref())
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
        "code" | "cursor" | "windsurf" | "zed" | "idea64" | "pycharm64" | "goland64"
        | "clion64" | "webstorm64" | "rider64" | "rustrover64" | "devenv" | "xcode"
        | "windowsterminal" | "wt" | "powershell" | "pwsh" | "cmd" | "terminal" | "iterm2"
        | "alacritty" | "wezterm" | "wezterm-gui" | "warp" => ActiveAppCategory::Ide,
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

/// Map a foreground application name to a concise style hint for LLM
/// post-processing.
pub fn infer_app_style_hint(app_name: &str) -> Option<&'static str> {
    match classify_app_category(Some(app_name)) {
        ActiveAppCategory::Chat => Some(
            "当前在即时通讯聊天软件中输入：保持简短、自然、偏口语化，不必过度书面或正式，无需添加客套话。",
        ),
        ActiveAppCategory::Ide => Some(
            "当前在代码编辑器或终端中输入：精准保留英文技术术语、API/变量名、命令与符号原样，表达简洁准确。",
        ),
        ActiveAppCategory::Email | ActiveAppCategory::Docs => Some(
            "当前在邮件或文档编辑器中输入：语气偏专业、得体、书面化，注意分段与清晰的结构化表达。",
        ),
        ActiveAppCategory::Browser | ActiveAppCategory::Other => None,
    }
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
    use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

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
                window_handle: Some(raw_hwnd),
            };
        }
        let Ok(handle) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else {
            return ActiveWindowContext {
                app_name: None,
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
        ActiveWindowContext {
            app_name,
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
}
