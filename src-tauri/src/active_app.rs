//! Detect the currently focused desktop application so LLM post-processing can
//! adapt tone and formatting (e.g., casual in IM chat, code-preserving in IDEs,
//! formal in email/documents).

use std::path::Path;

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
pub fn extract_app_name_from_path(path: &str) -> Option<String> {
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
    if stem.is_empty() || is_self_app_name(stem) {
        None
    } else {
        Some(stem.to_string())
    }
}

/// Map a foreground application name to a concise style hint for LLM
/// post-processing.
pub fn infer_app_style_hint(app_name: &str) -> Option<&'static str> {
    let lower = app_name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return None;
    }

    match lower.as_str() {
        // Instant messaging / chat
        "wechat" | "weixin" | "qq" | "tim" | "feishu" | "lark" | "dingtalk" | "slack"
        | "discord" | "telegram" | "teams" | "ms-teams" | "whatsapp" | "messages" | "wecom"
        | "wxwork" => Some(
            "当前在即时通讯聊天软件中输入：保持简短、自然、偏口语化，不必过度书面或正式，无需添加客套话。",
        ),
        // Code editors & terminals
        "code" | "cursor" | "windsurf" | "zed" | "idea64" | "pycharm64" | "goland64"
        | "clion64" | "webstorm64" | "rider64" | "rustrover64" | "devenv" | "xcode"
        | "windowsterminal" | "wt" | "powershell" | "pwsh" | "cmd" | "terminal" | "iterm2"
        | "alacritty" | "wezterm" | "wezterm-gui" | "warp" => Some(
            "当前在代码编辑器或终端中输入：精准保留英文技术术语、API/变量名、命令与符号原样，表达简洁准确。",
        ),
        // Email & formal documents
        "outlook" | "olk" | "thunderbird" | "foxmail" | "mail" | "winword" | "word" | "wps"
        | "notion" | "obsidian" | "typora" | "pages" | "soffice" => Some(
            "当前在邮件或文档编辑器中输入：语气偏专业、得体、书面化，注意分段与清晰的结构化表达。",
        ),
        _ => None,
    }
}

/// Return the name of the currently focused desktop application, if available.
#[cfg(target_os = "windows")]
pub fn get_active_app_name() -> Option<String> {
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
            return None;
        }
        let mut pid: u32 = 0;
        if GetWindowThreadProcessId(hwnd, Some(&mut pid)) == 0 || pid == 0 {
            return None;
        }
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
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
            return None;
        }
        let used = (len as usize).min(buf.len());
        let full_path = String::from_utf16_lossy(&buf[..used]);
        extract_app_name_from_path(&full_path)
    }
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
    use super::{extract_app_name_from_path, infer_app_style_hint};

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
        assert!(super::is_self_app_name("Pony Speak"));
        assert_eq!(extract_app_name_from_path(r"C:\Apps\pony-speak.exe"), None);
    }
}
