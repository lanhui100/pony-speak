// Prevents additional console window on Windows in release, DO NOT REMOVE!!
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use clap::Parser;
use pony_speak_app_lib::CliArgs;

fn main() {
    // Let users pick GTK's display backend even inside the AppImage, whose
    // launch hook forces GDK_BACKEND=x11 over the user's own value (#1729,
    // #2034; hook workaround for tauri-apps/tauri#8541). Runs first so GTK
    // never sees the forced value.
    #[cfg(target_os = "linux")]
    pony_speak_app_lib::apply_pony_speak_gdk_backend();

    pony_speak_app_lib::webkit_renderer::apply();

    #[cfg(target_os = "windows")]
    {
        // Avoid overlay/capture layer crashes (#2049). Set before backend
        // initialization, preserving user overrides.
        if std::env::var_os("VK_LOADER_LAYERS_DISABLE").is_none()
            && !pony_speak_app_lib::env_flag_enabled("PONY_SPEAK_KEEP_VULKAN_IMPLICIT_LAYERS")
        {
            std::env::set_var("VK_LOADER_LAYERS_DISABLE", "~implicit~");
        }
    }

    #[cfg(target_os = "linux")]
    pony_speak_app_lib::disable_gamescope_wsi_layer();

    // Avoid ggml-metal residency-set teardown assertions when a native engine
    // outlives the Tauri shutdown sequence (#1902). Must run in the binary shell
    // before transcribe-cpp initializes Metal.
    #[cfg(target_os = "macos")]
    if std::env::var("PONY_SPEAK_METAL_RESIDENCY").as_deref() == Ok("1") {
        std::env::remove_var("GGML_METAL_NO_RESIDENCY");
    } else {
        std::env::set_var("GGML_METAL_NO_RESIDENCY", "1");
    }

    // Pin glibc's dynamic mmap threshold before the first large allocation (#1792).
    pony_speak_app_lib::init_allocator();

    // Transcription worker: runs transcribe.cpp in isolation and never touches
    // Tauri, the CLI, or single-instance handling. Checked after the env setup
    // above so the worker inherits it (e.g. the Vulkan layer opt-out).
    if pony_speak_app_lib::engine_supervisor::is_worker_invocation() {
        std::process::exit(pony_speak_app_lib::engine_supervisor::run_worker());
    }

    // Detect portable mode before parsing CLI/launching the library.
    pony_speak_app_lib::portable::init();

    let cli_args = CliArgs::parse();
    let console_log_spec = std::env::var("RUST_LOG").ok();
    let config = pony_speak_app_lib::PonySpeakConfig::from_standalone(cli_args, console_log_spec);
    match pony_speak_app_lib::run_with_config(config) {
        Ok(0) => {}
        Ok(code) => std::process::exit(code),
        Err(err) => {
            eprintln!("Pony Speak exited with error: {err}");
            std::process::exit(1);
        }
    }
}
