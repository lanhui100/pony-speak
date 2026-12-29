//! Embeddable, framework-agnostic core library for Pony Speak.
//!
//! Contains pure Rust domain types and algorithms (structured errors, secret
//! sanitization, and deterministic XML context budgeting) with zero Tauri,
//! GUI, CLI, or process-global runtime dependencies so host applications can
//! embed it directly.

pub mod context;
pub mod error;

pub use error::PonySpeakError;
