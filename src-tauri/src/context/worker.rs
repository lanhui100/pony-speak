//! Single resident background context worker with single-slot overwrite
//! mailbox, generation checking, per-target circuit breaker, and cancellation
//! token support.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

use super::memory::{SessionKey, WindowSessionMemory};
use super::DesktopContextSnapshot;
use crate::active_app::ActiveWindowContext;

/// Per-call timeout threshold after which a probe counts toward the circuit
/// breaker.
pub const WORKER_SLOW_THRESHOLD: Duration = Duration::from_millis(250);
/// Relaxed threshold when L2 on-device OCR (including CPU PaddleOCR) or L3
/// screenshot capture is active.
pub const WORKER_OCR_SLOW_THRESHOLD: Duration = Duration::from_millis(4000);
/// Consecutive slow/timeout probes before tripping the circuit breaker.
pub const CIRCUIT_BREAKER_THRESHOLD: u32 = 2;
/// Cooldown duration while the circuit breaker is open for a misbehaving HWND.
pub const CIRCUIT_BREAKER_COOLDOWN: Duration = Duration::from_secs(30);

/// Work item submitted to the resident context worker.
pub struct ContextRequest {
    pub session_id: u64,
    pub generation: u64,
    pub window: ActiveWindowContext,
    pub owner_pid: Option<i32>,
    pub editor_enabled: bool,
    pub ocr_enabled: bool,
    pub multimodal_enabled: bool,
    pub excluded_apps: Vec<String>,
    pub cancel: Arc<AtomicBool>,
    pub reply: oneshot::Sender<Option<DesktopContextSnapshot>>,
}

/// Disambiguated circuit-breaker key so window handles and macOS owner PIDs
/// never collide in the same keyspace and both `request_async` and
/// `worker_loop` check/record under the exact same key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum TargetKey {
    Window(isize),
    Pid(i32),
}

/// Separate L1 (editor UIA) from L2/L3 (OCR/screenshot) circuit breakers so
/// slow on-device OCR never trips the breaker for fast L1 editor reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CircuitKey {
    target: TargetKey,
    heavy_ocr: bool,
}

impl TargetKey {
    fn from_request(window_handle: Option<isize>, owner_pid: Option<i32>) -> Option<Self> {
        window_handle
            .map(TargetKey::Window)
            .or_else(|| owner_pid.map(TargetKey::Pid))
    }
}

struct CircuitState {
    consecutive_slow: u32,
    open_until: Option<Instant>,
}

struct Mailbox {
    slot: Mutex<Option<ContextRequest>>,
    notify: Condvar,
}

/// Resident single-thread context collector worker.
pub struct ContextWorker {
    mailbox: Arc<Mailbox>,
    generation: Arc<AtomicU64>,
    circuit: Arc<Mutex<HashMap<CircuitKey, CircuitState>>>,
}

impl Default for ContextWorker {
    fn default() -> Self {
        Self::new(Arc::new(Mutex::new(WindowSessionMemory::new())))
    }
}

impl ContextWorker {
    pub fn new(memory: Arc<Mutex<WindowSessionMemory>>) -> Self {
        Self::with_ocr_manager(memory, None)
    }

    pub fn with_ocr_manager(
        memory: Arc<Mutex<WindowSessionMemory>>,
        ocr_manager: Option<Arc<super::ocr_manager::OcrModelManager>>,
    ) -> Self {
        let mailbox = Arc::new(Mailbox {
            slot: Mutex::new(None),
            notify: Condvar::new(),
        });
        let circuit: Arc<Mutex<HashMap<CircuitKey, CircuitState>>> =
            Arc::new(Mutex::new(HashMap::new()));

        let generation = Arc::new(AtomicU64::new(0));
        let mb_clone = Arc::clone(&mailbox);
        let cb_clone = Arc::clone(&circuit);
        let gen_clone = Arc::clone(&generation);

        let _ = std::thread::Builder::new()
            .name("context-collector-worker".into())
            .spawn(move || {
                worker_loop(mb_clone, cb_clone, gen_clone, memory, ocr_manager);
            });

        Self {
            mailbox,
            generation,
            circuit,
        }
    }

    /// Submit a non-blocking collection request. Overwrites any unconsumed
    /// older request sitting in the single-slot mailbox so short rapid presses
    /// never build up a backlog.
    #[allow(clippy::too_many_arguments)]
    pub fn request_async(
        &self,
        session_id: u64,
        window: ActiveWindowContext,
        owner_pid: Option<i32>,
        editor_enabled: bool,
        ocr_enabled: bool,
        multimodal_enabled: bool,
        excluded_apps: Vec<String>,
        cancel: Arc<AtomicBool>,
    ) -> oneshot::Receiver<Option<DesktopContextSnapshot>> {
        let (tx, rx) = oneshot::channel();
        let mut effective_editor = editor_enabled;
        let mut effective_ocr = ocr_enabled;
        let mut effective_multimodal = multimodal_enabled;
        if let Some(target_key) = TargetKey::from_request(window.window_handle, owner_pid) {
            let now = Instant::now();
            if effective_editor
                && self.is_circuit_open(
                    CircuitKey {
                        target: target_key,
                        heavy_ocr: false,
                    },
                    now,
                )
            {
                effective_editor = false;
            }
            if (effective_ocr || effective_multimodal)
                && self.is_circuit_open(
                    CircuitKey {
                        target: target_key,
                        heavy_ocr: true,
                    },
                    now,
                )
            {
                effective_ocr = false;
                effective_multimodal = false;
            }
        }
        if !effective_editor && !effective_ocr && !effective_multimodal {
            let _ = tx.send(None);
            return rx;
        }

        let gen = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        let req = ContextRequest {
            session_id,
            generation: gen,
            window,
            owner_pid,
            editor_enabled: effective_editor,
            ocr_enabled: effective_ocr,
            multimodal_enabled: effective_multimodal,
            excluded_apps,
            cancel,
            reply: tx,
        };

        if let Ok(mut guard) = self.mailbox.slot.lock() {
            // Overwrite any stale unconsumed request; its dropped `reply`
            // channel immediately signals cancellation to the superseded caller.
            *guard = Some(req);
            self.mailbox.notify.notify_one();
        }
        rx
    }

    /// Check whether the circuit breaker is open for `target_key`.
    fn is_circuit_open(&self, target_key: CircuitKey, now: Instant) -> bool {
        let Ok(mut guard) = self.circuit.lock() else {
            return false;
        };
        if let Some(state) = guard.get_mut(&target_key) {
            if let Some(until) = state.open_until {
                if now < until {
                    return true;
                }
                state.open_until = None;
                state.consecutive_slow = 0;
            }
        }
        false
    }
}

fn record_probe_duration(
    circuit: &Mutex<HashMap<CircuitKey, CircuitState>>,
    target_key: Option<CircuitKey>,
    elapsed: Duration,
    threshold: Duration,
    now: Instant,
) {
    let Some(key) = target_key else {
        return;
    };
    let Ok(mut guard) = circuit.lock() else {
        return;
    };
    if guard.len() > 64 {
        guard.retain(|_, s| s.open_until.is_some_and(|u| now < u));
    }
    let entry = guard.entry(key).or_insert(CircuitState {
        consecutive_slow: 0,
        open_until: None,
    });
    if elapsed >= threshold {
        entry.consecutive_slow += 1;
        if entry.consecutive_slow >= CIRCUIT_BREAKER_THRESHOLD {
            entry.open_until = Some(now + CIRCUIT_BREAKER_COOLDOWN);
            log::warn!(
                "Context collector circuit breaker tripped for target {:?} ({:?})",
                key,
                elapsed
            );
        }
    } else {
        entry.consecutive_slow = 0;
        entry.open_until = None;
    }
}

/// Look up cached `(phash, terms)` for a resolved window directly from the
/// shared `WindowSessionMemory` (used on macOS after resolving `window_handle`
/// and `window_title` on the worker thread).
#[allow(dead_code)]
pub fn lookup_resolved_ocr_cache(
    memory: &Mutex<WindowSessionMemory>,
    window: &ActiveWindowContext,
) -> Option<(u64, Vec<String>)> {
    let key = SessionKey::from_window(window, None);
    memory
        .lock()
        .ok()
        .and_then(|m| m.lookup_ocr_cache(&key, Instant::now()))
}

fn worker_loop(
    mailbox: Arc<Mailbox>,
    circuit: Arc<Mutex<HashMap<CircuitKey, CircuitState>>>,
    latest_generation: Arc<AtomicU64>,
    memory: Arc<Mutex<WindowSessionMemory>>,
    ocr_manager: Option<Arc<super::ocr_manager::OcrModelManager>>,
) {
    #[cfg(target_os = "windows")]
    let mut platform_state = super::windows::WindowsWorkerState::init();

    loop {
        let req = {
            let Ok(mut guard) = mailbox.slot.lock() else {
                return;
            };
            while guard.is_none() {
                match mailbox.notify.wait(guard) {
                    Ok(g) => guard = g,
                    Err(_) => return,
                }
            }
            guard.take().unwrap()
        };

        if req.cancel.load(Ordering::Acquire)
            || req.reply.is_closed()
            || req.generation < latest_generation.load(Ordering::Acquire)
        {
            continue;
        }

        let started = Instant::now();
        let heavy_ocr = req.ocr_enabled || req.multimodal_enabled;
        let target_key = TargetKey::from_request(req.window.window_handle, req.owner_pid)
            .map(|target| CircuitKey { target, heavy_ocr });

        let slow_threshold = if heavy_ocr {
            WORKER_OCR_SLOW_THRESHOLD
        } else {
            WORKER_SLOW_THRESHOLD
        };

        #[cfg(target_os = "windows")]
        let snapshot = super::windows::collect_on_worker(
            &mut platform_state,
            &req,
            &memory,
            ocr_manager.as_deref(),
        );

        #[cfg(target_os = "macos")]
        let snapshot = {
            let _ = &ocr_manager;
            super::macos::collect_on_worker(&req, &memory)
        };

        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        let snapshot: Option<DesktopContextSnapshot> = {
            let _ = (&memory, &ocr_manager);
            None
        };

        let elapsed = started.elapsed();
        record_probe_duration(
            &circuit,
            target_key,
            elapsed,
            slow_threshold,
            Instant::now(),
        );

        // Drop stale or cancelled results without delivering them.
        if req.cancel.load(Ordering::Acquire)
            || req.reply.is_closed()
            || req.generation < latest_generation.load(Ordering::Acquire)
        {
            continue;
        }
        let _ = req.reply.send(snapshot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circuit_breaker_trips_after_two_slow_probes_and_resets_after_cooldown() {
        let circuit = Mutex::new(HashMap::new());
        let key = CircuitKey {
            target: TargetKey::Window(42),
            heavy_ocr: false,
        };
        let t0 = Instant::now();
        record_probe_duration(
            &circuit,
            Some(key),
            Duration::from_millis(260),
            WORKER_SLOW_THRESHOLD,
            t0,
        );
        {
            let guard = circuit.lock().unwrap();
            assert!(guard.get(&key).unwrap().open_until.is_none());
        }
        record_probe_duration(
            &circuit,
            Some(key),
            Duration::from_millis(300),
            WORKER_SLOW_THRESHOLD,
            t0 + Duration::from_secs(1),
        );
        {
            let guard = circuit.lock().unwrap();
            assert!(guard.get(&key).unwrap().open_until.is_some());
            // Heavy OCR breaker remains independent of L1 editor breaker.
            assert!(guard
                .get(&CircuitKey {
                    target: TargetKey::Window(42),
                    heavy_ocr: true,
                })
                .is_none());
        }
    }
}
