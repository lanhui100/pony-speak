# Pony Speak

English · [简体中文](README.zh-CN.md)

**A free, open source, offline speech-to-text app for Windows.**

Press a shortcut, speak, and your words appear in whatever text field you are in. Everything runs on your
own computer — no audio ever leaves it.

Pony Speak is a fork of [Handy](https://github.com/cjpais/Handy) by CJ Pais, rebuilt around a Chinese-first
dictation workflow. See [Credits](#credits).

## How it works

1. **Press** your shortcut. Hold it to record and release to stop, or tap it to toggle (there are hold-only
   and toggle-only modes too).
2. **Speak.** Silence is filtered out by a local VAD (Silero v6).
3. **Release.** A local model transcribes what you said.
4. **Paste.** The text goes to the cursor in the app you were using, and into History.

No account, no cloud, no network call during dictation.

## Features

- **Local transcription** with GGML/GGUF models through `transcribe-cpp`: Whisper (Small / Medium / Turbo /
  Large), Parakeet, Moonshine, SenseVoice, Canary, Cohere and more. GPU acceleration is used when the
  hardware supports it.
- **A model picker built for mixed languages.** Tell it which languages you speak and it rates every model
  from A to F for those languages, then offers a recommended pick plus a faster and a more accurate one.
- **Chinese-aware output.** Simplified/Traditional script conversion, CJK punctuation and spacing cleanup,
  and filler-word removal for both Chinese and English.
- **Post-processing with an LLM.** Optionally clean up wording, apply a personal vocabulary, and adapt the
  tone to the app in front of you (chat, editor, email) — with ready-made Chinese polish presets.
- **Custom vocabulary.** Add names, brands and jargon so they are spelled your way.
- **History.** Every dictation is stored locally with search, copy, delete, and retention limits.
- **Transcribe existing audio.** Drag an audio file onto the window, or use the History tab, to turn a
  recording into text.
- **Works everywhere.** Any app that accepts typed text: browsers, chat apps, editors, terminals.
- **Tray-first.** Runs quietly in the system tray, can start at login, and never steals focus while you
  dictate.

## Install (Windows)

1. Download `Pony_Speak_<version>_x64-setup.exe` (installer) or `Pony_Speak_<version>_x64.msi` from the
   [releases page](https://github.com/lanhui100/pony-speak/releases).
2. Run it and finish the installer. A portable install (everything in one folder, including `Data/`) is
   offered on the install-type page.
3. Launch Pony Speak and follow onboarding: pick your languages, choose a model, and set a shortcut.

The builds are **not code-signed**, so Windows SmartScreen may warn on first launch. Choose
"More info" → "Run anyway". Every release is built from this repository by GitHub Actions.

The first model download needs a network connection; after that dictation is fully offline.

### Updates

Pony Speak checks this fork's releases for updates and can install them from the app. Portable installs hand
you the matching installer instead of overwriting themselves.

## Using it

| What                    | Where                      |
| ----------------------- | -------------------------- |
| Set shortcuts           | Settings → General         |
| Pick a model            | Settings → Models          |
| Add custom words        | Settings → Advanced        |
| Turn on post-processing | Settings → Post-processing |
| See past dictations     | History tab                |
| Debug mode              | `Ctrl+Shift+D`             |

Shortcut modes: **Auto** (hold or tap), **Hold only**, and **Toggle only**. Two bindings ship by default —
a plain dictation shortcut and one that also runs post-processing.

## Command line

Pony Speak accepts flags on every platform, which makes it easy to wire into scripts, autostart entries and
window-manager keybindings.

```bash
# Control a running instance (starts it and records if it isn't running)
pony-speak --toggle-transcription
pony-speak --toggle-post-process
pony-speak --cancel

# Startup behavior
pony-speak --start-hidden     # launch without showing the window
pony-speak --no-tray          # no tray icon; closing the window quits
pony-speak --debug            # verbose logging
pony-speak --help             # every flag
```

Remote-control flags are forwarded to the already-running instance, which then exits — a second instance
never starts a second copy. Flags are runtime-only and never change saved settings.

## Build from source

Prerequisites: [Rust](https://rustup.rs/) (stable) and [Bun](https://bun.sh/).

```bash
bun install

# The VAD model is required at build and run time
mkdir -p src-tauri/resources/models
curl -L -o src-tauri/resources/models/silero-vad-v6.2-F32.gguf \
  https://huggingface.co/handy-computer/silero-vad-v6.2-gguf/resolve/main/silero-vad-v6.2-F32.gguf

bun run tauri dev      # development
bun run tauri build    # production bundle
```

Before committing:

```bash
bun run lint && bun run format:check
```

Platform-specific toolchains, CMake notes and packaging details are in [BUILD.md](BUILD.md).
Architecture notes for contributors (human or AI) are in [AGENTS.md](AGENTS.md).

## Where your data lives

- Settings and history: the app data directory under the bundle identifier `com.ponyspeak.app`
  (Settings → About shows the exact path and can open it).
- Models: the models directory shown on Settings → Models.
- Logs: the log directory, also openable from Settings → About.

Nothing is uploaded. The only outbound requests are model downloads, update checks, and — if you enable
post-processing — calls to the LLM provider you configured with your own API key.

## Troubleshooting

**The shortcut does nothing.** Another app may own the combination. Try a different one in
Settings → General. On macOS, grant Accessibility permission to Pony Speak.

**Nothing gets pasted.** Some apps (elevated windows on Windows, Secure Input on macOS, some terminals on
Wayland) block synthetic keystrokes. The transcript is still in History — copy it from there. On Linux,
`ydotool` can be needed; see [docs/troubleshooting](docs/troubleshooting).

**The first model download is slow.** Model files are large. Let it finish once; later dictation is offline.

**SmartScreen blocked the installer.** Expected for unsigned builds: "More info" → "Run anyway".

Logs are in the log directory (Settings → About). Enable `--debug` for verbose output.

## Credits

Pony Speak is a fork of [Handy](https://github.com/cjpais/Handy) by CJ Pais and the Handy contributors,
which is where the application's design and the bulk of its code come from. Local inference is powered by
[transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) and [ggml](https://github.com/ggml-org/ggml)
by Georgi Gerganov and contributors; speech detection uses [Silero VAD](https://github.com/snakers4/silero-vad).

Modifications in this fork: Chinese-first dictation behaviour and polish presets, personal vocabulary
injection, foreground-app tone awareness, a simplified Windows-only release pipeline, and the Pony Speak
branding.

## License

Pony Speak's source code is licensed under MIT — see [LICENSE](LICENSE) and [LICENSE-MIT](LICENSE-MIT) (original Handy copyright notice retained). Official release builds enable the default `tinyasr` feature (linking [TinyASR](https://github.com/dkaraush/tinyasr) and its quantized models) and are distributed under the GNU General Public License v3.0 or later — see [LICENSE-GPL-3.0](LICENSE-GPL-3.0). Build with `--no-default-features --features standalone` to omit TinyASR for a pure MIT binary.
