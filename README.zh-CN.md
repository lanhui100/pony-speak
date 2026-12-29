# Pony Speak

**免费的、开源的、完全离线的语音转文字应用（Windows）。**

按下快捷键，开口说话，文字就会落在你当前的输入框里。全程在本机运行，音频不会离开你的电脑。

Pony Speak 是 CJ Pais 的 [Handy](https://github.com/cjpais/Handy) 的 fork，围绕中文听写场景重新打磨。
详见文末[致谢](#致谢)。

## 工作原理

1. **按下快捷键**开始录音：按住说话、松开结束，或轻按切换（也支持仅长按、仅切换两种模式）。
2. **说话**，静音由本地 VAD（Silero v6）自动过滤。
3. **松开**，本地模型完成转写。
4. **粘贴**到光标所在的应用，同时进入历史记录。

不联网、不要账号，听写过程零网络请求。

## 功能特性

- **本地转写**：基于 `transcribe-cpp` 的 GGML/GGUF 模型，支持 Whisper（Small / Medium / Turbo / Large）、
  Parakeet、Moonshine、SenseVoice、Canary、Cohere 等；显卡可用时自动启用 GPU 加速。
- **面向多语言的模型选择**：告诉应用你会说的语言，它会给每个模型按你的语言打出 A–F 评分，
  并给出「推荐 / 更快 / 更准」三档选择。
- **中文友好输出**：简繁转换、中文标点与空格整理、中英文语气词清理。
- **大模型润色（可选）**：清理措辞、注入个人词表，并根据当前前台应用调整语气（聊天 / 代码 / 邮件），
  内置中文润色预设。
- **个人词表**：人名、品牌、术语按你的写法输出。
- **历史记录**：所有听写本地保存，可搜索、复制、删除，支持条数/时长保留策略。
- **现成音频转写**：把音频文件拖进窗口，或在历史记录中点击转写。
- **随处可用**：浏览器、聊天软件、编辑器、终端，凡是能打字的地方都能用。
- **托盘常驻**：安静地待在系统托盘，可开机自启，听写时不抢焦点。

## 安装（Windows）

1. 从 [Releases 页面](https://github.com/lanhui100/pony-speak/releases) 下载
   `Pony_Speak_<版本>_x64-setup.exe`（安装版）或 `Pony_Speak_<版本>_x64.msi`。
2. 运行安装程序；在安装类型页面还可以选择便携模式（全部文件包括 `Data/` 放在同一个文件夹）。
3. 启动 Pony Speak，跟随引导选择语言、模型，并设置快捷键。

安装包**未做代码签名**，首次运行 Windows SmartScreen 可能拦截：选「更多信息」→「仍要运行」即可。
每个版本都由 GitHub Actions 从本仓库源码构建。

首次下载模型需要联网；之后听写完全离线。

### 更新

Pony Speak 会从本 fork 的 Releases 检查并安装更新。便携版不会覆盖自身，而是给出对应安装包的下载链接。

## 使用说明

| 操作         | 位置           |
| ------------ | -------------- |
| 设置快捷键   | 设置 → 通用    |
| 选择模型     | 设置 → 模型    |
| 添加个人词表 | 设置 → 高级    |
| 开启润色     | 设置 → 后处理  |
| 查看历史听写 | 历史记录       |
| 调试模式     | `Ctrl+Shift+D` |

快捷键模式：**自动**（按住或轻按）、**仅按住**、**仅切换**。默认自带两个绑定：普通听写，以及转写后顺带润色。

## 命令行参数

全平台支持命令行参数，方便接入脚本、开机自启和窗口管理器的快捷键。

```bash
# 控制正在运行的实例（未运行时会启动并开始录音）
pony-speak --toggle-transcription
pony-speak --toggle-post-process
pony-speak --cancel

# 启动行为
pony-speak --start-hidden     # 启动时不显示主窗口
pony-speak --no-tray          # 不显示托盘图标；关闭窗口即退出
pony-speak --debug            # 输出详细日志
pony-speak --help             # 查看全部参数
```

远程控制参数会转发给已运行的实例，然后当前进程退出——不会启动第二份。参数只对本次运行生效，不会改动已保存设置。

## 从源码构建

前置：[Rust](https://rustup.rs/)（stable）与 [Bun](https://bun.sh/)。

```bash
bun install

# 构建与运行都需要 VAD 模型
mkdir -p src-tauri/resources/models
curl -L -o src-tauri/resources/models/silero-vad-v6.2-F32.gguf \
  https://huggingface.co/handy-computer/silero-vad-v6.2-gguf/resolve/main/silero-vad-v6.2-F32.gguf

bun run tauri dev      # 开发
bun run tauri build    # 生产打包
```

提交前：

```bash
bun run lint && bun run format:check
```

各平台的工具链、CMake 说明与打包细节见 [BUILD.md](BUILD.md)；架构说明（面向人或 AI 贡献者）见
[AGENTS.md](AGENTS.md)。

## 数据存放位置

- 设置与历史记录：应用数据目录，标识符为 `com.ponyspeak.app`（设置 → 关于 里能看到确切路径并一键打开）。
- 模型：设置 → 模型 中显示的模型目录。
- 日志：日志目录，同样可在 设置 → 关于 中打开。

不会上传任何数据。仅有的外部请求是：下载模型、检查更新，以及你开启润色后对自备 API Key 的模型服务调用。

## 常见问题

**快捷键没反应。** 可能被别的软件占用了，去 设置 → 通用 换一个组合键；macOS 需要在系统设置里给
Pony Speak 授予辅助功能权限。

**没有粘贴出来。** 部分应用（Windows 提权窗口、macOS 安全输入、部分 Wayland 终端）会拦截模拟按键。
文字仍在历史记录里，可以从历史记录复制。Linux 上可能还需要 `ydotool`，详见
[docs/troubleshooting](docs/troubleshooting)。

**第一次下载模型很慢。** 模型文件比较大，下完一次之后听写就完全离线了。

**安装包被 SmartScreen 拦截。** 未签名构建的正常提示：「更多信息」→「仍要运行」。

日志在日志目录中（设置 → 关于）。加 `--debug` 可以输出更详细的日志。

## 致谢

Pony Speak 是 CJ Pais 与 Handy 贡献者的 [Handy](https://github.com/cjpais/Handy) 的 fork，应用的整体设计与
绝大部分代码来自 Handy 项目。本地推理基于 [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)
与 [ggml](https://github.com/ggml-org/ggml)（Georgi Gerganov 及贡献者），语音活动检测使用
[Silero VAD](https://github.com/snakers4/silero-vad)。

本 fork 的改动：面向中文听写的默认行为与润色预设、个人词表注入、前台应用语气感知、精简后的
Windows 专项发布流水线，以及 Pony Speak 品牌改造。

## 许可证

Pony Speak 源码采用 MIT 协议，详见 [LICENSE](LICENSE) 与 [LICENSE-MIT](LICENSE-MIT)（保留上游 Handy 原始版权声明）。官方默认发布包内置 `tinyasr` 引擎（链接 [TinyASR](https://github.com/dkaraush/tinyasr) 及其量化模型），整体按 GNU GPL v3.0 或更高版本协议分发，详见 [LICENSE-GPL-3.0](LICENSE-GPL-3.0)；如需不含 TinyASR 的纯 MIT 产物，可通过 `--no-default-features --features standalone` 编译。
