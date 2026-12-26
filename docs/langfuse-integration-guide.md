# Pony Speak 接入 Langfuse 指引

> **⚠️ 阅后即焚**：本文是一次性接入指引快照，**不是事实真源，也不是长期文档**。
> 读完或接入落地后请直接删除：`git rm docs/langfuse-integration-guide.md`。
>
> 写于 2026-12-26 ／ 基线 `main@77726200`（v0.10.8）／ 经验参考：`pony-agent`（ADR 0047 / 0049 / 0055）

---

## 0. 一句话结论

**走已有的公网 OTLP 入口 `https://otel.ponyjob.top`（collector 双写 Tempo + Langfuse 语义轨），不要在 Pony Speak 里直连 Langfuse API，更不要把 Langfuse 密钥打进桌面发行包。** 默认关闭、用户显式开启后才上报；先接价值最高的「后处理 LLM 调用」，再接「一次听写 = 一条 trace」。

---

## 1. 要观测的业务对象

| 观测对象 | 载体 | 价值 |
| --- | --- | --- |
| 一次听写（录音 → 本地 ASR → 可选后处理 → 落库/paste） | 一条 `trace`：`dictation` | 时延拆解、失败定位、模型/语言分布 |
| 本地 ASR 段 | 子 span `transcription.local` | RTF、音频时长、分片、说话语言 |
| 后处理 LLM 调用 | 子 span `llm.chat`（`generation`） | prompt/模型/token/成本/耗时/回退与重试 |
| 手动模型列表拉取 `fetch_models`、Apple Intelligence 分支 | 可选 span | P2，不急 |

**现链路锚点（本仓）：**

- 触发：`actions.rs::TranscribeAction::start`、`transcription_coordinator.rs`
- 转录：`managers/transcription.rs`、`managers/transcription/job.rs`
- 后处理入口：`actions.rs::process_transcription_output`（706 行）→ `post_process_transcription`
- LLM 出口：`llm_client.rs::send_chat_completion_with_schema`（452 行）／`send_anthropic_message`（600 行）
- 文件转录：`managers/transcription_jobs.rs:332`

**明确不上报**：音频字节、剪贴板内容、用户词表全文、API Key、未脱敏 URL（仓库已有 `sanitized_url_for_log`）。

---

## 2. 接入路线（二选一，不要混）

### 方案 A（推荐，生产用）：OTLP → 公网 collector → Langfuse 语义轨

- 端点：`https://otel.ponyjob.top/v1/traces`（走 OTLP/HTTP；`resolve_config` 同款做法：缺 `/v1/traces` 自动补，已带则幂等）。
- 鉴权头：`Authorization: Bearer <PONY_OTEL_TOKEN>`。公网 edge 用 `bearertokenauth`，**裸 token 会 401**；客户端统一拆 `Bearer ` 前缀。集群内直连不鉴权。
- collector 按 span 属性分流：带 `gen_ai.*` 或 `langfuse.*` 的 span 才进 Langfuse，其余进 Tempo。
- 桌面端 token 来源优先级（照 pony-agent）：设置 > `PONY_OTEL_TOKEN` env > 构建期烧录 `PONY_OTEL_BUILD_TOKEN`。发行包如需开箱可用，由 CI 注入构建期 token，用户零配置。

### 方案 B（仅本地调试）：直连 Langfuse OTLP

`POST https://<langfuse-host>/api/public/otel/v1/traces`，Basic auth（public key : secret key）。**不得进发行包**（密钥会随二进制分发）。

### 依赖版本（与 pony-agent 实测可用一致，Rust）

```toml
opentelemetry      = { version = "=0.30.0", default-features = false, features = ["trace"] }
opentelemetry_sdk  = { version = "=0.30.0", default-features = false, features = ["trace", "rt-tokio"] }
opentelemetry-otlp = { version = "=0.30.0", default-features = false, features = ["http-proto", "reqwest-client", "trace"] }
opentelemetry-http = { version = "=0.30.0", features = ["reqwest"] }
```

远端导出开 gzip（`flate2`），本机回环保持明文，方便 mock 断言。

---

## 3. 落点清单（高内聚，别散落）

### 3.1 新增模块 `src-tauri/src/observability/`

一个模块收口「配置解析 / provider 初始化 / span 构造与守卫 / 导出器」：

- `config`：`resolve_config(settings, env)`，设置 > env > 默认（默认关闭；开启后默认端点 `https://otel.ponyjob.top`，采样率 1.0）。
- `provider`：`shutdown()` 带超时（≤2s）flush；导出失败**静默**（不进 notices、不打断听写）。
- `span`：`dictation_root_span()`、`llm_chat_span()`、`transcription_span()`，属性表集中定义成常量。

### 3.2 `settings.rs`

```rust
#[serde(default)]
pub trace_reporting_enabled: bool,   // 默认 false，零 egress
```

- 现有 `CURRENT_SETTINGS_SCHEMA_VERSION = 4`（581 行）；新增 `#[serde(default)]` 字段无需 bump 版本。
- 端点/token **不落 settings.json 明文**，只从 env / 构建期注入读；如需设置页展示，只显示开关。
- 前端设置页挂到 `src/components/settings/advanced/`，文案走 i18n（`src/i18n/locales/*/translation.json`，改完跑 `bun run check:translations`）。

### 3.3 `lib.rs`

- settings 加载完成后初始化 observability（关闭开关时不创建 provider、零 span 分配）。
- 在退出事件里调用 `shutdown()`；`--start-hidden`、托盘常驻、单实例转发都不改变生命周期。
- headless 模式（`--transcribe-file` / `--list-*`）默认不上报，避免 CI 产生噪声。

### 3.4 `llm_client.rs`

- `ChatCompletionResponse`（138 行）目前只取 `choices`，**需补 `usage`**（prompt/completion tokens）；`send_anthropic_message` 同理补 `usage`。
- 在 `send_chat_completion_with_schema` 内开 `llm.chat` span：
  - reasoning-disable 被 400/422 拒绝后的那次重试（现有函数内已有）记 `gen_ai.request.retry_count=1`，别把两次请求记成一次。
  - 结构化输出失败回退 legacy（`actions.rs` 606 → 665）是**两次独立 LLM 请求**，各记各的 span，失败的那条标 ERROR。
  - `finish_reason == "length"` 的截断错误、provider 4xx/5xx 全部落到 span status + error message（URL 用 `sanitized_url_for_log`）。

### 3.5 `actions.rs`

- `process_transcription_output`（706 行）开 `dictation` 根 span，覆盖：ASR 结果 → 后处理 → 落库/paste。
- `PostProcessOutcome::Failed`（含超时分支）标 `langfuse.observation.level=ERROR`；`Skipped` 不记 LLM span。
- Apple Intelligence 分支（~560 行）P2 再接。

### 3.6 `transcription.rs` / `job.rs`

- `transcription.local` span 记：ASR 模型名、音频时长 ms、实时率 RTF、语言、分片数、是否 VAD 过滤。

---

## 4. 属性契约（沿用 pony-agent 冻结口径，Langfuse 语义轨依赖）

### Resource

| 键 | 值 |
| --- | --- |
| `service.name` | `pony-speak` |
| `client.service.name` | `pony-speak`（公网 edge 会把 `service.name` 改写成 `desktop-client`，原值落这里） |
| `pony.app.name` | `pony-speak`（跨路径唯一检索主键） |
| `service.version` / `langfuse.release` | 同源同值，取 `package.json` / `Cargo.toml` 版本 |
| `deployment.environment` | `production` / `development`，由构建期注入标记判定（不要用 `debug_assertions`，本地 release 构建会误标） |

### Span 与属性

- 根 span：`dictation`，属性 `langfuse.trace.name=dictation`、`langfuse.trace.tags=["desktop"]`、`langfuse.session.id=<单次听写 id>`、`langfuse.user.id`（可选，默认不写）。
- LLM span：`llm.chat`
  - `langfuse.observation.type=generation`
  - `gen_ai.operation.name=chat`
  - `gen_ai.system=<白名单枚举>`（provider 协议标签，不直接上 wire）
  - `gen_ai.request.model`
  - `gen_ai.usage.input_tokens` / `gen_ai.usage.output_tokens` / `gen_ai.usage.cache_read.input_tokens`（Anthropic 才有）
  - `gen_ai.cost.usd`（仅在价目已知时输出，未知就不要输出 0 冒充免费）
  - `gen_ai.request.retry_count`
- **输入输出内容默认不采集**（听写文本是敏感的个人内容）。若未来要开，单独开关 + 统一函数做脱敏截断，写入 `langfuse.observation.input/output`。
- **注意**：任何落在 `gen_ai.usage.*` 前缀下的数值都会被 Langfuse 求和进 `usage.total`，非 token 指标必须避开这个前缀。

---

## 5. 隐私红线

1. 默认关闭；关闭时零 span、零请求、零网络出口。
2. 不发音频、不发剪贴板、不发用户词表、不发 API Key、不发原始 URL。
3. 文本内容默认不进 span；如开启要脱敏 + 截断。
4. token 只存在 env / 构建期注入，禁止写入设置文件、日志、i18n 文案。
5. 只走自建 Langfuse 集群（`observability` 命名空间），不接任何第三方云 Langfuse。

---

## 6. 实施顺序

| 阶段 | 内容 | 验收 |
| --- | --- | --- |
| P0 | observability 模块 + 设置开关 + `llm.chat` span + resource 属性 | 本地 mock collector 能收到 span，属性表逐项对上 |
| P1 | `dictation` 根 span + `transcription.local` + 失败/超时/重试标注 | 一次听写一条 trace，子 span 关系正确 |
| P2 | Apple Intelligence、`fetch_models`、文件转录、错误提示 | 按需扩展，不阻塞上线 |

---

## 7. 验证

**本地（必做，零外网）：**
1. 起本地 mock OTLP：监听 `http://127.0.0.1:4318/v1/traces`，把 `OTEL_EXPORTER_OTLP_ENDPOINT` 指过去（默认无鉴权）。
2. 打开开关，听写一次：断言收到 `dictation` + `transcription.local`(+ `llm.chat`)；开后处理时 `gen_ai.usage.input_tokens > 0`。
3. 关闭开关再听写：断言 0 请求。
4. 断言 payload 内不含 API Key、不含听写正文（默认配置下）。

**公网（部署时）：**
1. `OTEL_EXPORTER_OTLP_ENDPOINT=https://otel.ponyjob.top`、`PONY_OTEL_TOKEN=<token>`，听写一次。
2. Langfuse 侧按 `pony.app.name=pony-speak` 搜到 trace；Tempo 侧按 trace_id 对照（debug 日志打一行 trace_id）。
3. 可参考 pony-agent 的 `scripts/observability/check-langfuse.sh` 做时间窗两轨核对：Tempo 有、Langfuse 无 = 语义轨缺口；缺凭据判 UNKNOWN，绝不判 PASS。

**代码门禁：** `cargo test`、`cargo clippy`、`cargo fmt --check`；动前端则 `bun run lint`、`bun run check:translations`。

---

## 8. 已踩过的坑（from pony-agent 实战）

- 公网 edge 改写 `service.name` → 检索主键用 `pony.app.name`，别用 `service.name`。
- 鉴权头必须 `Authorization: Bearer <token>`，裸 token 401。
- `gen_ai.usage.*` 前缀会被 Langfuse 求和进 `usage.total`，非 token 指标换前缀。
- 400/422 reasoning 重试与 legacy 回退都是额外请求：要分别记 span/retry，不要合并成一次。
- 导出器必须限制超时与缓冲；进程随时退出，flush 要封顶（≤2s），队列满直接丢弃。
- 上报失败静默，走日志即可，绝不触发 `notices::raise` 或影响粘贴。
- 本地 `cargo build --release` 的 `debug_assertions` 也是 false：环境标记靠构建期注入。

---

## 9. 参考锚点

- 本仓：`src-tauri/src/llm_client.rs:138/419/452/600/666`、`src-tauri/src/actions.rs:706`、`src-tauri/src/managers/transcription.rs:1689`、`src-tauri/src/settings.rs:581/1271`、`src-tauri/src/lib.rs:866`、`src-tauri/src/managers/transcription_jobs.rs:332`
- pony-agent：`crates/pony-observability/src/otel/{mod.rs,constants.rs,span_attrs.rs,span_guards.rs}`、`scripts/observability/check-langfuse.sh`、`.env.example` 第 4 节
