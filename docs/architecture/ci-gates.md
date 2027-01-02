# Pony Speak 分层门禁契约

> 角色：本文件是 **CI/本地门禁的契约与判定标准**，不是 workflow 源码副本。
> 实现真值：`.github/workflows/*.yml`、`package.json` 的 `scripts`、`scripts/**`；本文固定「哪些门必须存在、在什么层级阻断、失败语义是什么、如何核对」。
> 改门禁（新增/删除/改名必需检查、调整触发方式/过滤、放宽发布校验）必须同步改本文件；只改 workflow 不改本文视为契约漂移。
> 适用范围：`main` 分支与 `vX.Y.Z` 标签发布；参考基线为 `/home/dm/pony-agent`（只读参考，不是本仓真值）。

## 0. 结论摘要

- 分层固定为 **L0 本地快速门 → L1 PR 快速门 → L1.5 Pony Agent Review 自动审核放行 → L2 主干验证 → L3 发布门 → L4 定期回归（本轮仅规划，未落地）**。
- **Pony Agent Review & Auto-Merge（`.github/workflows/pr-review.yml`）**：采用与 `pony-agent` 同源的两段式受信主干架构——`pull_request_target` 负责在新提交推送时 fail-closed 撤销陈旧 auto-merge；`workflow_run`（监听 `code quality`、`test`、`Playwright`）在三大必需检查同一 `head_sha` 全绿且 PR 非草稿时触发（亦支持 `workflow_dispatch` 指定 `pr_number` 手动重审），复用受信主干 `scripts/ci-scope.mjs` 跳过纯文案 PR，其余 PR 下载校验 `lanhui100/pony-agent` Releases 发布的 `pony` Linux x86_64 二进制并执行只读无头审查（`scripts/pr-review.mjs` + `.agents/skills/pr-review/SKILL.md`）。**本仓不设红线路径拦截：审核 `pass: true`（或纯文案正当跳过）一律判定 `auto_merge` 全部放行 Squash 合并并删除源分支。**
- **合并与发版解耦（攒批人工指令发版）**：PR 通过 CI 与 `PR Review & Auto-Merge` 后**仅自动合并进 `main`**，不自动升版本号、不自动创建 `chore/release-vX.Y.Z` PR、不自动打 `vX.Y.Z` tag 或触发 `release.yml`。日常允许连续合并多批 PR 到 `main`，仅在维护者明确下达发版指令时，由 agent 或人工按需升版本并推送 annotated tag `vX.Y.Z` 触发 `release.yml` 全自动完成签名、构建、MinIO 镜像与公开。
- `main` 分支保护的必需检查固定为：**`code-quality`、`rust-tests`、`playwright`**；禁止 force push 与删除分支。三个必需 workflow **不做 `paths` 过滤**，每个 PR 与每次 `push: main` 都必然产生同名 check-run（避免 `Expected` 卡死，并供 release preflight 按同 commit 核验）。
- 版本同步单一真值：`scripts/check-version-sync.mjs` 校验四处版本（`package.json`、`src-tauri/tauri.conf.json`、`src-tauri/Cargo.toml` 的 `[package].version`、`src-tauri/Cargo.lock` 根包 `pony-speak`），支持 `--tag vX.Y.Z`；本地/PR 走 `bun run check:versions`，发布 preflight 直接调用该脚本。
- 发布链固定为 **preflight → create-release → build（Windows x64）→ publish-release（校验后原子公开）→ 发布后核验**；preflight 含目标版本必须严格晚于现有 `releases/latest` 的降级门；任何前置断言失败都在消耗 Windows 构建资源或公开 release 之前失败。
- 密钥最小化：`secrets: inherit` 只保留在 `release.yml` 的 `publish-tauri` 调用方；`main-build.yml`、`build-test.yml`、`pr-test-build.yml` 不透传 secrets。
- 发布并发：`release.yml` 的 `concurrency.group` 固定为 `release`（不按 tag 分组），`cancel-in-progress: false`；所有 tag 的发布全局串行排队，避免不同 tag 并行竞争 `releases/latest` 导致 TOCTOU 回退。
- 复用 workflow 权限继承：`build.yml` 无顶层/job 级 `permissions`，`GITHUB_TOKEN` 权限完全继承调用方；`release.yml` 的 `publish-tauri` 调用 job 授 `contents: write`，`main-build.yml`/`build-test.yml`/`pr-test-build.yml` 调用 job 仅 `contents: read`（各自顶层也 read）。原因是复用 workflow 权限只能维持或降低，callee 声明 write 而 caller read 会 `startup_failure`。
- 旧 tag 重放边界：`workflow_dispatch` 仅支持被发布提交已产生 `code-quality`/`rust-tests`/`playwright` 三项必需检查的 tag；always-run 门禁上线前的历史 tag（如 `v0.10.x`）没有这些 check-run，重放会等待 3000s 后超时失败且不公开。
- 门禁真值必须可机械执行；人工 review 只负责门禁无法判定的语义质量，不替代命令退出码。

---

## 1. 分层门禁总览

| 层                | 触发                                                                                                                  | 检查项（job / 命令）                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | 阻断性                                                                                                                                                                                                                                                                                                                                                             | 真值文件                                                                                                                                                                                                     |
| ----------------- | --------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **L0 本地快速门** | 开发机手动（提交/推送前）                                                                                             | `bun run verify` 按最终顺序聚合：`check:versions` → `check:translations` → `check:color-fallbacks` → `check:model-languages` → `check:catalog` → `test:keyboard` → `lint`（ESLint + i18next 规则）→ `check:workflows`（`actionlint`）→ `format:check:frontend`（Prettier）→ `format:check:backend`（`cargo fmt -- --check`）→ `build`（`tsc && vite build`）                                                                                                                                                                                                                                                                                                                    | 本地快速门：失败应阻止提交/推送（是否挂本地 hook 由开发者决定）；**不替代 CI**，手动跳过由 L1–L3 兜底。依赖本地已安装 `actionlint` 与 `cargo`/`rustfmt`。Rust 测试、Playwright、Clippy 不在 `verify` 内（Clippy 未接入，见下方「L1 边界/规划项」）                                                                                                                 | `package.json` 的 `verify` 及子脚本；`scripts/check-version-sync.mjs`                                                                                                                                        |
| **L1 PR 快速门**  | `pull_request`（所有 PR，**无 `paths` 过滤**）；`workflow_dispatch` 可手动重放                                        | ① `code-quality`（`ubuntu-latest`，timeout 20m）：`bun install --frozen-lockfile` → `bun run check:versions` → `check:translations` → `check:color-fallbacks` → `check:model-languages` → `check:catalog` → `test:keyboard` → `bun run lint` → `format:check:frontend` → 安装 actionlint v1.7.7（校验 sha256）→ `bun run check:workflows` → `bun run build`（tsc 类型检查 + Vite 构建）<br>② `rust-tests`（`ubuntu-24.04`，timeout **45m**）：安装系统依赖与 `dtolnay/rust-toolchain@stable`（`components: rustfmt`）→ `cargo fmt -- --check` → `cargo test`<br>③ `playwright`（`ubuntu-latest`，timeout 20m）：安装依赖与 Chromium → `bun run test:playwright`，失败时上传报告 | **阻断 PR 合并**：三项均为 `main` 分支保护必需检查，任一失败/缺失不得合并。三份必需 workflow 无 `paths` 过滤，任何 PR（含 docs-only、前端-only）都在 head commit 产生三项同名 check-run，不会因路径过滤出现 `Expected` 缺失。取舍：正确性优先于机器时间，docs-only/前端-only PR 也会跑 `rust-tests`（约十余分钟）；未来改 wrapper/scope 过滤必须同步分支保护与本文 | `.github/workflows/code-quality.yml`（job `code-quality`）<br>`.github/workflows/test.yml`（job `rust-tests`）<br>`.github/workflows/playwright.yml`（job `playwright`）<br>`scripts/check-version-sync.mjs` |
| **L2 主干验证**   | `push: main`（每次主干 push，必需 workflow **无 `paths` 过滤**）；三项必需 workflow 亦可 `workflow_dispatch` 手动触发 | 重跑 L1 三项（`code-quality`、`rust-tests`、`playwright` 均配置 `push: branches: [main]`）+ `Main Branch Build`（`main-build.yml` 仅 `push: main`，调用 job 仅 `contents: read`，复用 `build.yml`（权限完全继承调用方），只构建 Windows x64，产物保留 30 天；不传 secrets）                                                                                                                                                                                                                                                                                                                                                                                                     | 主干红灯公开可见；`main-build` 失败不阻断已有 PR，但用于在打 tag 前暴露编译/打包破坏。L3 preflight 要求被发布提交上的三项必需检查全绿，因此 L2 在 `push: main` 上的记录同时是发布前置证据                                                                                                                                                                          | `.github/workflows/main-build.yml`<br>`.github/workflows/build.yml`（被 `main-build.yml` / `pr-test-build.yml` / `build-test.yml` / `release.yml` 复用；job 内 `timeout-minutes: 125`）                      |
| **L3 发布门**     | `push` 标签 `v[0-9]+.[0-9]+.[0-9]+`；`workflow_dispatch` 输入既有 `tag` 重放                                          | 全局串行（固定 `concurrency.group = release`，`cancel-in-progress: false`）；job 链：`preflight`（tag/来源/四处版本/secrets/已公开 release 拦截/`releases/latest` 版本前进校验/旧 tag 必需检查边界/必需检查等待）→ `create-release`（只建/复用 draft）→ `publish-tauri`（调用 job 权限 `contents: write`，复用无 permissions 声明的 `build.yml` 并继承 write，构建 Windows x64 并上传到 draft；仅此处 `secrets: inherit`）→ `publish-release`（校验 draft 状态、资产、`.platforms` 每项签名与 `latest.json` 后原子公开 + 发布后约 150 秒窗口核验）                                                                                                                              | **发布阻断**：任一断言失败即不公开、不设 latest；已公开 release 拒绝重放覆盖；目标版本不得等于或旧于现有 `releases/latest`                                                                                                                                                                                                                                         | `.github/workflows/release.yml`<br>`.github/workflows/build.yml`（发布资产命名/签名/上传真值）<br>`scripts/check-version-sync.mjs`                                                                           |
| **L4 定期回归**   | 规划：`schedule` + `push: main` + `workflow_dispatch`                                                                 | 规划：低频全量回归（全量 Rust/Playwright/打包烟测等）                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | **本轮未落地，不纳入现有阻断**；在新增 workflow 前不得宣称已有 nightly 门禁                                                                                                                                                                                                                                                                                        | 当前无真值文件（`.github/workflows/` 无 nightly workflow）                                                                                                                                                   |

**L1 边界/规划项（Clippy）：**

- 本轮 **未接入 Clippy**：`test.yml` 只新增 `dtolnay/rust-toolchain@stable`（`components: rustfmt`）+ `cargo fmt -- --check`，保留原 `cargo test` 与 `timeout-minutes: 45`；`package.json` 也**没有 clippy npm 脚本**。
- 原因：本地环境缺系统库/Vulkan 着色器，Clippy 无法实测；按「未验证不硬上」原则不把未经实测的门写进 CI。
- L1 边界/规划项：后续由环境完备方验证当前代码无既有告警后再接入 Clippy 门，并同步更新本文件、`test.yml` 与本地脚本。**在那之前，本文不得把 Clippy 计为已存在门禁。**

补充约定：

- 必需检查名 **就是 job id 对应的 check run 名称**（上述三个 job 未改 `name` 时即 `code-quality`、`rust-tests`、`playwright`）。改名、拆分 job 或增加 `name:` 覆盖会改变必需检查字符串，必须同步更新 branch protection 与本文件。
- `Main Branch Build` 是主干验证，不列入 PR 必需检查（它只在 `push: main` 运行）；发布前由 L3 preflight 对**被发布提交**查询三个必需检查结果。
- 必需 workflow 必须 at-least-once 产生 check-run，**禁止用 `on.push.paths` / `on.pull_request.paths` 过滤三项必需 workflow**；否则不相关 PR 永远不会得到必需 check-run（分支保护 `Expected` 卡死），release preflight 也无法查询同 commit 结果。非必需 workflow 的触发清单见第 3.7 节。
- 平台发布边界：`release.yml` 顶部明确，当前 `publish-release` 严格校验 Windows x64 资产命名与 `.platforms` 键/url/signature；恢复 macOS/Linux/Windows ARM64 矩阵前必须同步扩展这些校验（详见第 4.5 与第 6 节）。
- **发布并发：** `release.yml` 的 `concurrency.group` 固定为 `release`、`cancel-in-progress: false`，所有 tag（push 新 tag 与 dispatch 旧 tag、不同 tag 之间）全局串行；不得改回按 tag 分组，避免不同 tag 并行竞争 `releases/latest` 产生 TOCTOU 回退（详见第 4.1 节）。
- **复用 workflow 权限继承：** `build.yml` 无顶层与 job 级 `permissions`，`GITHUB_TOKEN` 权限完全继承调用方；`release.yml` 的 `publish-tauri` 调用 job 声明 `contents: write`（上传 draft 资产），`main-build.yml`/`build-test.yml`/`pr-test-build.yml` 调用 job 仅 `contents: read`（各自顶层也 read）。可复用 workflow 权限只能维持或降低：callee 若声明 write 而 caller 为 read 会 `startup_failure`，因此不要在 `build.yml` 内声明权限，按调用场景在调用方 job 授予。
- **旧 tag 重放边界：** `workflow_dispatch` 只支持被发布提交已产生 `code-quality`/`rust-tests`/`playwright` 三项必需检查的 tag（dispatch 输入说明示例为 `v0.11.1`）；always-run 门禁上线前的历史 tag（如 `v0.10.x`）没有这些 check-run，重放会在 preflight P8 等待 3000s 后超时失败且不公开。
- **shell 注入边界：** `build.yml` 的 `Patch asset name pattern` 步骤把 `platform`/`asset-name-pattern`/`asset-prefix` 全部经 `env:` 传入并以双引号引用，使用纯 bash 字符串替换（无 `${{ }}` 直接插值）；修改该步骤不得退回表达式直接拼 shell。

---

## 2. 与 `/home/dm/pony-agent` 的对比与差距闭环

参考仓已核对的真值（只读）：

- `ci.yml`：`changes` job 调 `scripts/ci-scope.mjs` 做 fail-safe 变更面判定（解析失败/异常一律判需跑全量）；下游 `verify-frontend`、`verify-linux`、`verify-win` 按需启动；`push: main` 与 `pull_request` 均触发。
- `nightly-regression.yml`：`push: main` + 每日 `schedule` + 手动，承接低频全量回归。
- `release.yml`：`preflight` → `build-and-release` → `publish-cli` → `publish-release` → `notify`；`publish-release` 原子公开（draft=false + latest），并有**发布后** `releases/tags/<tag>` 与 `releases/latest` 核验；`preflight` 硬校验 secrets、tag 存在性、origin/main 祖先、版本一致。
- 本地层：`package.json` 的 `verify` 聚合大量检查；`hooks:install` / `prepare` 装配 `.githooks`（`core.hooksPath`）。
- 治理脚本：`scripts/check-actions-policy.mjs` 管 Actions 事件策略；`.meta/gates/README.md` 与 `.meta/gates/INSTANCE-GATES.md` 登记「承诺 → 非零退出命令」的治理门。

| 能力              | pony-agent 真值                                          | pony-speak 修复前                                                                                                                                                          | 本轮闭环                                                                                                                                                                                                                                                               | 残余/边界                                                                                                                                                            |
| ----------------- | -------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 变更面判定        | `scripts/ci-scope.mjs` fail-safe，异常判全量，下游按需跑 | 必需 workflow 用 `on.push.paths` / `on.pull_request.paths` 白名单；不相关 PR 缺必需 check-run 卡 `Expected`，路径易漏触发                                                  | 三份必需 workflow 删除 `paths` 过滤、改为 always-run（`pull_request` 全量 + `push: main` 全量 + `workflow_dispatch`），保证每次 PR/push main 产生同名 check-run；`playwright` 补齐 `push: main`；非必需 workflow 触发保持原样                                          | 本轮不引入动态 scope 脚本；docs-only/前端-only PR 也跑三项（`rust-tests` 约十余分钟），正确性优先；未来改 wrapper/scope 过滤必须同步分支保护与本文（见 3.7/第 5 节） |
| 本地聚合门        | `npm run verify` + `.githooks`                           | 无 `verify`；无本地聚合入口                                                                                                                                                | `package.json` 新增 `verify`（含 `check:versions`、前后端格式、actionlint、build），并拆出 `format:check:frontend` / `format:check:backend`                                                                                                                            | 不强制安装 git hook；`verify` 不含 Rust 测试、Playwright、Clippy（未接入），需按第 7 节补充；依赖本地已装 `actionlint` 与 `cargo`/`rustfmt`                          |
| 工作流静态门      | `check-actions-policy.mjs` + 自检                        | 无静态检查；3 个 workflow 因 `timeout-minutes` 直接 0s 失效                                                                                                                | `code-quality` 下载并校验 actionlint v1.7.7 后执行 `bun run check:workflows`（=`actionlint`），纳入必需检查                                                                                                                                                            | `actionlint` 只覆盖语法/表达式/内置 shellcheck，不证明 workflow 行为语义；规则策略门不照搬                                                                           |
| 前端类型检查      | `build` 含 `vue-tsc --noEmit`                            | `package.json` 有 `tsc && vite build`，但 `code-quality` 未跑 `build`                                                                                                      | `code-quality` 增加 `bun run build`                                                                                                                                                                                                                                    | `tsc` 为类型检查真值，Vite 构建验证打包入口                                                                                                                          |
| 版本同步          | 版本文件单一真值校验                                     | 无统一脚本；`src-tauri/Cargo.lock` 根包版本滞留 0.10.8，preflight 手写比对只覆盖两处 JSON                                                                                  | 新增 `scripts/check-version-sync.mjs`（Node 零依赖，四处文件 + `--tag`）；`check:versions` 接入 `verify` 与 `code-quality`；release preflight 直接调用脚本                                                                                                             | 四处版本文件为真值；派生/新增版本文件须纳入脚本                                                                                                                      |
| Rust 格式与 lint  | 独立 fmt/clippy 门 + 基线/自检体系                       | `format:check` 夹带 `cargo fmt -- --check`，但 `code-quality` 路径不覆盖 `src-tauri/**`；`test.yml` 无 fmt/clippy                                                          | `format:check` 拆为前端/后端两个脚本；`code-quality` 只跑 `format:check:frontend`；`rust-tests` 显式跑 `cargo fmt -- --check`，`format:check:backend` 在 `verify` 中；三项必需 workflow 已改为无路径过滤 always-run（Rust 改动必然触发）                               | **Clippy 未接入**（L1 边界/规划项：环境完备方实测无既有告警后再接入；当前无 clippy npm 脚本），本轮只要求 rustfmt                                                    |
| 发布前置/原子公开 | `preflight` 多项断言、draft-only 收口、公开后核验        | 缺 Cargo.toml/Cargo.lock 版本、缺必需检查等待、无 latest 降级门、已公开 release 可被复用、`publish` 校验过松、无发布后核验、发布密钥经 `secrets: inherit` 透传到非发布构建 | 按第 4 节逐项补齐：脚本化四文件版本、必需检查等待 3000s、目标版本严格晚于 `releases/latest`（404 首次放行）、draft-only、精确资产/全部平台 `latest.json` 与签名核验、公开后 30 次×5s（约 150s）核验；`secrets: inherit` 仅保留在 `release.yml` 的 `publish-tauri` 调用 | 只发 Windows x64；当前 `publish-release` 会拒绝其它平台资产，恢复 macOS/Linux/ARM64 前必须同步扩展资产命名与 `.platforms` 校验；不含 CLI 制品线                      |
| 分支保护          | GitHub 仓库设置（非仓内文件）                            | 无保护；PR #6 在 `code-quality`/`rust-tests` 失败时仍合并并产出 `v0.11.0`                                                                                                  | 第 5 节部署契约：三项必需检查 + 禁止 force push/删除 + `strict`                                                                                                                                                                                                        | GitHub 设置不随仓库文件版本化，靠管理员部署与 API 核对；API 返回 404 的现状见第 5 节；必需检查 always-run 后不再有路径过滤导致的 Expected 缺失                       |
| L4 定期回归       | `nightly-regression.yml`                                 | 无                                                                                                                                                                         | **仅规划，本轮不落地**                                                                                                                                                                                                                                                 | 不虚报已有 nightly                                                                                                                                                   |
| 失败测试基线      | 严格基线/负样本自检                                      | `main` 红灯：ESLint 字面量（`PonySpeakWordmark.tsx`）+ Rust 夹具路径（`model.rs`）                                                                                         | 修红灯并让 L1 变绿；ESLint 品牌词处理与测试夹具修复不改变门禁职责                                                                                                                                                                                                      | 红灯修复本身不改门禁语义                                                                                                                                             |

**最后一轮复审同步（上表差距闭环的补充）：**

- 发布并发：`release.yml` 使用固定 `concurrency.group = release`、`cancel-in-progress: false`，所有 tag 全局串行；修复前按 `release-<tag>` 分组会让不同 tag 并行发布，各自基于启动时的 `releases/latest` 判断后在公开阶段发生 TOCTOU 回退。
- 复用权限：`build.yml` 无顶层/job 级 `permissions`，完全继承调用方；`release.yml` 的 `publish-tauri` 调用 job 为 `contents: write`，`main-build.yml`/`build-test.yml`/`pr-test-build.yml` 调用 job 仅 `contents: read`（各自顶层也 read）。修复前 `build.yml` job 声明 `contents: write` 而普通调用方仅 read，会因可复用 workflow 不能提升权限（callee 只能维持或降低）触发 `startup_failure`。
- 旧 tag 重放：`workflow_dispatch` 只支持被发布提交已产生 `code-quality`/`rust-tests`/`playwright` 三项必需检查的 tag（输入说明示例 `v0.11.1`）；always-run 门禁上线前的旧 tag（如 `v0.10.x`）无检查记录，会在 P8 等待 3000s 后超时失败，不公开 release。
- shell 安全：`build.yml` 的 `Patch asset name pattern` 步骤已改为经 `env:` 传入 `platform`/`asset-name-pattern`/`asset-prefix` 并用双引号与纯 bash 字符串替换，不再用 `${{ }}` 直接拼 shell，避免 workflow 输入注入。

---

## 3. 本次修复的错漏清单及对应门禁

以下「已确认错漏」均为修复前仓库事实（含文件/行号/命令证据），并对应本轮修复与可核对验收判据。

| #   | 已确认错漏（修复前事实）                                                                                                                                                                                                                                                                                                                                                           | 影响                                                                                                                                                             | 对应门禁 / 本轮修复                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 验收判据                                                                                                                                                                        |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | `build-test.yml:14`、`main-build.yml:25`、`pr-test-build.yml:20` 在 `uses: ./.github/workflows/build.yml` 的可复用调用 job 上写了 `timeout-minutes: 120`；GitHub 对 `uses` job 只允许 `name/uses/with/secrets/needs/if/permissions`                                                                                                                                                | 三个 workflow 整体解析失败（0s failure）：主干构建、PR 测试构建、手动构建测试全部不可用                                                                          | 移除三个调用 job 上的 `timeout-minutes`；把超时下沉到被复用 `build.yml` 的 job（`timeout-minutes: 125`）；`code-quality` 接入 `actionlint` 防回归。同时修复 actionlint 报出的 `build.yml` shellcheck SC2086（`echo "${platform}"`、`"$GITHUB_OUTPUT"`）                                                                                                                                                                                                                                                                                                                    | `actionlint -no-color .github/workflows/*.yml` 退出码 0；三份 workflow 可正常解析排队                                                                                           |
| 2   | ESLint `i18next/no-literal-string` 命中 `src/components/icons/PonySpeakWordmark.tsx:23` 的 JSX 字面量 `Pony Speak`                                                                                                                                                                                                                                                                 | `main` 的 `code-quality` 红灯                                                                                                                                    | 在 `eslint.config.js` 的 `i18next/no-literal-string` 配置中通过 `words.exclude` 导入并保留插件默认排除模式（`eslint-plugin-i18next/lib/options/defaults.js`），再加入品牌专名 `"Pony Speak"`（界面显示文案不变，不做翻译）                                                                                                                                                                                                                                                                                                                                                 | `bun run lint` 退出码 0；`PonySpeakWordmark` 显示不变                                                                                                                           |
| 3   | Rust 测试 `managers::model::tests::test_discover_hf_cache_models_filters_by_arch`：夹具目录为 `models--pony-speak--whisper-test`（`src-tauri/src/managers/model.rs:3354`），断言却期望 `handy-computer/whisper-test`（同文件 3381/3386 行）                                                                                                                                        | `rust-tests` 红灯；品牌改名时误改测试夹具路径                                                                                                                    | 夹具目录改为 `models--handy-computer--whisper-test`，与发现逻辑/HF 缓存目录规范及断言一致                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | `cargo test test_discover_hf_cache_models_filters_by_arch` 通过                                                                                                                 |
| 4   | `main` 无分支保护；PR #6（合并提交 `d45c25b3`）在 `code-quality`、`rust-tests` 失败时仍被合并，并产出 `v0.11.0`                                                                                                                                                                                                                                                                    | 红门无法阻断主干，失败提交可进入发布                                                                                                                             | 第 5 节 branch protection 部署契约（必需检查三项 + 禁 force push/删除）；L3 preflight 校验被发布提交的必需检查全绿                                                                                                                                                                                                                                                                                                                                                                                                                                                         | `gh api repos/lanhui100/pony-speak/branches/main/protection` 呈现第 5 节配置；红检查 PR 不可合并；红提交 tag 过不了 preflight                                                   |
| 5   | `code-quality.yml` 只跑 lint/格式/脚本检查，未跑 `bun run build`（`package.json` = `tsc && vite build`）                                                                                                                                                                                                                                                                           | TypeScript 类型错误与 Vite 打包错误不在必需检查内                                                                                                                | `code-quality` 增加 `bun run build`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 引入 TS 类型错误时 `code-quality` 失败                                                                                                                                          |
| 6   | `package.json` 的 `format:check` 夹带 `cd src-tauri && cargo fmt -- --check`，但修复前 `code-quality.yml` 的 `paths` 只覆盖 `src-tauri/src/catalog/catalog.json`，不覆盖 `src-tauri/**`；`test.yml` 又只有 `cargo test`                                                                                                                                                            | Rust 格式在 Rust-only 改动上实际无门禁                                                                                                                           | `format:check` 拆分为 `format:check:frontend`（`prettier --check .`）与 `format:check:backend`（`cargo fmt -- --check`），`code-quality` 只跑 frontend；`rust-tests` 增加 Rust 工具链 `rustfmt` 与 `cargo fmt -- --check`，`verify` 同时跑前后端格式；三项必需 workflow 最终改为无路径过滤 always-run（见 #7）。**Clippy 本轮不接入**（L1 边界/规划项：环境完备方实测无既有告警后再接入；无 clippy npm 脚本）                                                                                                                                                              | 未格式化 `.rs` 的改动使 `rust-tests` 失败；前端格式仍由 `code-quality` 检查；文档/CI 不宣称已有 Clippy 门                                                                       |
| 7   | **必需检查被 `paths` 过滤**：修复前 `code-quality.yml`、`test.yml`、`playwright.yml` 在 `on.push` / `on.pull_request` 上按 `paths` 白名单过滤（且 `playwright` 无 `push: main`、前端构建输入易漏）；不相关 PR 永不产生必需 check-run，分支保护卡 `Expected`，release preflight 依赖同 commit 三项 check-run                                                                        | docs-only/前端-only 等不匹配路径的 PR 无法得到必需的 `code-quality`/`rust-tests`/`playwright` 结果（无法合并或发布前等不到检查）；新增构建输入易被路径白名单漏掉 | 删除三份必需 workflow 的 `paths` 过滤（`code-quality.yml`、`test.yml`、`playwright.yml`），保留 `push: branches: [main]`、`pull_request`、`workflow_dispatch`，使每个 PR 的 head commit 与每次 `push: main` 都必然产生同名 check-run；`playwright` 同时具备 `push: main`。**非必需 workflow 触发保持**：`main-build` 仅 `push: main`，`build-test`/`pr-test-build`/`nix-check` 仅 `workflow_dispatch`。取舍：docs-only/前端-only PR 也会跑三项（`rust-tests` 约十余分钟），正确性优先；未来改 wrapper/scope 需同步分支保护与本文                                           | docs-only 或前端-only PR 仍产生三项 check-run 且随新提交更新；不相关路径 PR 不出现 `Expected` 卡死；release preflight 可在同 commit 查到三项检查；三份 workflow 无 `paths` 过滤 |
| 8   | `release.yml` 错漏：preflight 只校验 `package.json` 与 `tauri.conf.json` 版本，不校验 `src-tauri/Cargo.toml`/`Cargo.lock`；不校验被发布提交必需检查；无 latest 降级门；不拒绝已公开 release；`create-release` 复用任意既有 release；`publish-release` 只查任意 `.msi`/`-setup.exe`/`.sig`/`latest.json` 与 `platforms>=1`，未绑定 `windows-x86_64`、资产名与签名内容；无发布后核验 | 版本不一致、红灯提交、重复/降级发布、半成品/签名不匹配 release 都可能被公开为 latest                                                                             | 按第 4 节逐项补齐：preflight 调用 `node scripts/check-version-sync.mjs --tag "$PONY_RELEASE_TAG"` 校验四文件；新增 `releases/latest` 目标版本前进断言（严格晚于现有 latest，404 首次放行，其它 API 状态 fail-closed）；必需检查等待预算 `MAX_WAIT_SECONDS=3000`（50 分钟，15s 轮询），preflight `timeout-minutes: 55` 且 `permissions: checks: read`；`create-release` 只允许复用 draft；`publish-release` 精确校验五类资产、`.platforms` 非空且含 `windows-x86_64`，逐个平台校验 signature/url 与对应 `.sig` 内容；公开并设置 latest 后按 30 次×5 秒（约 150 秒）轮询核验 | 第 4.7 节负样本逐项验证：每项都应在公开前失败；正常路径发布后核验通过                                                                                                           |
| 9   | 本地层无聚合 `verify` 命令；无门禁分层文档                                                                                                                                                                                                                                                                                                                                         | 开发者无法一键复现 L0；门禁口径散落                                                                                                                              | `package.json` 增加 `verify` 聚合脚本（最终顺序见第 7 节）；新增本文件 `docs/architecture/ci-gates.md`                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | `bun run verify` 退出码 0；本文与 workflow/package 真值一致                                                                                                                     |
| 10  | 无 workflow 静态检查门禁                                                                                                                                                                                                                                                                                                                                                           | 类似 #1 的语法错误只能在 GitHub 运行失败后发现                                                                                                                   | `code-quality` 安装 actionlint v1.7.7（下载 + sha256 校验）并运行 `bun run check:workflows`；`verify` 同样包含 `check:workflows`                                                                                                                                                                                                                                                                                                                                                                                                                                           | 在 workflow 注入非法键时 `bun run check:workflows` / `actionlint` 必红，`code-quality` 必红                                                                                     |
| 11  | 缺 L4 定期回归（nightly）                                                                                                                                                                                                                                                                                                                                                          | 低频全量回归无自动兜底                                                                                                                                           | **仅登记为规划项**，本轮不新增 workflow、不虚报完成                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | `.github/workflows/` 当前无 nightly 文件；后续落地时同步更新第 1 节与本文                                                                                                       |
| 12  | 版本分散在多处且缺少统一校验：`src-tauri/Cargo.lock` 根包版本滞留 `0.10.8`（其余为 `0.11.0`）；`code-quality` 不跑版本校验；release preflight 用内联手写解析只比对两处                                                                                                                                                                                                             | 版本漂移可能进入 PR/构建/发布                                                                                                                                    | 新增 `scripts/check-version-sync.mjs`（Node 零依赖）校验 `package.json`、`src-tauri/tauri.conf.json`、`src-tauri/Cargo.toml` 的 `[package].version`、`src-tauri/Cargo.lock` 中根包 `pony-speak` 版本，支持 `--tag vX.Y.Z`；`package.json` 增加 `check:versions`；`code-quality` 增加 `bun run check:versions` 步骤；release preflight 直接调用该脚本；`src-tauri/Cargo.lock` 根包版本已同步为 `0.11.0`                                                                                                                                                                     | `node scripts/check-version-sync.mjs`（或 `bun run check:versions`）退出码 0；任一文件版本不一致或 `--tag` 不匹配时非零退出                                                     |
| 13  | 发布签名密钥过度透传：修复前 `build-test.yml`、`main-build.yml`、`pr-test-build.yml` 的 `uses: build.yml` 调用都带 `secrets: inherit`                                                                                                                                                                                                                                              | 普通构建、PR 测试构建、主干构建也获得发布签名 secrets，违反最小权限                                                                                              | 从三份非发布调用移除 `secrets: inherit`；仅 `release.yml` 的 `publish-tauri` 调用保留 `secrets: inherit` 透传发布签名密钥；`build.yml` 仍只在 `inputs.release-id != ''` 时注入 `TAURI_SIGNING_PRIVATE_KEY*`（非发布构建禁用 updater 签名产物）                                                                                                                                                                                                                                                                                                                             | `grep -rn "secrets: inherit" .github/workflows` 只命中 `release.yml` 的 `publish-tauri`；非发布构建无发布密钥可用，发布签名路径不变                                             |

### 3.8 最后一轮复审修复（补充清单）

| #   | 已确认错漏（复审前事实）                                                                                                                                                                                                             | 影响                                                                                                                            | 对应门禁 / 本轮修复                                                                                                                                                                                                                | 验收判据                                                                                                                     |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| 14  | 发布 workflow 按 `release-<tag>` 分组：不同 tag 可并行运行；各 run 在 preflight P7 通过后，较旧/较慢的 run 仍可能稍后公开并把 `releases/latest` 回退（TOCTOU）                                                                       | 并发发布不同 tag 时 latest 可能回退到旧版本，破坏版本单调前进                                                                   | `release.yml` 的 `concurrency.group` 固定为 `release`（不按 tag 分组），`cancel-in-progress: false`；所有 tag 的发布全局串行排队，后一 run 必须等前一 run 结束后重新走完整 preflight（含 P7）                                      | 同时触发不同 tag 发布时仅一个 running、其余 queued；低/旧 tag 在前一 run 完成后被 P7 拒绝；`releases/latest` 不回退          |
| 15  | 复用 `build.yml` 的 `build` job 声明 `permissions: contents: write`，而普通调用方（`main-build.yml`/`build-test.yml`/`pr-test-build.yml`）调用 job 仅 `contents: read`（各自顶层也 read）                                            | 可复用 workflow 权限只能维持或降低；callee 声明 write 而 caller read 会 `startup_failure`，且发布与非发布共用写权限违背最小权限 | `build.yml` 移除 job 级 `permissions`（顶层亦不声明），`GITHUB_TOKEN` 权限完全继承调用方；`release.yml` 的 `publish-tauri` 调用 job 保持 `contents: write`（上传 draft 资产），其余三个调用 job 仅 `contents: read`，各自顶层 read | 四个调用路径均不出现权限提升/`startup_failure`；发布构建有 `contents: write` 上传 draft；主干/PR/手动测试构建只有只读权限    |
| 16  | `workflow_dispatch` 输入说明示例仍是旧 tag（`v0.10.3`），未说明 always-run 移交前的 tag 没有三项必需 check-run，重放会等待 3000s 后失败                                                                                              | 用户可能重放 always-run 门禁上线前的历史 tag（如 `v0.10.x`），误以为可发布，实际在 P8 超时失败                                  | workflow dispatch 输入说明示例改为 `v0.11.1`，并明确只支持“被发布提交已产生 `code-quality`/`rust-tests`/`playwright` 三项必需检查”的 tag；本文明确该边界（见 3.7/第 4 节）                                                         | 历史旧 tag 重放（无更早断言拦截时）在 P8 等待 3000s 后超时失败且不公开；已有三项检查记录的 tag 可正常重放                    |
| 17  | `build.yml` 的 `Patch asset name pattern` 步骤把 `${{ inputs.platform }}`、`${{ inputs.asset-name-pattern }}`、`${{ inputs.asset-prefix }}` 直接拼进 bash（如 `platform="${{ inputs.platform }}"`），输入含 shell 元字符时可注入命令 | 构建/发布输入进入 shell 执行，存在命令注入与输出篡改风险                                                                        | 新增步骤级 `env:`（`PLATFORM`、`ASSET_NAME_PATTERN`、`ASSET_PREFIX`）承接表达式，`run` 内全部双引号引用并改为纯 bash 字符串替换/参数扩展；开启 `set -euo pipefail`；`run` 内不再出现 `${{ }}` 直接插值                             | 步骤 `run` 中无 `${{`；含空格/引号/`$()`/反引号等输入仅按字面处理且不执行命令；输出 platform 与原逻辑等价；`actionlint` 通过 |

**附带格式修复（仅格式改动）：** 本轮为通过 Prettier 前端格式门，对 6 个既有前端文件执行了 Prettier 格式化，不改变语义：`src/App.css`、`src/components/Sidebar.tsx`、`src/components/ui/SettingContainer.tsx`、`src/components/update-checker/portableInstaller.test.ts`、`src/lib/update/updateCheck.ts`、`src/styles/theme.css`。

**平台矩阵恢复边界：** `release.yml` 顶部注释明确：当前 `publish-release` 严格校验 Windows x64 资产命名与 `latest.json` `.platforms` 键/url/signature；恢复 `build.yml` 中注释保留的 macOS/Linux/Windows ARM64 矩阵前，必须先同步扩展 `publish-release` 的资产命名与 `.platforms` 校验，否则其它平台资产会被拒绝。详见第 4.5 与第 6 节。

### 3.7 触发契约（修复后实际覆盖）

**必需 workflow（always-run，无 `paths` 过滤）：**

- **`code-quality`（`code-quality.yml`，必需）**：`pull_request`（所有 PR）、`push: branches: [main]`、`workflow_dispatch`。无 `paths` 过滤；每个 PR 的 head commit 与每次主干 push 都产生 `code-quality` check-run（跑版本同步、翻译/脚本检查、lint、Prettier、actionlint、`build` 等）。
- **`rust-tests`（`test.yml`，必需）**：`pull_request`（所有 PR）、`push: branches: [main]`、`workflow_dispatch`。无 `paths` 过滤；每个 PR/主干 push 都跑 `cargo fmt -- --check` + `cargo test`（约十余分钟）。
- **`playwright`（`playwright.yml`，必需）**：`pull_request`（所有 PR）、`push: branches: [main]`、`workflow_dispatch`。无 `paths` 过滤；每个 PR/主干 push 都跑 Playwright。

**取舍：** docs-only、前端-only PR 也会运行上述三项（尤其 `rust-tests` 约十余分钟），换取必需检查在每个 PR head 与 `push: main` 始终存在：不会再因路径不匹配而缺少必需 check-run、分支保护卡 `Expected`，release preflight 也能按被发布提交查到同 commit 三项 green。正确性优先于机器时间；未来若改 required wrapper 或使用 `ci-scope`/scope 过滤，必须同步更新分支保护（contexts 名称与产生机制）与本文，并确保每个 PR head 仍产生三个必需检查。

**非必需 / 复用 workflow 触发保持：**

- **`Main Branch Build`（`main-build.yml`）**：仅 `push: branches: [main]`（无 `paths`）；不响应 `pull_request` / `workflow_dispatch`。调用 `build.yml`，调用 job 与顶层仅 `contents: read`（`build.yml` 完全继承 read），仅 Windows x64，`upload-artifacts: true`，不传 secrets。
- **`Build Test`（`build-test.yml`）**：仅 `workflow_dispatch`（无 push/PR 触发）；调用 job 与顶层仅 `contents: read`。
- **`PR Test Build`（`pr-test-build.yml`）**：仅 `workflow_dispatch`（输入 `pr_number`，无 push/PR 触发）；`build-test` 调用 job 仅 `contents: read`（仅 `comment-on-pr` job 另需 `pull-requests: write` 发评论）。
- **`nix-check`（`nix-check.yml`）**：仅 `workflow_dispatch`（原 `push` / `pull_request` 段保持注释）。
- **`Release`（`release.yml`）**：仅 `push` 标签 `vX.Y.Z` 与 `workflow_dispatch`（既有 tag 重放）；所有 tag 全局串行（固定 `concurrency.group = release`、`cancel-in-progress: false`）；`publish-tauri` 调用 job 为 `contents: write`，其余写权限仅 `create-release`/`publish-release`。dispatch 仅支持被发布提交已有三项必需检查的 tag（示例 `v0.11.1`；always-run 前旧 tag 如 `v0.10.x` 重放会在 P8 等待 3000s 后超时失败），见第 4 节。
- **`build.yml`**：仅 `workflow_call`（被上述 workflow 复用，不独立触发）；无顶层/job 级 `permissions`，权限完全继承调用方；`Patch asset name pattern` 经 `env:` 传参并双引号纯 bash 处理，无 `${{ }}` 直插 shell（见第 4.4 节）。

---

## 4. 发布门禁契约（`release.yml`）

### 4.1 触发、串行与权限

- 触发：`push` 标签匹配 `^v[0-9]+.[0-9]+.[0-9]+$`；或 `workflow_dispatch` 输入 `tag`（只允许重放 origin 已存在的既有 tag，不允许通过 dispatch 新造 tag；dispatch 输入说明示例为 `v0.11.1`）。**重放边界：** 仅支持被发布提交已产生 `code-quality`/`rust-tests`/`playwright` 三项必需检查的 tag；always-run 门禁上线前的历史 tag（如 `v0.10.x`）没有这些 check-run，重放会在 P8 等待 3000s 后超时失败（若更早被 P6 已公开 release 拒绝则更早失败），不会公开。
- 单一 tag 真源：`PONY_RELEASE_TAG = github.event.inputs.tag || github.ref_name`；所有 job 只读该变量，不直接混用 `github.ref_name`。
- 串行：`concurrency.group = release`（固定值，不按 tag 分组），`cancel-in-progress: false`；所有 tag 的发布（push 新 tag 与 dispatch 旧 tag、不同 tag 之间）全局串行排队，后一 run 必须等前一 run 结束后重新完整执行 preflight；避免不同 tag 并行运行在 P7 通过后竞争 `releases/latest` 造成 TOCTOU 回退（旧版本覆盖新 latest）。同 tag 重复 run 自然也串行。
- 权限：顶层 `contents: read`；`preflight` 需读 Checks API，单独声明 `permissions: { contents: read, checks: read }`；写权限只在调用方 job 声明：`create-release`、`publish-release`、`publish-tauri` 为 `contents: write`。`publish-tauri` 复用的 `build.yml` 无顶层/job 级 `permissions`，`GITHUB_TOKEN` 权限完全继承调用方（因此发布调用得 `contents: write`）；`main-build.yml`/`build-test.yml`/`pr-test-build.yml` 的调用 job 仅 `contents: read`（各自顶层也 read），继承只读即可完成 checkout/artifact 上传。可复用 workflow 权限只能维持或降低：callee 声明 write 而 caller read 会 `startup_failure`，故不在 `build.yml` 内声明权限。
- checkout 必须钉住待发布 tag（`ref: inputs.tag || github.ref`），`fetch-depth: 0`、`fetch-tags: true`；不能拿 dispatch 时的 `main` 最新代码去构建旧 tag。
- 各 job 超时：`preflight: 55m`、`create-release: 10m`、`publish-release: 15m`；`publish-tauri` 调用 job 不写 `timeout-minutes`，构建超时写在被复用的 `build.yml` job（`125m`）。

### 4.2 `preflight` 逐项断言（全部硬失败，在 Windows 构建前执行）

| 编号 | 断言                                                                                                                                                                                                                                                                                                                                                                                                                                         | 失败语义                                                                                                                                         | 判定方式/证据                                                                                                                                                      |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| P1   | `PONY_RELEASE_TAG` 满足 `^v[0-9]+\.[0-9]+\.[0-9]+$`                                                                                                                                                                                                                                                                                                                                                                                          | 非法 tag 立即失败                                                                                                                                | `grep -qE` 格式断言                                                                                                                                                |
| P2   | 仅 `workflow_dispatch` 时：输入 tag 在 `origin` 上真实存在                                                                                                                                                                                                                                                                                                                                                                                   | 拒绝「新造 tag」重放                                                                                                                             | `git ls-remote --tags --exit-code origin "refs/tags/$tag"`                                                                                                         |
| P3   | 被检出的提交（tag 指向提交）在 `origin/main` 历史上                                                                                                                                                                                                                                                                                                                                                                                          | 拒绝发布未合入主干的 tag                                                                                                                         | `git fetch origin main` 后 `git merge-base --is-ancestor HEAD origin/main`                                                                                         |
| P4   | 四处版本同步且等于 tag 去掉 `v`：`package.json`、`src-tauri/tauri.conf.json`、`src-tauri/Cargo.toml` 的 `[package].version`、`src-tauri/Cargo.lock` 中根包 `pony-speak` 的 `version`                                                                                                                                                                                                                                                         | 任一文件版本不一致、缺失、解析失败或与 tag 不符即失败                                                                                            | 直接执行 `node scripts/check-version-sync.mjs --tag "$PONY_RELEASE_TAG"`（Node 零依赖，非手写 awk/node 比对）；本地/PR 用 `bun run check:versions` 无 `--tag` 版本 |
| P5   | 签名 secrets 非空：`TAURI_SIGNING_PRIVATE_KEY`、`TAURI_SIGNING_PRIVATE_KEY_PASSWORD`                                                                                                                                                                                                                                                                                                                                                         | 缺失即失败（不产出未签名 updater 资产）                                                                                                          | 环境变量 `[ -n ... ]` 硬断言                                                                                                                                       |
| P6   | 目标 tag 的 release 状态：404 → 不存在（放行）；200 且 `draft == true` → 允许复用 draft；200 且 `draft == false` → 已公开，拒绝；其它 HTTP 状态/API 异常 → 失败                                                                                                                                                                                                                                                                              | 已公开 release 拒绝重放覆盖；API/权限异常不得当作「不存在」                                                                                      | `gh api --include repos/$GITHUB_REPOSITORY/releases/tags/$tag` 读取 HTTP 状态行与响应体分类，仅 404 视为不存在                                                     |
| P7   | **目标版本严格晚于当前 latest**（`Assert target version advances over latest`，紧随 P6）：调用 `gh api --include repos/$GITHUB_REPOSITORY/releases/latest`；404 → 尚无已发布 latest，放行（允许首个 release）；200 → `.tag_name` 必须匹配 `^v[0-9]+\.[0-9]+\.[0-9]+$`，目标 tag 不得等于该 latest tag，且把目标 tag 与 latest tag 两行用 `sort -V` 排序后最小的必须是 latest tag（即目标必须按版本严格更新）；其它 HTTP 状态/API 异常 → 失败 | 目标 tag 等于或旧于当前 `releases/latest`、latest tag 非合法 `vX.Y.Z`、或 latest API 返回非 404/200 时失败；禁止发布降级或把 latest 回退到旧 tag | `gh api --include .../releases/latest` 状态行+响应体分类；`sort -V` 版本比较；只在 404 或合法前进时通过                                                            |
| P8   | 被发布提交 `HEAD` 上的必需检查 `code-quality`、`rust-tests`、`playwright` 全部完成且结论为 `success`：查询 check-runs 时显式过滤 `head_sha == <sha>`（分页 `per_page=100 --paginate`），同名多条按 check-run `id` 取最大（最新）一条；等待预算 `MAX_WAIT_SECONDS=3000`（50 分钟，轮询间隔 `POLL_INTERVAL_SECONDS=15`）                                                                                                                       | 结论非 `success` 立即失败；缺失/未完成时轮询等待，超过 3000s 仍 pending/缺失则 fail-closed 失败；**缺失不得当作通过**                            | GitHub Checks API `repos/{repo}/commits/{sha}/check-runs`；preflight job `timeout-minutes: 55` 覆盖最长等待并留收尾余量；需要 `checks: read` 权限                  |

**旧 tag 重放边界（P8）：** `workflow_dispatch` 只适合已有三项必需检查记录的 tag（如 always-run 门禁上线后的 `v0.11.1` 及后续版本）；always-run 前的历史 tag（如 `v0.10.x`）在对应提交上不存在 `code-quality`/`rust-tests`/`playwright` check-run，即使 P1–P7 通过，也会在 P8 轮询到 `MAX_WAIT_SECONDS=3000` 后超时失败，且不会创建公开 release。

### 4.3 `create-release`（只创建/复用 draft）

- `needs: preflight`，输出 `release-id`（`actions/github-script` 返回 `release.id`）。
- 行为：
  - 404 → 创建 `draft: true`、`prerelease: false`、`generate_release_notes: true` 的 release。
  - 已存在且 `draft == true` → 复用其 `id`（允许失败后幂等重跑）。
  - 已存在且 `draft == false` → **硬失败**（即使 preflight 被绕过也不允许写已公开 release）。
  - 其它 API 错误原样失败。
- 此 job 不公开 release、不改 latest；已公开 release 的拒绝还由 preflight P6 提前完成。

### 4.4 `publish-tauri`（只构建并上传到 draft）

- `needs: create-release`；调用 `./.github/workflows/build.yml`，传入：
  - `platform: windows-latest`、`target: x86_64-pc-windows-msvc`；
  - `release-id: ${{ needs.create-release.outputs.release-id }}`；
  - `asset-prefix: "Pony_Speak"`、`asset-name-pattern: "[version]_[arch][setup][ext]"`；
  - `upload-artifacts: false`（不另存 Actions artifact，直接进 draft release）；
  - `ref: inputs.tag || github.ref`（固定待发布 tag）；
  - `no-cache: true`（发布构建不复用 Rust 缓存，避免陈旧 native 产物进入发布包）。
- **权限继承边界：** `publish-tauri` 调用 job 声明 `permissions: contents: write`；被复用的 `build.yml` 不声明顶层或 job 级 `permissions`，`build` job 完全继承调用方权限，从而获得上传 draft 资产所需的 write。`main-build.yml`/`build-test.yml`/`pr-test-build.yml` 的调用 job 仅 `contents: read`（各自顶层 read）。可复用 workflow 权限只能维持或降低：callee 声明 write 而 caller read 会 `startup_failure`，不得在 `build.yml` 内声明更高权限。
- **shell 注入边界（`Patch asset name pattern`）：** 步骤将 `platform`/`asset-name-pattern`/`asset-prefix` 经 `env:`（`PLATFORM`、`ASSET_NAME_PATTERN`、`ASSET_PREFIX`）传入，`run` 内全部双引号引用并使用纯 bash 字符串替换/参数扩展（`set -euo pipefail`），不使用 `${{ }}` 直接插值；修改时不得退回表达式直接拼 shell。
- **secrets 边界：** `secrets: inherit` 仅保留在此调用（`release.yml` → `publish-tauri` → `build.yml`），用于透传发布签名密钥。`main-build.yml`、`build-test.yml`、`pr-test-build.yml` 的 `uses: build.yml` 已移除 `secrets: inherit`。`build.yml` 只在 `inputs.release-id != ''` 时注入 `TAURI_SIGNING_PRIVATE_KEY` / `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` 并启用 updater 签名产物，普通 PR/主干构建禁用签名。
- 当前矩阵只启用 Windows x64（其它平台仅注释保留，不参与发布）；恢复 macOS/Linux/ARM64 矩阵前必须按第 4.5 节同步扩展发布校验，否则资产会被拒绝。
- 上传目标必须是 draft release；构建失败即阻断 `publish-release`（`needs` 链）。

### 4.5 `publish-release` 公开前逐项校验

`needs: [create-release, publish-tauri]`；在 PATCH 公开之前全部断言必须通过，任一失败则 release 保持 draft、不得设为 latest。

| 编号 | 断言                                                                                                                                                                                                                                                                                                                                                                                                                                | 失败语义                                                                                               |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| R1   | 按 `release-id` 重新读取 release，`draft == true`                                                                                                                                                                                                                                                                                                                                                                                   | 非 draft 失败，禁止重复公开/覆盖                                                                       |
| R2   | 期望资产名**精确匹配各恰好 1 个**且 `size > 0`：`Pony_Speak_<ver>_x64-setup.exe`、`Pony_Speak_<ver>_x64-setup.exe.sig`、`Pony_Speak_<ver>_x64.msi`、`Pony_Speak_<ver>_x64.msi.sig`、`latest.json`（`ver = tag` 去掉 `v`）                                                                                                                                                                                                           | 缺失、重名、0 字节失败                                                                                 |
| R3   | 资产列表中任何其它 `.exe` / `.msi` 资产均拒绝                                                                                                                                                                                                                                                                                                                                                                                       | 出现不明来源安装包失败                                                                                 |
| R4   | 下载 `latest.json` 非空、合法 JSON                                                                                                                                                                                                                                                                                                                                                                                                  | 空/非法 JSON 失败                                                                                      |
| R5   | `latest.json.version` 严格等于 `ver`                                                                                                                                                                                                                                                                                                                                                                                                | 版本不一致失败                                                                                         |
| R6   | `.platforms` 为非空对象，且必须包含 `windows-x86_64`                                                                                                                                                                                                                                                                                                                                                                                | 平台为空或缺少 `windows-x86_64` 失败                                                                   |
| R7   | 对 `.platforms` 中**每一个**平台条目分别校验：① `signature` 非空；② `url` 以 `https://github.com/<repo>/releases/download/v<ver>/` 开头；③ `url` 的文件名（basename）必须是上述 `.exe` 或 `.msi` 安装器之一；④ 下载对应 `<basename>.sig` 资产非空，且其去除换行并 trim 后的签名文本与 `latest.json` 中该平台 `signature`（trim 后）严格相等。兼容 Tauri 真实三键（`windows-x86_64` / `windows-x86_64-msi` / `windows-x86_64-nsis`） | 任一平台条目缺签名、URL 前缀/文件名非法、对应 `.sig` 缺失/为空或签名不匹配失败；不要求平台键“恰好一个” |
| R8   | 仅当 R1–R7 全部通过后，执行一次原子 PATCH：`draft=false`、`prerelease=false`、`make_latest=true`                                                                                                                                                                                                                                                                                                                                    | 任一校验失败不得进入公开步骤                                                                           |

**MinIO 更新镜像（公共源）：** R1–R7 通过后、R8 公开前，`publish-release` 会把 `latest.json` 与两个安装器及其 `.sig` 同步到 MinIO 桶 `pony-speak`（公网 `https://s3.ponyjob.top/pony-speak/`），并把镜像清单里各平台 `url` 改写为镜像地址（签名保持不变）；同步后回读公网 `latest.json` 校验 `version`。镜像步骤失败即阻断公开（`MINIO_S3_ACCESS_KEY` / `MINIO_S3_SECRET_KEY` 在 preflight 硬校验）。先同步镜像再公开是必须的：客户端 `endpoints` 以镜像为先、GitHub 兜底，镜像若滞后于 GitHub，Tauri 更新器会在第一个可解析的清单处终止，不会回退到 GitHub。

**平台边界（与 `release.yml` 顶部注释一致）：** 当前 R2 只期望 Windows x64 的 `-setup.exe` / `.msi` 及其 `.sig` 与 `latest.json`，R6/R7 要求包含 `windows-x86_64` 且逐平台 URL 文件名必须落在上述安装器集合。恢复 `build.yml` / `release.yml` 中注释保留的 macOS/Linux/Windows ARM64 矩阵前，必须先同步扩展 `publish-release` 的资产命名与 `.platforms` 校验；否则其它平台资产/平台键会被严格校验拒绝。

### 4.6 发布后核验（同一 `publish-release` job 的后续步骤）

公开后轮询/重试：`attempts=30`、`sleep 5`（最多 30 次、每次间隔 5 秒，约 150 秒窗口；超时失败让 job 红灯，`publish-release` job timeout 15m）：

- `GET repos/{repo}/releases/tags/{tag}` 与 `GET repos/{repo}/releases/latest` 均成功；
- 公开 release：`draft == false`、`prerelease == false`、`html_url` 非空；
- `releases/latest` 的 `tag_name == $PONY_RELEASE_TAG`；
- release 资产中五个期望文件（`exe`、`exe.sig`、`msi`、`msi.sig`、`latest.json`）各恰好 1 份；
- 重新下载公开后的 `latest.json`：`.version == ver`，`platforms["windows-x86_64"].url` 与 `.signature` 非空，且该 URL 文件名确实存在于该 release 的资产列表中。（其余平台条目已在公开前由 R7 逐个校验；发布后核验读取 `windows-x86_64` 字段。）
- 任一发布后核验失败 → job 失败（公开已发生，需要人工修复/撤回；因此公开前校验必须尽量穷尽）。

### 4.7 发布门负样本验收清单（必须都失败在公开之前，除非注明）

1. tag 格式非法 → P1 失败。
2. dispatch 一个不存在于 origin 的 tag → P2 失败。
3. tag 指向未合入 `origin/main` 的提交 → P3 失败。
4. 四处版本文件任一处不一致/缺失（只改 `package.json` 不改 `tauri.conf.json` / `Cargo.toml` / `Cargo.lock`，或 `--tag` 与版本不符）→ P4 失败。
5. 缺失签名 secret → P5 失败。
6. 目标 tag 已有已公开 release → P6（preflight）与 `create-release` 均失败；已有 draft → 复用该 draft，不新建第二份。
7. 目标 tag 等于或旧于当前 `releases/latest`，或 latest 的 `tag_name` 非合法 `vX.Y.Z`，或 `releases/latest` 返回非 404/200 → P7 失败（404 表示尚无已发布 release，允许首个 release）。
8. 被发布提交缺少 `code-quality`/`rust-tests`/`playwright` 任一绿灯：结论失败立即失败；缺检查/一直 pending → 轮询 3000s 后超时失败（preflight 总超时 55m）。always-run 门禁上线前的历史旧 tag（如 `v0.10.x`）重放同样没有三项 check-run，在通过更早断言后也会等待 3000s 超时失败且不公开；`workflow_dispatch` 仅支持被发布提交已产生三项必需检查的 tag（示例 `v0.11.1`）。
9. 资产缺失/重名/0 字节，或出现额外 `.exe`/`.msi` → R2/R3 失败。
10. `latest.json` 为空/非法 JSON/版本不符 → R4/R5 失败。
11. `.platforms` 为空或不含 `windows-x86_64` → R6 失败。
12. 任一平台条目的 URL 指向非本 tag 前缀、文件名不是期望安装器，或 signature 为空 → R7 失败。
13. 任一平台条目对应的 `<basename>.sig` 缺失、为空，或签名内容与 `latest.json` 中该平台 signature 不一致 → R7 失败。
14. 全部通过并公开后：`releases/tags/<tag>` 仍 draft/prerelease、`html_url` 为空、`releases/latest` 不是该 tag、资产不全或 latest.json 不一致 → 30 次×5 秒（约 150 秒）发布后核验失败（公开后告警，需人工处理）。

**并发验收（非失败路径）：** 同时触发两个不同 tag 的发布时，固定 `release` 组只允许一个 run 处于 running，其余 queued；前一 run 完成后后一 run 才重新执行完整 preflight（含 P7），若目标 tag 不晚于当前 `releases/latest` 则失败，无法产生跨 tag TOCTOU 回退。

---

## 5. 分支保护部署契约（`main`）

> 分支保护是 GitHub 仓库设置，不随仓库文件版本化；本节是部署与核对口径，不能靠 workflow 自动生效。

**目标配置：**

| 配置项                                  | 值                                                 | 作用                                                                        |
| --------------------------------------- | -------------------------------------------------- | --------------------------------------------------------------------------- |
| Required status checks                  | `code-quality`、`rust-tests`、`playwright`         | 三项任一未成功不得合并到 `main`                                             |
| Require branches up to date（`strict`） | `true`                                             | 合并前要求基于最新 `main` 重跑必需检查，避免旧绿合并到新主干                |
| Allow force pushes                      | `false`                                            | 禁止改写 `main` 历史                                                        |
| Allow deletions                         | `false`                                            | 禁止删除 `main`                                                             |
| Enforce admins                          | `true`                                             | 管理员同样不可绕过红灯合并/强制推送；紧急破例需临时改配置并留记录，事后恢复 |
| Required PR reviews                     | 本轮不强制（单人维护；如启用需同步 PR 模板与流程） | 评审仍靠人工/PR 流程，不冒充机械门                                          |

**必需检查产生机制（前置）：**

- `code-quality.yml`、`test.yml`、`playwright.yml` 均无 `paths` 过滤，在 `pull_request`（所有 PR）与 `push: main` 上始终运行；因此每个 PR 的 head commit 与每次主干 push 都会生成三个同名 check-run，不会出现路径过滤导致的 `Expected` 缺失，也不需要“用 `workflow_dispatch` 临时补跑缺失检查”的绕过方案。
- 未来若改用 required wrapper，或在三份必需 workflow 上恢复 scope/`paths` 过滤，必须同步更新分支保护配置（contexts 名称与产生机制）与本文件，并确保每个 PR head 仍产生全部三个必需检查；不得以路径过滤减少必需检查的出现。
- 必须在三份必需工作流已合并到 `main` 且至少产生一次成功 check run 后部署保护，以确认 contexts 字符串与 check run 名称完全一致；否则 PR 会因名称不匹配卡死。
- check run 名称必须与 job id 一致；若 workflow 改名/加 `name:`，必须在同一变更内更新保护配置与本文。

**部署命令（仓库管理员执行，先核对后生效）：**

```bash
gh api -X PUT repos/lanhui100/pony-speak/branches/main/protection \
  -H "Accept: application/vnd.github+json" \
  --input - <<'JSON'
{
  "required_status_checks": {
    "strict": true,
    "contexts": ["code-quality", "rust-tests", "playwright"]
  },
  "enforce_admins": true,
  "required_pull_request_reviews": null,
  "restrictions": null,
  "allow_force_pushes": false,
  "allow_deletions": false
}
JSON
```

**生效后核对：**

```bash
gh api repos/lanhui100/pony-speak/branches/main/protection \
  --jq '{
    contexts: .required_status_checks.contexts,
    strict: .required_status_checks.strict,
    enforce_admins: .enforce_admins.enabled,
    force_pushes: .allow_force_pushes.enabled,
    deletions: .allow_deletions.enabled
  }'
```

期望输出：`contexts` 恰为 `["code-quality","rust-tests","playwright"]`，`strict=true`，`enforce_admins=true`，`force_pushes=false`，`deletions=false`。

**部署与回归注意：**

- 部署/变更后做一次非破坏性核对（API 配置 + 一次普通 PR 三项全绿可合并）；禁止为了测试在 `main` 上做 force push/删除等破坏性验证。
- docs-only/前端-only PR 也会运行三项必需检查（尤其 `rust-tests` 约十余分钟），属于 always-run 契约的预期行为；评审与合并等待时间按此预估，不得为此恢复 paths 过滤。
- 现状核对：`gh api repos/lanhui100/pony-speak/branches/main/protection` 当前返回 404（尚未部署保护），`v0.11.0` 标签存在于本地与远端；保护缺失是 PR #6 红灯仍合并的直接原因之一。

---

## 6. Non-Goals 与「靠 review」的边界

**本轮不做（明确排除，不虚报）：**

1. **不落地 L4 nightly**：不新增定时全量回归 workflow；第 1 节只登记为规划。后续落地须单独评审并更新本文。
2. **不引入动态变更面脚本**：不移植 pony-agent 的 `ci-scope.mjs` 矩阵调度；三个必需 workflow 保持无 `paths` 过滤的全量运行（正确性优先），非必需 workflow 触发保持现状；未来改 required wrapper/scope 过滤必须同步分支保护与本文（见第 5 节）。
3. **不恢复暂停的平台矩阵**：不启用 macOS/Linux/Windows ARM64 发布或构建矩阵，不恢复 `nix-check` 自动触发。注意 `release.yml` 顶部边界：当前 `publish-release` 严格校验 Windows x64 资产命名与 `.platforms`，恢复其它平台前必须先扩展资产命名与 `.platforms` 校验，否则其它平台资产会被拒绝。
4. **不强制安装 Git hooks**：不强制 `.githooks`/`core.hooksPath`；`bun run verify` 是入口，是否本地挂载由开发者决定。
5. **本轮不接入 Clippy（L1 边界/规划项）**：本地缺系统库/Vulkan 着色器无法实测，按「未验证不硬上」原则不写进 CI；`package.json` 无 clippy npm 脚本；L1 边界/规划项：后续由环境完备方验证无既有告警后再接入，并同步更新本文与脚本。不引入 pony-agent 的 Clippy 棘轮基线/自检体系。
6. **不改产品行为/翻译文案的实质内容**：红灯修复只做必要的 ESLint 品牌词配置与测试夹具纠正；6 个既有前端文件（`App.css`、`Sidebar.tsx`、`SettingContainer.tsx`、`portableInstaller.test.ts`、`updateCheck.ts`、`theme.css`）仅做 Prettier 格式化，不做无关重构；发布密钥透传最小化只调整 workflow secrets 传递，不改变签名密钥内容与构建产物契约。
7. **不把 GitHub 设置代码化**：不引入 Terraform/规则集文件；分支保护靠第 5 节管理员部署与 API 核对。
8. **不保证签名私钥的真实性与外部服务可用性**：门禁只能检查 secrets 非空、签名资产存在且与 `latest.json` 的签名文本一致、`releases/latest` 可查询且版本前进；私钥托管、GitHub/签名服务故障不在门禁可证明范围。
9. **不做安装包运行时验收**：门禁校验资产存在、精确命名、签名对应与 `latest.json` 一致性；安装器在真实 Windows 上的安装/升级/自启动体验仍需人工或后续 L4 覆盖。

**只能靠人工 review 保证的事项：**

- 代码语义正确性、架构边界、性能与安全逻辑；测试是否真的断言了行为而不是「空跑通过」。
- 三项必需 workflow 是否保持无路径过滤、每个 PR head 仍生成 `code-quality`/`rust-tests`/`playwright` 三个同名 check run；非必需 workflow 触发是否被意外改变。
- 新增/改名必需检查时是否同步第 5 节分支保护与本文件；恢复 macOS/Linux/ARM64 矩阵时是否同步扩展 `publish-release` 资产命名与 `.platforms` 校验。
- 是否误在非发布调用（`main-build` / `build-test` / `pr-test-build`）加回 `secrets: inherit`；`secrets: inherit` 仅允许保留在 `release.yml` 的 `publish-tauri`。
- `release.yml` 的 `concurrency.group` 是否保持固定 `release`、`cancel-in-progress: false`，未改回按 tag 分组；`build.yml` 是否保持无 `permissions` 并完全继承调用方（`release` 的 `publish-tauri` 调用 job 为 write，非发布调用 job 为 read），避免 callee write/caller read 的 `startup_failure` 与权限越界。
- `build.yml` 的 `Patch asset name pattern` 是否保持 `env:` 传参 + 双引号纯 bash 字符串替换（`run` 内无 `${{ }}` 直插）；重放旧 tag 前是否确认其提交已产生三项必需检查（always-run 上线前的历史 tag 如 `v0.10.x` 不可重放）。
- 发布说明/变更内容是否符合实际变更；版本 bump 是否更新四处版本文件并通过 `scripts/check-version-sync.mjs` 校验，且新 tag 严格晚于当前 `releases/latest`。
- 分支保护配置是否被管理员临时放宽（API 核对只能证明当前配置，不能证明每次变更经过审批）。

---

## 7. 本地验证命令速查

> 以 `package.json`/workflow 最终脚本为准；以下命令在工作区根目录执行。`bun run verify` 依赖本地已安装 `actionlint` 与 `cargo`/`rustfmt`。

`package.json` 中 `verify` 的最终顺序：

```text
check:versions → check:translations → check:color-fallbacks → check:model-languages → check:catalog → test:keyboard → lint → check:workflows → format:check:frontend → format:check:backend → build
```

| 目的                          | 命令                                                                                                                                                                                                   | 对应门禁                                      |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------- |
| 一键 L0 快速门                | `bun run verify`                                                                                                                                                                                       | L0（上述完整顺序；需要 `actionlint` 在 PATH） |
| 四处版本同步检查              | `bun run check:versions`（或 `node scripts/check-version-sync.mjs`；发版预检等价 `--tag vX.Y.Z`）                                                                                                      | `code-quality` / `release preflight`          |
| 前端 lint（ESLint + i18next） | `bun run lint`                                                                                                                                                                                         | `code-quality`                                |
| 前端格式（Prettier）          | `bun run format:check:frontend`（`bun run format:check` 会连后端 cargo fmt 一起跑）                                                                                                                    | `code-quality` / `verify`                     |
| 后端 Rust 格式                | `bun run format:check:backend`（等价 `cd src-tauri && cargo fmt -- --check`）                                                                                                                          | `rust-tests` / `verify`                       |
| 类型检查 + 前端构建           | `bun run build`                                                                                                                                                                                        | `code-quality`                                |
| 脚本检查合集                  | `bun run check:translations && bun run check:color-fallbacks && bun run check:model-languages && bun run check:catalog && bun run test:keyboard`                                                       | `code-quality` / `verify`                     |
| workflow 静态检查             | `bun run check:workflows`（即 `actionlint`）或 `actionlint -no-color .github/workflows/*.yml`                                                                                                          | `code-quality`                                |
| Rust 测试                     | `cd src-tauri && cargo test`                                                                                                                                                                           | `rust-tests`                                  |
| 前端 E2E                      | `bun run test:playwright`（首次需 `bunx playwright install chromium`）                                                                                                                                 | `playwright`                                  |
| 分支保护核对                  | 见第 5 节 `gh api .../branches/main/protection` 命令                                                                                                                                                   | 分支保护部署契约                              |
| 发布状态与 latest 核对        | `gh release view vX.Y.Z --json isDraft,isPrerelease,publishedAt,assets`；`gh api repos/lanhui100/pony-speak/releases/latest --jq .tag_name`（发布前目标 tag 必须严格晚于该值）                         | L3 发布前 latest 门 / 发布后核验              |
| 发布并发与权限继承核对        | `grep -n -A2 '^concurrency:' .github/workflows/release.yml`（期望 `group: release`、`cancel-in-progress: false`）；`grep -n 'permissions' .github/workflows/build.yml`（期望无命中，权限由调用方声明） | L3 全局串行 / 复用 workflow 权限继承          |
| secrets 透传核对              | `grep -rn "secrets: inherit" .github/workflows`（期望只命中 `release.yml` 的 `publish-tauri`）                                                                                                         | L3 密钥最小化                                 |

**Clippy 状态：** 当前无 Clippy npm 脚本、无 CI 门（L1 边界/规划项）；不要在本地自检或文档中把它当作已有门禁。后续由环境完备方验证无既有告警后再接入。

**最小提交前自检建议：**

```bash
bun run verify
actionlint -no-color .github/workflows/*.yml

# 涉及 Rust 时：
(cd src-tauri && cargo fmt -- --check && cargo test)

# 涉及前端交互/E2E 时：
bun run test:playwright
```

---

## 8. 三层门禁与流水线升级契约（2026-12 迭代真值）

> 本节记录 P0–P2 流水线升级后相对第 1–7 节的新增与修订真值；三项分支保护必需检查名（`code-quality`、`rust-tests`、`playwright`）及第 4 节 `release.yml` 发布门禁契约保持完全兼容、零破坏。

### 8.1 本地双层增量门禁（L0-a / L0-b）

- **安装入口**：`bun run hooks:install`（执行 `node scripts/install-hooks.mjs`，配置 `core.hooksPath = .githooks`）。开发者可选启用，逃生舱为 `--no-verify` 或 `PONY_SKIP_HOOKS=1`。
- **L0-a `.githooks/pre-commit`（目标 1–5s，严格增量）**：
  - 仅检查暂存文件（`git diff --cached`），并内置部分暂存漂移拦截（`PONY_ALLOW_PARTIAL_STAGE=1` 可显式放行）。
  - 按路径增量路由：Prettier、ESLint（`src/*.ts(x)`）、`rustfmt --edition 2021 --check`（`src-tauri/*.rs`）、版本同步、翻译校验、`color-mix()` 校验与本地 `actionlint`（如已安装）。
- **L0-b `.githooks/pre-push`（目标 10–60s，变更面增量）**：
  - 严格解析 Git `pre-push` stdin `<local_ref> <local_oid> <remote_ref> <remote_oid>` 元组（远端删除分支直接跳过）。
  - 仅文档变更秒级放行；前端变更跑 `test:frontend` + `tsc --noEmit`；Rust 变更跑 `cargo fmt --check` + `cargo check --tests`（设置 `PONY_PREPUSH_CLIPPY=1` 可切 Clippy）。
- **L0 `bun run verify` 更新顺序**：
  `check:versions` → `check:translations` → `check:color-fallbacks` → `check:model-languages` → `check:catalog` → `test:frontend`（自动发现全部 `src/**/*.test.ts`）→ `test:ci-scope` → `lint` → `check:workflows` → `format:check:frontend` → `format:check:backend` → `build` → `check:bundle-budget`。

### 8.2 PR 变更面路由与 Windows 编译门禁（L1）

- **Fail-safe 路由真值**：`scripts/ci-scope.mjs`（附自测 `scripts/ci-scope.test.mjs`，已接入 `code-quality` 与 `verify`）。
  - `pull_request` 事件使用 `git diff --name-only -z --no-renames <base>...<head>` 判定变更面；任何 git 异常、缺 SHA 或解析错误一律 fail-closed 回退全量。
  - `push`（含 `push: main`）与 `workflow_dispatch` **始终全量**，确保 `release.yml` P8 在主干提交上核验的三项必需检查为真全量绿灯。
- **`code-quality.yml`（必需检查 `code-quality`）**：新增 `runner.arch` 隔离的 Bun 缓存与 `ACTIONLINT_VERSION` 统一缓存；由单测 `test:keyboard` 升级为自动发现全量 `test:frontend` + `test:ci-scope`；在 `bun run build` 后新增确定性零抖动 `bun run check:bundle-budget`。
- **`test.yml`（必需检查 `rust-tests` + 并行 `rust-windows-check`）**：
  - `rust-tests` 保持同名必需检查且无顶层 `paths:` 过滤；PR 非 Rust 改动秒级跳过；命中 Rust 改动时将 `cargo fmt -- --check` 前置到 `apt-get` 与 `rust-cache` 之前实现 ~15s fail-fast，测试切换为 `cargo-nextest`（并行执行）+ `cargo test --doc`，并新增旁路 `cargo clippy --all-targets -- -D warnings`（`continue-on-error: true`，待确认零告警后转强阻断）。
  - 新增并行 job `rust-windows-check`（`windows-latest`，受 `ci-scope` 路由控制），在 PR/主干阶段执行 `cargo check --tests`，提前拦截 `src-tauri/src/` 中 Windows 条件编译破坏。
- **`playwright.yml`（必需检查 `playwright`）**：保持同名必需检查且无顶层 `paths:` 过滤；新增 `ci-scope` 路由（PR 非前端改动秒级跳过，`push: main` 始终全量），并补齐 Bun 与 `~/.cache/ms-playwright` 缓存。
- **`build.yml`**：统一为 `bun install --frozen-lockfile`（`!inputs.no-cache` 时启用 Bun 缓存，`release` 与 `nightly` 跳过），并在 Windows 构建尾部新增安装包体积审计（写入 `$GITHUB_STEP_SUMMARY` 并设 150 MB 异常膨胀硬上限）。

### 8.3 确定性性能防回退与 L4 夜间全量回归

- **PR 确定性硬门禁（零抖动）**：`scripts/check-bundle-budget.mjs` 校验 `dist/assets/` 的 gzip 体积上限（`Total JS <= 880 KB`、`Total CSS <= 35 KB`、`main-*.js <= 260 KB`、`main-*.css <= 30 KB`、`overlay-*.js <= 15 KB`、`overlay-*.css <= 10 KB`）。
- **L4 夜间全量回归（`.github/workflows/nightly-regression.yml`）**：每日 `03:30 UTC` + 手动触发，`concurrency.group = nightly-regression`（不取消），顶层仅 `contents: read`（不透传任何发布 secrets）；并行执行无缓存全量前端+Playwright、`ubuntu-24.04` 无缓存 Rust `nextest` + `doc` + 旁路 `clippy` + 旁路 `cargo-audit`，以及 `windows-latest` 无缓存完整构建与安装器体积审计。
