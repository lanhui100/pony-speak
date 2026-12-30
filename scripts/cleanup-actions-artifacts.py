#!/usr/bin/env python3
"""Actions Artifact 清理器（体积/条数感知 + 审计豁免）。

背景（B205 / 2026-10-26 复盘）
-----------------------------
仓库级 artifact 配额（Free 档约 500 MB）在 2026-10 连续耗尽，根因有两条：
1. 上传侧保留期过长：单次夜间 `playwright-full-report` 均值 91.08 MiB，历史默认 90 天 ⇒ 单仓累积到 913 MiB；
2. 既有定时清理工作流 `artifact-cleanup.yml` **每次运行都失败**
   （`gh: To use GitHub CLI in a GitHub Actions workflow, set the GH_TOKEN environment variable`），
   自动化形同虚设；且其策略只有「时间阈值」，在「单条产物巨大」时必然失效
   （7 天 × 91 MiB = 637 MiB > 500 MB）。

本脚本把选择策略抽成**可离线单测**的纯逻辑（见 `scripts/tests/test_cleanup_actions_artifacts.py`）：
- **审计豁免**：名字命中 `PROTECTED_PATTERN`（promotion / approved 等晋升锚点）永不删除；
- **时间阈值**：创建时间早于 `--retention-days` 的非豁免产物进入删除计划；
- **分组条数上限**：按「归一化名字」分组（去掉 run-id / 时间戳等尾缀），每组只保留最新 `--keep-per-group` 条；
- **总容量上限**：计划保证「保留集」不超过 `--max-total-mb`，超出部分按创建时间从旧到新继续删；
- **dry-run**：默认只打印计划，不调用任何删除 API。

删除动作通过 `gh api -X DELETE` 执行（`--gh-bin` 可替换，便于离线测试注入假 gh）。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

# 审计锚点：promotion / approved 类产物是晋升与审计凭据（ADR-015），任何策略下都不得删除。
PROTECTED_PATTERN = re.compile(r"(approved|promotion)", re.IGNORECASE)
# 归一化分组：去掉名字里长度 ≥4 的数字串（run id / 时间戳 / sha 前缀等）。
_GROUP_NOISE = re.compile(r"[0-9a-f]{8,}|\d{4,}", re.IGNORECASE)


@dataclass(frozen=True)
class Artifact:
    id: int
    name: str
    size_in_bytes: int
    created_at: datetime

    @property
    def group(self) -> str:
        return _GROUP_NOISE.sub("<id>", self.name)


def parse_artifact(raw: dict) -> Artifact:
    created = raw["created_at"].replace("Z", "+00:00")
    return Artifact(
        id=int(raw["id"]),
        name=str(raw["name"]),
        size_in_bytes=int(raw.get("size_in_bytes") or 0),
        created_at=datetime.fromisoformat(created),
    )


def is_protected(artifact: Artifact) -> bool:
    return bool(PROTECTED_PATTERN.search(artifact.name))


@dataclass
class Plan:
    delete: list[Artifact]
    keep: list[Artifact]

    @property
    def delete_bytes(self) -> int:
        return sum(a.size_in_bytes for a in self.delete)

    @property
    def keep_bytes(self) -> int:
        return sum(a.size_in_bytes for a in self.keep)

    def watermark_ratio(self, max_total_mb: int) -> float:
        """保留集占容量上限的比例（B222 水位哨兵）。

        诚实边界：Actions 配额是**账号级**的，仓内无凭据读取账号用量；
        这里量的是「本仓保留集 / 本仓自设上限」——只能证明本仓这一侧离自设上限还有多远，
        不能替代账号级用量。上限非正时返回 0.0（无法判定水位）。
        """
        max_bytes = max_total_mb * 1024 * 1024
        if max_bytes <= 0:
            return 0.0
        return self.keep_bytes / max_bytes


def build_plan(
    artifacts: list[Artifact],
    *,
    now: datetime,
    retention_days: int,
    keep_per_group: int,
    max_total_mb: int,
) -> Plan:
    """计算删除计划（纯函数，无副作用）。"""
    if retention_days < 0:
        raise ValueError("retention_days 不得为负")
    if keep_per_group < 0:
        raise ValueError("keep_per_group 不得为负")

    protected = [a for a in artifacts if is_protected(a)]
    candidates = sorted(
        (a for a in artifacts if not is_protected(a)),
        key=lambda a: a.created_at,
        reverse=True,
    )

    cutoff = now - timedelta(days=retention_days)
    delete: list[Artifact] = []
    keep: list[Artifact] = []

    # 1) 分组条数上限：每组保留最新 keep_per_group 条（与时间阈值叠加生效）
    seen_per_group: dict[str, int] = {}
    for artifact in candidates:
        count = seen_per_group.get(artifact.group, 0)
        seen_per_group[artifact.group] = count + 1
        if count >= keep_per_group:
            delete.append(artifact)
        elif artifact.created_at < cutoff:
            delete.append(artifact)
        else:
            keep.append(artifact)

    # 2) 总容量上限：保留集（含审计豁免）超限时，从最旧的非豁免保留项开始继续删
    max_bytes = max_total_mb * 1024 * 1024
    kept_bytes = sum(a.size_in_bytes for a in protected) + sum(
        a.size_in_bytes for a in keep
    )
    if kept_bytes > max_bytes:
        for artifact in sorted(keep, key=lambda a: a.created_at):
            if kept_bytes <= max_bytes:
                break
            keep.remove(artifact)
            delete.append(artifact)
            kept_bytes -= artifact.size_in_bytes

    delete.sort(key=lambda a: a.created_at)
    keep.sort(key=lambda a: a.created_at, reverse=True)
    return Plan(delete=delete, keep=protected + keep)


def load_artifacts_file(path: Path) -> list[Artifact]:
    artifacts: list[Artifact] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        artifacts.append(parse_artifact(json.loads(line)))
    return artifacts


def enumerate_artifacts_via_gh(repo: str, gh_bin: str) -> list[Artifact]:
    """分页枚举全部 artifact（`gh api` 输出 JSON，每页 100）。"""
    artifacts: list[Artifact] = []
    page = 1
    while True:
        proc = subprocess.run(  # noqa: S603 —— 固定参数、无 shell
            [gh_bin, "api", f"repos/{repo}/actions/artifacts?per_page=100&page={page}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise SystemExit(
                f"gh api 枚举失败（page={page}）：{proc.stderr.strip()[:300]}"
            )
        payload = json.loads(proc.stdout or "{}")
        page_artifacts = payload.get("artifacts") or []
        artifacts.extend(parse_artifact(a) for a in page_artifacts)
        if len(page_artifacts) < 100:
            return artifacts
        page += 1


def delete_artifact(
    repo: str, artifact: Artifact, gh_bin: str, retries: int = 3
) -> bool:
    for attempt in range(1, retries + 1):
        proc = subprocess.run(  # noqa: S603 —— 固定参数、无 shell
            [
                gh_bin,
                "api",
                "-X",
                "DELETE",
                f"repos/{repo}/actions/artifacts/{artifact.id}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return True
        if attempt == retries:
            print(
                f"  ! 删除失败 id={artifact.id} name={artifact.name}: {proc.stderr.strip()[:160]}",
                file=sys.stderr,
            )
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Actions artifact 体积/条数感知清理（含审计豁免与 dry-run）"
    )
    parser.add_argument("--repo", required=True, help="owner/repo")
    parser.add_argument(
        "--artifacts-file", help="离线模式：每行一个 artifact JSON（跳过 gh 枚举）"
    )
    parser.add_argument(
        "--retention-days", type=int, default=7, help="时间阈值（天），默认 7"
    )
    parser.add_argument(
        "--keep-per-group",
        type=int,
        default=5,
        help="每组保留最新条数，默认 5（0=不按组保留）",
    )
    parser.add_argument(
        "--max-total-mb", type=int, default=350, help="保留集容量上限（MiB），默认 350"
    )
    parser.add_argument(
        "--watermark-threshold",
        type=float,
        default=0.8,
        help="水位告警阈值（0-1，默认 0.8）：保留集占上限比例超过它即以退出码 3 报告水位告警",
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不执行删除")
    parser.add_argument("--json-out", help="把计划写成 JSON（供 CI 步骤汇总）")
    parser.add_argument(
        "--gh-bin", default="gh", help="gh 可执行文件（测试注入假 gh 用）"
    )
    args = parser.parse_args(argv)

    now = datetime.now(timezone.utc)
    if args.artifacts_file:
        artifacts = load_artifacts_file(Path(args.artifacts_file))
    else:
        artifacts = enumerate_artifacts_via_gh(args.repo, args.gh_bin)

    plan = build_plan(
        artifacts,
        now=now,
        retention_days=args.retention_days,
        keep_per_group=args.keep_per_group,
        max_total_mb=args.max_total_mb,
    )

    # B222：水位哨兵。清理只能事后收拾，撞顶那一刻才发现就晚了——
    # 这里在「清理后」量一次保留集水位，超过阈值即告警（退出码 3）。
    # 诚实边界：配额是账号级的，本仓读不到账号用量；水位 = 本仓保留集 / 本仓自设上限。
    watermark = plan.watermark_ratio(args.max_total_mb)
    watermark_alert = args.max_total_mb > 0 and watermark >= args.watermark_threshold
    print(
        f"水位 {watermark:.1%}（保留集 / 上限 {args.max_total_mb} MiB；"
        f"阈值 {args.watermark_threshold:.0%}，{'告警' if watermark_alert else '正常'}）"
    )
    if watermark_alert:
        print(
            f"::warning::Actions Artifact 水位 {watermark:.1%} 已达告警阈值 "
            f"{args.watermark_threshold:.0%}（保留集 {(plan.keep_bytes / 1048576):.2f} MiB / "
            f"上限 {args.max_total_mb} MiB）"
        )

    print(
        f"枚举 {len(artifacts)} 条 / 保留 {len(plan.keep)} 条 / 计划删除 {len(plan.delete)} 条 "
        f"（释放 {(plan.delete_bytes / 1048576):.2f} MiB，保留 {(plan.keep_bytes / 1048576):.2f} MiB；"
        f"阈值 retention={args.retention_days}d group={args.keep_per_group} cap={args.max_total_mb}MiB）"
    )
    for artifact in plan.delete[:30]:
        print(
            f"  - {artifact.id} {artifact.name} {artifact.size_in_bytes} created={artifact.created_at.isoformat()}"
        )
    if len(plan.delete) > 30:
        print(f"  … 其余 {len(plan.delete) - 30} 条省略")

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "total": len(artifacts),
                    "delete": [
                        {
                            "id": a.id,
                            "name": a.name,
                            "size_in_bytes": a.size_in_bytes,
                            "created_at": a.created_at.isoformat(),
                        }
                        for a in plan.delete
                    ],
                    "keep_count": len(plan.keep),
                    "delete_bytes": plan.delete_bytes,
                    "keep_bytes": plan.keep_bytes,
                    "watermark_ratio": round(watermark, 6),
                    "watermark_threshold": args.watermark_threshold,
                    "watermark_alert": watermark_alert,
                    "max_total_mb": args.max_total_mb,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    if args.dry_run:
        print("[DRY-RUN] 未执行任何删除")
        # 退出码 3 = 水位告警（与 0 正常 / 1 删除失败区分），供 CI 单独判定「告警不置红」。
        return 3 if watermark_alert else 0

    deleted = 0
    for artifact in plan.delete:
        if delete_artifact(args.repo, artifact, args.gh_bin):
            deleted += 1
    print(f"已删除 {deleted}/{len(plan.delete)} 条")
    if deleted != len(plan.delete):
        return 1
    return 3 if watermark_alert else 0


if __name__ == "__main__":
    raise SystemExit(main())
