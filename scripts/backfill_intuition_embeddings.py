"""把记忆库里的每一条直觉算成向量，写进 ``intuitions_embeddings``。

一次性回填脚本。库里的历史条目没有向量，运行期虽然会「缺了就现算并回填」，但第
一次查重会因此多花几批请求；先跑一遍，把 92 条补齐，第一次真实运行就不用等。

三条约束：

* **凭据只从环境变量读**。命令行不接受 key，也不打印 key。缺 key 直接报错退出，
  不退回任何别的算法。
* **小批量 8 + 重试**由 :class:`~rdagent.scenarios.gf_quant.strategy.search.embedding.EmbeddingClient`
  负责：端点一次收 20 条会断连。
* **幂等**：已有向量、且 ``text_hash`` / 模型 / 维度都对得上的条目跳过；``--force``
  才会重算。第二次跑应该全部跳过。

写库之前先复制一份 ``<库文件>.before_embedding_<日期>``：这是唯一会改动历史记忆
文件的脚本，备份比事后解释便宜。``--dry-run`` 不写库、也不备份。

用法::

    python scripts/backfill_intuition_embeddings.py --dry-run
    python scripts/backfill_intuition_embeddings.py
    python scripts/backfill_intuition_embeddings.py --force
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

from rdagent.scenarios.gf_quant.strategy.search.embedding import (  # noqa: E402
    EmbeddingClient,
    EmbeddingUnavailable,
    draft_text,
    text_hash,
)
from rdagent.scenarios.gf_quant.strategy.search.novelty import (  # noqa: E402
    IntuitionMemory,
    default_memory_path,
)


def backfill(
    memory: IntuitionMemory,
    embedder: Any,
    *,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """给库里每条记录补上向量，返回统计。

    统计四个数：总数、新算、跳过、失败。失败不是异常——一批失败会记在 ``errors``
    里继续处理后面的批次，由调用方用返回的 ``failed`` 决定退出码；但接口彻底不可
    用时 ``EmbeddingUnavailable`` 会抛出来，因为那时后面的批次也一定失败。
    """

    rows = list(memory.rows())
    store = memory.embedding_store
    pending: list[tuple[str, str, str]] = []
    skipped = 0
    for row in rows:
        intuition_id = str(row["intuition_id"])
        digest = text_hash(row["title"], row["thesis"], row["mechanism"])
        if not force:
            cached = store.fetch(
                intuition_id,
                digest=digest,
                model=embedder.model,
                dimensions=embedder.dimensions,
            )
            if cached is not None:
                skipped += 1
                continue
        pending.append(
            (
                intuition_id,
                digest,
                draft_text(row["title"], row["thesis"], row["mechanism"]),
            )
        )

    report: dict[str, Any] = {
        "memory_path": str(memory.path),
        "total": len(rows),
        "embedded": 0,
        "skipped": skipped,
        "failed": 0,
        "errors": [],
        "dry_run": bool(dry_run),
        "force": bool(force),
    }
    if dry_run or not pending:
        report["would_embed"] = len(pending)
        return report

    # One batch at a time, so a failure costs that batch and not the whole run.
    for start in range(0, len(pending), int(embedder.batch_size)):
        chunk = pending[start : start + int(embedder.batch_size)]
        try:
            vectors = embedder.embed([text for _, _, text in chunk])
        except EmbeddingUnavailable as error:
            report["failed"] += len(chunk)
            report["errors"].append(f"{len(chunk)} record(s): {error}")
            continue
        for (intuition_id, digest, _), vector in zip(chunk, vectors):
            store.upsert(
                intuition_id,
                vector,
                digest=digest,
                model=embedder.model,
                dimensions=embedder.dimensions,
            )
            report["embedded"] += 1
    return report


def backup_path(memory_path: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return memory_path.with_name(f"{memory_path.name}.before_embedding_{stamp}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--memory-path",
        default=None,
        help="intuitions.sqlite 的路径；缺省用仓库里 git_ignore_folder 下的那份",
    )
    parser.add_argument("--dry-run", action="store_true", help="只报会算多少条，不写库也不备份")
    parser.add_argument("--force", action="store_true", help="已有向量也重算（换模型或换维度时用）")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="一次请求几条；上限 8，超过会被客户端拒绝",
    )
    args = parser.parse_args(argv)
    load_dotenv(PROJECT_ROOT / ".env")

    memory_path = Path(args.memory_path) if args.memory_path else default_memory_path()
    if not memory_path.exists():
        print(f"记忆库不存在：{memory_path}")
        return 2
    try:
        embedder = EmbeddingClient.from_settings()
    except EmbeddingUnavailable as error:
        print(f"向量接口不可用：{error}")
        return 2
    if args.batch_size is not None:
        try:
            embedder = embedder.with_batch_size(args.batch_size)
        except ValueError as error:
            print(f"批大小不合规：{error}")
            return 2

    if not args.dry_run:
        spare = backup_path(memory_path)
        if not spare.exists():
            shutil.copy2(memory_path, spare)
            print(f"备份到 {spare}")
        else:
            print(f"备份已存在，沿用 {spare}")

    with IntuitionMemory(memory_path) as memory:
        try:
            report = backfill(memory, embedder, dry_run=args.dry_run, force=args.force)
        except EmbeddingUnavailable as error:
            print(f"向量接口不可用，回填中止：{error}")
            return 2

    print(f"库文件：{report['memory_path']}")
    print(f"总条数：{report['total']}")
    if report["dry_run"]:
        print(f"会算：{report.get('would_embed', 0)}（dry-run，未写库）")
        print(f"跳过：{report['skipped']}")
        return 0
    print(f"新算：{report['embedded']}")
    print(f"跳过：{report['skipped']}")
    print(f"失败：{report['failed']}")
    for line in report["errors"]:
        print(f"  - {line}")
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
