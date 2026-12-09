"""声海问答 · 本地知识库检索模块

设计目标：
1. 不依赖任何向量数据库或云服务，纯标准库实现，保证可移植；
2. 支持中英术语、缩写、定义的混合匹配；
3. 返回结果必须带「出处」，供智能体在回答中标注来源。

检索策略（三级）：
- 一级：术语中文名整体出现在问题中  → 得分 1.00
- 二级：英文全称或缩写出现在问题中  → 得分 0.95 / 0.90
- 三级：问题与条目文本的字符二元组覆盖率 → 0~1
"""

from __future__ import annotations

import csv
import re
from pathlib import Path


def _norm(text: str) -> str:
    """归一化：去空白、转小写，便于中文与英文匹配。"""
    return re.sub(r"\s+", "", text or "").lower()


def _bigrams(text: str) -> set[str]:
    """中文按字符二元组建索引，无需分词器。"""
    s = _norm(text)
    if len(s) < 2:
        return {s} if s else set()
    return {s[i : i + 2] for i in range(len(s) - 1)}


def _pick(row: dict, *keywords: str) -> str:
    """按列名关键字取值，兼容不同版本的表格模板。"""
    for key in row:
        if key and any(k in key for k in keywords):
            value = (row.get(key) or "").strip()
            if value:
                return value
    return ""


class KnowledgeBase:
    """从 data/ 目录下的所有 CSV 构建术语知识库。"""

    def __init__(self, data_dir: Path, min_score: float = 0.25, top_k: int = 3):
        self.data_dir = Path(data_dir)
        self.min_score = min_score
        self.top_k = top_k
        self.docs: list[dict] = []
        for csv_file in sorted(self.data_dir.glob("*.csv")):
            self._load(csv_file)

    def _load(self, csv_file: Path) -> None:
        with open(csv_file, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                zh = _pick(row, "中文术语", "中文")
                if not zh:
                    continue
                self.docs.append(
                    {
                        "zh": zh,
                        "en": _pick(row, "英文全称", "英文"),
                        "abbr": _pick(row, "缩写"),
                        "layer": _pick(row, "层级", "分类"),
                        "desc": _pick(row, "定义"),
                        "source": _pick(row, "出处"),
                        "file": csv_file.name,
                    }
                )

    def _score(self, query: str, doc: dict) -> float:
        q = _norm(query)
        if not q:
            return 0.0
        zh = _norm(doc["zh"])

        # 一级：中文术语与问题完全一致
        if zh and zh == q:
            return 1.00
        # 二级：中文术语是问题的一部分，按术语长度加权（避免"声速"抢"声速剖面"的名次）
        if zh and zh in q:
            return 0.60 + 0.40 * len(zh) / len(q)
        # 三级：英文全称 / 缩写
        if doc["abbr"] and _norm(doc["abbr"]) == q:
            return 0.95
        if doc["en"] and _norm(doc["en"]) in q:
            return 0.90
        if doc["abbr"] and _norm(doc["abbr"]) in q:
            return 0.85
        # 四级：字符二元组覆盖率，封顶 0.60，保证弱于任何术语直接命中
        qb = _bigrams(q)
        db = _bigrams(doc["zh"] + doc["en"] + doc["desc"])
        if not qb or not db:
            return 0.0
        return min(len(qb & db) / len(qb), 0.60)

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        limit = top_k or self.top_k
        scored = [(self._score(query, d), d) for d in self.docs]
        scored = [item for item in scored if item[0] >= self.min_score]
        scored.sort(key=lambda item: item[0], reverse=True)
        results = []
        for score, doc in scored[:limit]:
            results.append({**doc, "score": round(score, 3)})
        return results

    def __len__(self) -> int:
        return len(self.docs)
