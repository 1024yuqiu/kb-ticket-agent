"""评测题集：加载与结构校验（eval/dataset.json）。

题型：
- answerable：有答案题，标注答案要点（key_points：point 给裁判看，any 是规则匹配用的同义写法）与应命中的来源文档；
  control=true 的是「不该转单」对照题（措辞像报障，但答案在文档里，标准结果是正常作答、不建单）。
- out_of_kb：文档外题，标准结果是拒答并自动建单。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kbta.config import PROJECT_ROOT

DATASET_PATH = PROJECT_ROOT / "eval" / "dataset.json"
TYPES = ("answerable", "out_of_kb")
_DOC = re.compile(r"^doc-\d{2}$")


class DatasetError(ValueError):
    """题集结构不对（缺字段、题号重复、要点为空等）。"""


@dataclass(frozen=True)
class KeyPoint:
    point: str
    any: tuple[str, ...]


@dataclass(frozen=True)
class EvalItem:
    id: str
    type: str
    control: bool
    question: str
    expected_docs: tuple[str, ...]
    key_points: tuple[KeyPoint, ...]


@dataclass(frozen=True)
class Dataset:
    name: str
    version: str
    created: str
    method: str
    fiction_note: str
    changelog: tuple[dict[str, Any], ...]
    items: tuple[EvalItem, ...]

    def of_type(self, kind: str) -> list[EvalItem]:
        return [i for i in self.items if i.type == kind]


def _need(obj: dict[str, Any], key: str, kind: type, where: str) -> Any:
    value = obj.get(key)
    if not isinstance(value, kind) or (isinstance(value, str) and not value.strip()):
        raise DatasetError(f"{where}：字段 {key} 缺失或类型不对")
    return value


def parse_dataset(raw: dict[str, Any]) -> Dataset:
    items: list[EvalItem] = []
    seen: set[str] = set()
    for n, obj in enumerate(_need(raw, "items", list, "题集"), start=1):
        where = f"第 {n} 题"
        if not isinstance(obj, dict):
            raise DatasetError(f"{where} 不是对象")
        item_id = _need(obj, "id", str, where)
        where = f"题 {item_id}"
        if item_id in seen:
            raise DatasetError(f"{where}：题号重复")
        seen.add(item_id)
        kind = _need(obj, "type", str, where)
        if kind not in TYPES:
            raise DatasetError(f"{where}：type 只能是 {'/'.join(TYPES)}")
        docs = tuple(obj.get("expected_docs") or ())
        if any(not isinstance(d, str) or not _DOC.match(d) for d in docs):
            raise DatasetError(f"{where}：expected_docs 须写成 doc-01 这样的文档编号")
        points = []
        for kp in obj.get("key_points") or ():
            if not isinstance(kp, dict):
                raise DatasetError(f"{where}：key_points 每项须是对象")
            alts = tuple(a for a in kp.get("any") or () if isinstance(a, str) and a.strip())
            if not alts:
                raise DatasetError(f"{where}：要点「{kp.get('point')}」没有规则匹配写法 any")
            points.append(KeyPoint(_need(kp, "point", str, where), alts))
        if kind == "answerable" and (not docs or not points):
            raise DatasetError(f"{where}：有答案题须标注 expected_docs 与 key_points")
        if kind == "out_of_kb" and (docs or points or obj.get("control")):
            raise DatasetError(f"{where}：文档外题不标来源文档、要点与对照标记")
        items.append(EvalItem(item_id, kind, bool(obj.get("control")), _need(obj, "question", str, where).strip(),
                              docs, tuple(points)))
    return Dataset(
        name=_need(raw, "name", str, "题集"), version=_need(raw, "version", str, "题集"),
        created=_need(raw, "created", str, "题集"), method=_need(raw, "method", str, "题集"),
        fiction_note=_need(raw, "fiction_note", str, "题集"),
        changelog=tuple(raw.get("changelog") or ()), items=tuple(items),
    )


def load_dataset(path: Path = DATASET_PATH) -> Dataset:
    return parse_dataset(json.loads(Path(path).read_text(encoding="utf-8")))
