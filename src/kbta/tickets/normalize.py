"""问题文本归一化，生成去重用的问题键。

一期只做字面归一化：
- 全半角统一（NFKC）、大小写统一；
- 去掉空白、控制字符和句读类标点（问号、句号、逗号、引号、括号等）；
- 保留会改变含义的符号：数字之间的小数点（1.5 万 ≠ 15 万），以及 # % @ & _ 这类
  出现在名称、编号里的字符（C# ≠ C）。数学符号、货币符号等非标点类字符本来就保留。

例如「出差住宿报销标准是多少？」与「出差住宿报销标准是多少 ?」得到同一个键。
语义层面的「同一问题」判定（改写、近义）在三期由工单管家在此基础上接入。
"""

from __future__ import annotations

import unicodedata

_KEEP_PUNCT = frozenset("#%@&_")


def question_key(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    out: list[str] = []
    for i, ch in enumerate(normalized):
        category = unicodedata.category(ch)
        if category.startswith(("Z", "C")):
            continue
        if category.startswith("P") and ch not in _KEEP_PUNCT:
            between_digits = (
                ch == "." and 0 < i < len(normalized) - 1
                and normalized[i - 1].isdigit() and normalized[i + 1].isdigit()
            )
            if not between_digits:
                continue
        out.append(ch)
    return "".join(out)
