"""文档切分：按 Markdown 标题结构把一篇文档切成带出处元数据的块。

规则：
- 以 `#`/`##`/`###`…标题为界，一个标题下的正文是一个章节；章节路径形如「文档标题 > 二、打印流程」，
  三级标题继续往后接（「… > 三、… > 1. …」）。
- 第一个二级标题之前的正文（文档信息表）单独成块，章节路径记为「文档标题 > 文档信息」。
- 章节正文超过 max_chars 时，按空行分段后贪心合并；单段（列表或表格）仍过长则按行再切，
  表格被切开时每一块都带上表头两行，避免块里只剩没有表头的数据行。
- 切分只依赖标题与长度，不看内容语义，不为任何问题定制。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MAX_CHARS = 600

_FILE_PREFIX = re.compile(r"^(\d+)-")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_META_ROW = re.compile(r"^\|\s*文件编号\s*\|\s*(?P<value>.*?)\s*\|\s*$")
PREAMBLE_SECTION = "文档信息"


@dataclass(frozen=True)
class Chunk:
    doc_id: str         # 如 doc-03
    doc_no: str | None  # 文件编号，如 IT-VPN-2026-003
    doc_title: str
    file_name: str
    chunk_idx: int      # 文档内块序号，从 0 起
    section_path: str   # 如「VPN 与远程办公使用说明 > 三、常见问题」
    text: str           # 原文（Markdown，原样保留）

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}#{self.chunk_idx:02d}"

    @property
    def embed_text(self) -> str:
        """送去向量化的文本：章节路径 + 原文。路径让「问题」更容易对上「章节」语境。"""
        return f"{self.section_path}\n{self.text}"


def doc_id_of(path: Path) -> str:
    match = _FILE_PREFIX.match(path.name)
    if match is None:
        raise ValueError(f"文档文件名须以数字序号开头：{path.name}")
    return f"doc-{int(match.group(1)):02d}"


def _split_table(lines: list[str], max_chars: int) -> list[str]:
    """表格按行切；每块都带表头（前两行：表头 + 分隔行）。"""
    header, rows = lines[:2], lines[2:]
    pieces: list[str] = []
    current: list[str] = []
    size = sum(len(x) + 1 for x in header)
    for row in rows:
        if current and size + len(row) + 1 > max_chars:
            pieces.append("\n".join(header + current))
            current, size = [], sum(len(x) + 1 for x in header)
        current.append(row)
        size += len(row) + 1
    if current:
        pieces.append("\n".join(header + current))
    return pieces


def _split_block(block: str, max_chars: int) -> list[str]:
    """把一个超长段落（列表/表格/长文）切成不超过 max_chars 的若干段；单行再长也不拆。"""
    if len(block) <= max_chars:
        return [block]
    lines = block.split("\n")
    if len(lines) > 2 and lines[0].lstrip().startswith("|") and set(lines[1].replace("|", "").strip()) <= set("-: "):
        return _split_table(lines, max_chars)
    pieces: list[str] = []
    current: list[str] = []
    size = 0
    for line in lines:
        if current and size + len(line) + 1 > max_chars:
            pieces.append("\n".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
    if current:
        pieces.append("\n".join(current))
    return pieces


def _pack(body: str, max_chars: int) -> list[str]:
    """章节正文 → 若干块：按空行分段，贪心合并到不超过 max_chars。"""
    blocks = [b.strip("\n") for b in re.split(r"\n\s*\n", body) if b.strip()]
    pieces: list[str] = []
    for block in blocks:
        pieces.extend(_split_block(block, max_chars))
    packed: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 2 + len(piece) > max_chars:
            packed.append(current)
            current = piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        packed.append(current)
    return packed


def chunk_markdown(
    text: str,
    doc_id: str,
    file_name: str,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[Chunk]:
    """切一篇 Markdown。文档须有一级标题（作为文档名）。"""
    if max_chars < 50:
        raise ValueError("max_chars 太小")
    title: str | None = None
    doc_no: str | None = None
    stack: list[tuple[int, str]] = []  # (标题级别, 标题文字)，不含一级标题
    sections: list[tuple[str, list[str]]] = []  # (章节路径, 正文行)
    current_path = ""
    current_lines: list[str] = []
    in_fence = False

    def flush() -> None:
        if current_lines and any(x.strip() for x in current_lines):
            sections.append((current_path, list(current_lines)))
        current_lines.clear()

    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        heading = None if in_fence else _HEADING.match(line)
        if heading and len(heading.group(1)) == 1 and title is None:
            title = heading.group(2).strip()
            current_path = f"{title} > {PREAMBLE_SECTION}"
            continue
        if heading and title is not None:
            flush()
            level, name = len(heading.group(1)), heading.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, name))
            current_path = " > ".join([title, *(n for _, n in stack)])
            continue
        meta = _META_ROW.match(line)
        if meta and doc_no is None:
            doc_no = meta.group("value") or None
        if title is not None:
            current_lines.append(line)
    flush()
    if title is None:
        raise ValueError(f"文档缺少一级标题：{file_name}")

    chunks: list[Chunk] = []
    for path, lines in sections:
        for piece in _pack("\n".join(lines), max_chars):
            chunks.append(Chunk(
                doc_id=doc_id, doc_no=doc_no, doc_title=title, file_name=file_name,
                chunk_idx=len(chunks), section_path=path, text=piece,
            ))
    return chunks


def chunk_file(path: Path, max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    text = Path(path).read_text(encoding="utf-8-sig")
    return chunk_markdown(text, doc_id_of(Path(path)), Path(path).name, max_chars)
