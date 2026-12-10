"""Markdown 里的 HTML 块在 GitHub 上能正常渲染。

- `</details>`、`</div>`、`</table>` 这类 HTML 块要遇到空行才结束：后面紧跟的一行会被当成原始 HTML，列表、加粗、链接都不渲染。
- `<summary>` 里的 Markdown 链接、行内代码、加粗都不渲染，会原样显示。
"""

import re
import subprocess

from helpers import ROOT  # noqa: E402  仓库根

SUMMARY_LINK = re.compile(r"<summary>[^<]*(\]\(|`|\*\*)")  # 链接、行内代码、加粗在 summary 里都不渲染
BLOCK_END = re.compile(r"^</(details|div|table|p|blockquote)>$")


def md_lines():
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.md"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    files = (
        out.stdout.splitlines() if out.returncode == 0 else [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*.md")]
    )
    for rel in files:
        p = ROOT / rel
        if p.is_file():
            yield rel, p.read_text(encoding="utf-8").splitlines()


def test_html_block_end_followed_by_blank_line():
    bad = []
    for rel, lines in md_lines():
        for n, line in enumerate(lines[:-1], 1):
            if BLOCK_END.match(line.strip()) and lines[n].strip():
                bad.append(f"{rel}:{n + 1}: {lines[n].strip()[:80]}")
    assert not bad, "HTML 块结束标签后面要空一行，否则下一行在 GitHub 上显示成原始文本：\n" + "\n".join(bad)


def test_no_markdown_link_in_summary():
    bad = [f"{rel}:{n}" for rel, lines in md_lines() for n, line in enumerate(lines, 1) if SUMMARY_LINK.search(line)]
    assert not bad, "`<summary>` 里不放 Markdown 链接、反引号、加粗（不渲染），挪到折叠正文第一行：\n" + "\n".join(bad)


def test_indented_details_content_not_less_indented():
    """缩进的 <details>（挂在列表项下面）里，列表行的缩进不能比 <details> 本身少，否则那几行会跳出折叠，折叠变空。"""
    bad = []
    for rel, lines in md_lines():
        open_at = None
        for n, line in enumerate(lines, 1):
            stripped = line.lstrip(" ")
            indent = len(line) - len(stripped)
            if stripped.startswith("<details>") and indent > 0:
                open_at = indent
                continue
            if open_at is not None:
                if stripped.startswith("</details>"):
                    open_at = None
                elif re.match(r"[-*] |\d+\. ", stripped) and indent < open_at:
                    bad.append(f"{rel}:{n}: 缩进 {indent} < <details> 的 {open_at}")
    assert not bad, "缩进的折叠里列表行缩进不够，会跳出折叠：\n" + "\n".join(bad)
