"""仓库卫生：不进内部链接、真实桶名与集群设置（仓库内容公开，见 SECURITY.md）、不进人名与内部过程用语，工具脚本都有说明。

规则照 janus 的同名测试，另加 talos 自己的几条（kube context、服务账号邮箱）。

模式按片段拼起来写，免得本文件自己命中。
"""

import ast
import re
import subprocess

from helpers import ROOT  # noqa: E402  仓库根

TEXT_SUFFIXES = {".md", ".py", ".sh", ".yaml", ".yml", ".toml", ".txt", ".json", ".jsonl", ".html", ".cfg", ""}

INTERNAL = [
    re.compile(r"(?<![\w.-])" + "go" + r"/[A-Za-z0-9_-]"),  # 内部短链
    re.compile("google" + "plex", re.I),
    re.compile(r"\b" + "corp" + r"\.google\b", re.I),
]
# 集群特有的设置（队列、预留、归属注解、集群与节点池名、kube context、kubeconfig、服务账号）只放在仓库外的站点配置里（TALOS_SITE）
SITE_SPECIFIC = [
    re.compile("kueue" + r"\.x-k8s\.io/"),
    re.compile("ownership" + r"\.tpu\."),
    re.compile("reservation" + "-name"),
    re.compile(r"\b" + "gke" + r"_[\w-]+_[\w-]+_[\w-]+"),  # kube context 全名 gke_<项目>_<区域>_<集群>
    re.compile(r"[\w.-]+@[\w-]+\." + "iam" + r"\.gserviceaccount\.com"),  # 服务账号
    re.compile(r"[\w.-]+@" + "goo" + r"gle\.com"),  # 个人邮箱（归属注解里常带）
    re.compile("共享" + r"(集群|容量| ?v5p| ?v7x)"),
]
# 公开的文字不写个人标识与内部过程用语：谁拍的板写「项目负责人」或直接写规则；不提 AI 助手；
# 跨仓库引用 issue 写全仓库名，不用内部简写。AGENTS.md 不查。
PROCESS = [
    re.compile(r"\b" + "Chr" + r"is\b"),
    re.compile(r"\b[Aa]" + "gent" + r"s?\b"),
    re.compile(r"\b" + "PM" + r"#\d"),
]
PROCESS_SKIP = {"AGENTS.md", "LICENSE", "NOTICE"}
# 本机绝对路径会带出用户名，一律写成仓库相对路径或 ~、$HOME
LOCAL_ABS_PATH = re.compile(r"(?<![\w.])/(" + "ho" + "me" + "|" + "Us" + "ers" + r")/[A-Za-z_][\w.-]*/")
# 桶名只许写占位：gs://<桶>/…、gs://…、gs://$VAR、gs://{…}。紧跟字母数字就是写了真名。
REAL_BUCKET = re.compile("gs" + r"://[A-Za-z0-9]")
# 合并冲突标记：解冲突漏掉一块时，make check 别的检查都不报，读者会直接看到两版原文
CONFLICT_MARKER = re.compile(r"^(" + "<" * 7 + "|" + ">" * 7 + r")( |$)|^" + "=" * 7 + "$")


def tracked_text_files():
    # 已跟踪的加上还没 add、也没被忽略的新文件：新结果文件常常在 add 之前跑检查，只看已跟踪的会漏掉
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True
    )
    if out.returncode != 0:  # 不在 git 工作区里（例如解压的源码包）：退回遍历
        files = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]
    else:
        files = out.stdout.splitlines()
    for rel in files:
        p = ROOT / rel
        if p.suffix in TEXT_SUFFIXES and p.is_file() and p.stat().st_size < 5_000_000:
            yield rel, p


def scan(patterns):
    bad = []
    for rel, p in tracked_text_files():
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            for pat in patterns:
                if pat.search(line):
                    bad.append(f"{rel}:{n}: {line.strip()[:120]}")
    return bad


def test_no_internal_links():
    bad = scan(INTERNAL)
    assert not bad, "仓库里不能有内部链接：\n" + "\n".join(bad)


def test_no_real_bucket_names():
    bad = scan([REAL_BUCKET])
    assert not bad, "桶名写成占位 gs://<桶>/…：\n" + "\n".join(bad)


def test_no_site_specific_submission_settings():
    bad = scan(SITE_SPECIFIC)
    assert not bad, "集群特有的设置放在仓库外的站点配置里（TALOS_SITE），不进仓库：\n" + "\n".join(bad)


def test_no_personal_names_or_process_chatter():
    bad = [b for b in scan(PROCESS) if b.split(":", 1)[0] not in PROCESS_SKIP]
    assert not bad, (
        "公开的文字里不写人名、不提 AI 助手、issue 不用内部简写（改成「项目负责人」、直接写规则、写全仓库名）：\n"
        + "\n".join(bad)
    )


def test_no_local_absolute_paths():
    bad = scan([LOCAL_ABS_PATH])
    assert not bad, "不写本机绝对路径（会带出用户名），改成仓库相对路径：\n" + "\n".join(bad)


def test_no_merge_conflict_markers():
    bad = scan([CONFLICT_MARKER])
    assert not bad, "解冲突漏了，文件里还留着冲突标记：\n" + "\n".join(bad)


def test_patterns_catch_examples():
    """工具先自证：故意写的反例都要被抓到，占位写法不被误报。"""
    assert any(p.search("见 " + "go" + "/foo") for p in INTERNAL)
    assert not any(p.search("algo/foo、cargo/x") for p in INTERNAL)
    assert all(any(p.search(x) for p in PROCESS) for x in ("Chr" + "is 定", "根因调查 a" + "gent", "P" + "M#61"))
    assert not any(p.search(x) for p in PROCESS for x in ("见 AGENTS.md", "Christmas", "pm-check", "issue#61"))
    assert LOCAL_ABS_PATH.search("/" + "home/someone/work/x.yaml")
    assert LOCAL_ABS_PATH.search('"path": "/' + 'Users/someone/x"')
    assert not LOCAL_ABS_PATH.search("models/x/x.yaml、~/work/x、$HOME/x")
    assert REAL_BUCKET.search("gs" + "://my-bucket/x")
    assert any(p.search("kueue" + ".x-k8s.io/queue-name: q") for p in SITE_SPECIFIC)
    assert any(p.search("在共享" + " v5p 上跑") for p in SITE_SPECIFIC)
    assert not any(p.search("共享专家、Kueue、JobSet、gke-nodepool") for p in SITE_SPECIFIC)
    assert any(p.search("--context " + "gke" + "_proj_us-x1_cl") for p in SITE_SPECIFIC)
    assert any(p.search("a@" + "goo" + "gle.com") for p in SITE_SPECIFIC)
    assert not any(p.search("cloud.google.com/gke-tpu-topology: 4x4x4、tpu7x-128") for p in SITE_SPECIFIC)
    for ok in ("gs" + "://<桶>/a", "gs" + "://…/a", "gs" + "://$BUCKET/a", "gs" + "://{a,b}"):
        assert not REAL_BUCKET.search(ok), ok


def test_every_tool_has_docstring():
    """每个 Python 工具开头写它做什么、怎么用；每个 shell 工具第 2 行起是注释说明。"""
    missing = [
        p.relative_to(ROOT).as_posix()
        for p in sorted((ROOT / "tools").rglob("*.py"))
        if p.stat().st_size and not ast.get_docstring(ast.parse(p.read_text(encoding="utf-8")))
    ]
    missing += [
        p.relative_to(ROOT).as_posix()
        for p in sorted((ROOT / "tools").rglob("*.sh"))
        if not p.read_text(encoding="utf-8").splitlines()[1].startswith("#")
    ]
    assert not missing, "这些工具缺开头的说明（写它做什么、怎么用）：\n" + "\n".join(missing)
