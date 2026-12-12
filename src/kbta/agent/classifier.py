"""工单初步分类器（三期实现）：规则分类，取值固定在 CATEGORIES（一期定下的分类口径）。

做法（不调模型，结果可复现，演示与评测口径稳定）：
1. 关键词规则：问题文本命中某分类的关键词，取命中关键词最多的分类（同数按 CATEGORIES 顺序）；
2. 关键词都没命中时，看检索记录里相似度最高的块来自哪篇文档，按文档 → 分类对照表归类；
3. 仍定不了归「其他」。
拒答转单（source="refusal"）不走第 2 条：拒答说明检索结果与问题不相关，最近文档没有语义依据，
只认关键词，无命中直接归「其他」。
返回里带 rule 说明是按哪条规则定的，写进调用链，方便核对。
"""

from __future__ import annotations

from typing import Any

# 三期起使用的分类集合（与合成文档集题材对应）
CATEGORIES = (
    "考勤请假", "差旅报销", "远程办公", "账号邮箱", "入职开通", "设备领用",
    "会议室", "文件权限", "账号安全", "软件授权", "打印设备", "其他",
)

KEYWORDS: dict[str, tuple[str, ...]] = {
    "考勤请假": ("考勤", "请假", "年假", "病假", "事假", "调休", "加班", "打卡", "迟到"),
    "差旅报销": ("差旅", "出差", "报销", "发票", "住宿", "机票", "火车票", "餐补", "借款"),
    "远程办公": ("vpn", "远程", "居家办公", "网关", "验证器"),
    "账号邮箱": ("邮箱", "邮件", "oa", "企业微信", "通讯录"),
    "入职开通": ("入职", "新员工", "开通", "工号", "门禁卡"),
    "设备领用": ("领用", "归还", "笔记本", "电脑", "显示器", "键盘", "鼠标"),
    "会议室": ("会议室", "投影", "视频会议", "会议终端", "预订", "a 厅", "a厅"),
    "文件权限": ("共享", "文件夹", "权限", "网盘", "命名"),
    "账号安全": ("密码", "钓鱼", "账号被盗", "安全", "病毒", "泄露", "锁定"),
    "软件授权": ("软件", "安装", "授权", "许可", "激活", "license"),
    "打印设备": ("打印", "扫描", "复印", "硒鼓", "墨盒", "卡纸"),
}

# 文档编号 → 分类（corpus/ 实际 12 篇）
DOC_CATEGORY = {
    "doc-01": "考勤请假", "doc-02": "差旅报销", "doc-03": "远程办公", "doc-04": "入职开通",
    "doc-05": "设备领用", "doc-06": "会议室", "doc-07": "文件权限", "doc-08": "账号安全",
    "doc-09": "软件授权", "doc-10": "打印设备", "doc-11": "差旅报销", "doc-12": "其他",
}


def classify(question: str, retrieval_log: list[dict[str, Any]] | None = None, *,
             source: str | None = None) -> dict[str, Any]:
    """返回 {category: 取自 CATEGORIES, rule: 'keyword' | 'top_doc' | 'default', matched: [...]}。

    source="refusal"（拒答转单）时忽略 retrieval_log，不按最近文档归类。
    """
    text = (question or "").casefold()
    best, best_hits = None, []
    for category in CATEGORIES:
        hits = [k for k in KEYWORDS.get(category, ()) if k in text]
        if len(hits) > len(best_hits):
            best, best_hits = category, hits
    if best is not None:
        return {"category": best, "rule": "keyword", "matched": best_hits}
    if source == "refusal":
        return {"category": "其他", "rule": "default", "matched": []}
    ranked = sorted((r for r in retrieval_log or [] if isinstance(r, dict) and "score" in r),
                    key=lambda r: -float(r["score"]))
    if ranked and ranked[0].get("doc_id") in DOC_CATEGORY:
        doc = ranked[0]["doc_id"]
        return {"category": DOC_CATEGORY[doc], "rule": "top_doc", "matched": [doc]}
    return {"category": "其他", "rule": "default", "matched": []}
