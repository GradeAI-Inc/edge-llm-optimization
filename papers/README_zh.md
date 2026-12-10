# papers — 论文阅读清单

> **版本**：v1.1.0 · **最后修改**：2026-12-10 · **语言**：[English](README.md) | 中文

其他团队发表的、和本仓库相关的论文。每篇配一份短笔记，说明它证明了什么、对我们的工作意味着什么。

| 论文 | 来源 | 收录日期 | 方向 | 一句话 | 笔记 |
|---|---|---|---|---|---|
| Scaling Looped Language Models: Regularization and Efficiency in Depth | [arXiv:2612.13385v1](https://arxiv.org/abs/2612.13385) · 小米、上海交大 | 2026-12-10 | [`adaptive-depth/`](../adaptive-depth/) | 在 700B 模型里让 22 层走两遍、只共享专家层，微调后只多 0.74% 参数就追平多 38% 参数的模型 | [EN](notes/2612.13385_looped-lm.md) · [中文](notes/2612.13385_looped-lm_zh.md) |
| DMTP: A Better First Token for Block Drafting via MTP | [arXiv:2611.37561v2](https://arxiv.org/abs/2611.37561) · 阿里巴巴、浙大、华科、中科大 | 2026-12-10 | [`speculative-decoding/`](../speculative-decoding/) | 让模型自带的 MTP 模块出第一个草稿 token、并行草稿器出其余的；接受长度比单用并行草稿器高 11% 到 28% | [EN](notes/2611.37561_dmtp.md) · [中文](notes/2611.37561_dmtp_zh.md) |

## 待读

值得读、但还没写笔记的论文。往这里加一行只需要链接和一句话；笔记可以之后补，谁补都行。写完笔记后把这一行移到上面的表里。

| 论文 | 来源 | 收录日期 | 方向 | 为什么相关 |
|---|---|---|---|---|
| *（暂无）* | | | | |

## 规则

- **先进待读表。** 论文不需要有笔记才能收录。两个语言版本的待读表保持一致。

- **每篇论文一份笔记，中英文各一个文件。** 文件名：`notes/<arxiv_id>_<短名>.md` 和 `notes/<arxiv_id>_<短名>_zh.md`。
- **两个语言版本的版本号和日期必须一致。** 在同一次提交里一起改。改错升修订号，加内容升次版本号，重写升主版本号。
- **本索引和它的英文版 [`README.md`](README.md) 遵守同一条规则。**
- **笔记里的数字均为作者自报**，除非标明是我们的估算或本仓库实测。
- **PDF 不提交。** 大多数 arXiv 论文的许可不允许第三方再分发。本地副本放在 `papers/pdf/`（git 已忽略），命名为 `<arxiv_id>_<短名>.pdf`，文档里链接到原始出处。
