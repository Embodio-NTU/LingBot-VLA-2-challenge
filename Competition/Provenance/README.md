# 来源和验证

`extraction-manifest.json` 记录本次所有抽取文件的路径、来源、大小与 SHA256（清单自身除外）。`upstream_source_sha256.json` 和 `reference_export.json` 为 reference 原文件副本；`Public/` 为公开 GitHub/Hugging Face API 元数据。

该清单记录首次抽取时的快照。2026-10-20 精简目录后，`Competition/README.md` 和 `Rules/README.md` 更新了 reference 归档位置，本说明也补记了变更；这三份说明的当前哈希不再等于首次快照。官方源码及资产索引未因此改动。

验证范围：358 个源码文件与本地原始 hash、GitHub 固定 commit 的 blob SHA1 一致；23 个基座文件元数据与 HF 固定 revision 一致；50 个 clean ZIP 的大小与 LFS SHA256 与 HF 固定 revision 一致。没有下载或加载模型，没有重新下载训练数据。

规则解读原文的字段、来源与时间，以及本地摘要的哈希在 `../Rules/simulation-rules.source.json`。用户提供的赛题文本经过整理另存，并标明来源；报名后下载的官方模板 ZIP 仍缺失。

原 reference 的全部 708 个非 Git 文件在抽取前后逐一 SHA256 验证无变化，Git 工作树保持干净。本次未提交、推送或执行训练/评测。
