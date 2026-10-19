# 规则与提交要求

| 文件 | 来源与用途 |
| --- | --- |
| [competition-guide.md](competition-guide.md) | 用户在本会话提供的官方赛题信息，经分节整理；并非独立抓取的网页逐字存档 |
| [simulation-rules.md](simulation-rules.md) | 依据天池公开解读帖正文整理的摘要，完整规则见官方链接 |
| [simulation-rules.source.json](simulation-rules.source.json) | 帖子地址、发布时间、修改时间、内容哈希 |
| [submission.md](submission.md) | 根据用户提供内容整理的提交目录与材料要求；不是官方 ZIP 模板 |

赛题：[天池 532514](https://tianchi.aliyun.com/competition/entrance/532514)；解读：[初赛仿真必做任务赛题规则解读](https://tianchi.aliyun.com/forum/post/1081761)。赛题网页公开 HTTP 响应仅取得动态页面外壳，其正文以用户提供文本为依据；解读帖正文已独立取到并核对，仓库保存摘要与来源元数据。

## 阅读边界

原 reference 的 `COMPETITION_RULES.md` 混有历史规则摘要、内部工作约定、云算力建议和增强实验授权，已随原仓库转存至 `Operations/_archive/references-20261020/`（仅本地历史备份，Git 忽略）。正式规则入口使用这里的来源记录。

当前解读正文 §2.1.1–2.1.3 明确区分像素退化与场景内容合成：允许色彩扰动、噪声、模糊、小范围裁剪/平移/缩放、Cutout/Random Erasing、JPEG 伪影；禁止背景纹理替换、物体 CutMix/Copy-Paste、插入/删除/替换物体等。此前团队授权实验不等于赛事允许，已有 V2/V3/V2b 不因本次归档获得合规认定。

原帖存在旧章节交叉引用、§3.4 表格不完整，以及总则 BC-only 与后文有条件允许 offline RL 等表述张力；摘要标注这些未决问题，具体方案应依据主办方澄清，不能用旧汇编消除矛盾。

用户提供的提交模板位于报名后可下载的【必读_模板和目录要求】ZIP。本工作区尚未取得该 ZIP；不臆造 `results.json` schema，也不把本地说明当作官方模板。
