# 用户指定六回合 RTC / 组合基线录像

8k、clean、k35、H50、flow10；RTC beta10/alpha1/d0。每任务分别运行两种方法各1回合，均使用 shared_seeds_v1 的首个有效 seed，初始场景/hash一致；没有按结果挑选seed或追加重跑。

| task | seed | RTC 成功 / 动作数 | 组合基线成功 / 动作数 |
| --- | ---: | ---: | ---: |
| click_bell | 0 | 1 / 65 | 1 / 68 |
| click_alarmclock | 1 | 1 / 61 | 1 / 60 |
| place_can_basket | 0 | 1 / 225 | 1 / 228 |

6/6 valid，运行异常及逐去噪步非有限计数均0。RTC与组合各11次推理、各110去噪步；RTC的‖λg‖/‖v‖最大值分别 bell0.01510、alarmclock0.00790、basket0.06877。每任务一回合仅作用户视觉检查，不推断成功率或动作质量，不改变此前RTC真实网络门槛未通过的结论。

B1/lyg2024 GPU1–6完成后全部释放；GPU0未处理，B6/B7未使用。episode墙钟合计0.22862 GPUh，不含服务启动/闲置。原始运行：`/var/tmp/chenyuhong/rtc-20261020T050304Z-demo`。全部推理点RGB、逐步数值日志在该目录保留。

完整三视角录像包含初始帧和每高层动作之后一帧，20fps，帧数分别等于动作数+1；全部通过完整解码、帧数与源SHA256核对。网页播放副本仅通过stream-copy remux将原始fragmented MP4的0.1秒起始PTS移到0，逐packet SHA256序列一致；未剪帧、未重编码，原始MP4同时保留。

离线HTML支持并排同步、统一进度、0.25/0.5/1/2倍速、逐帧、头部/左腕/右腕/完整三视角、用户笔记导出。Chrome自动交互检查三任务全部通过：6视频元数据/播放、0.05秒逐帧、视角切换、同步误差<0.2秒，无脚本异常。只检查播放功能，没有代理视觉分类。

本地包：[index.html](../../../Operations/rtc/visual-demo-20261020T050250Z/RTC_Comparison_20261020_1302/index.html)。Windows目标：`C:\Users\CNS2026401561\Desktop\RTC_Comparison_20261020_1302\index.html`；目标从交互用户注册表未展开值解析，核对Windows hostname为CNS202640156122。

主campaign的USER_REVIEW_HOLD保持，不启动全量或新增阶段。用户请求的这6回合作为独立manual_visual记录。

交付已完成：在ROG Windows目标端核对64个文件SHA256全部一致；12个MP4为6段原始录像及对应6段无损播放副本，总包约6.44MB。桌面快捷方式`RTC Comparison 20261020 1302.lnk`直接用Edge打开HTML。交付证据见windows_delivery.json，数值摘要与播放验证在同目录保留。
