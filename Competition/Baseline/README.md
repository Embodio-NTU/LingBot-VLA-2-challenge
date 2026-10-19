# 指定 baseline checkpoint

赛事指定训练起点：**robbyant/lingbot-vla-v2-6b**。

- [Hugging Face](https://huggingface.co/robbyant/lingbot-vla-v2-6b/tree/main)
- [ModelScope](https://modelscope.cn/models/Robbyant/lingbot-vla-v2-6b)
- [模型介绍](https://technology.robbyant.com/lingbot-vla-v2)

[model.manifest.json](model.manifest.json) 从 reference 资产清单拆出，固定 HF revision `11c703bf6a5c1f45b3b69168482da11fdbba53d7`。23 个文件包括 6 个 safetensors 分片、索引、tokenizer/config、LingBot-Depth 和 DINO-Video 资源；清单总量 28,239,981,618 bytes。**这里只保存清单，没有权重文件。**

文件大小、Git blobId、LFS SHA256 已与该 revision 的公开 HF API 对照。历史 ModelScope mirror URL/revision 逐文件保留，未重新下载验证镜像，不能把 HF revision 当作 ModelScope revision。

`lingbot-vla-v2-6b-robotwin` 是另一套后训练权重，上游 eval 示例会引用它；不属于本目录指定训练起点。

## 上游训练辅助资源

[auxiliary.manifest.json](auxiliary.manifest.json) 保存 reference 已记录的 Qwen/MoGe 资源：

| 资源 | 固定版本 | 清单范围 |
| --- | --- | --- |
| Qwen/Qwen3-VL-4B-Instruct | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | 9 个 tokenizer/config 文件，不含完整 Qwen 权重 |
| Ruicheng/moge-2-vitb-normal | `ca5f0e07ff01d3e5a364c1d954ed12ee1814b368` | 3 个文件，含模型条目 |

这是已记录的依赖索引，不是所有训练方式都完备的离线安装包。LingBot-Depth/DINO-Video 条目已在 baseline 清单内。依赖使用方式见[上游训练配置](../Code/lingbot-vla-v2/configs/vla/Training_Config.md)，本次未安装依赖或加载模型。
