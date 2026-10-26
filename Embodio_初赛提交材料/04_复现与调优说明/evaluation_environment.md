# 评测环境披露

团队：Embodio（team_id `1385359`）。默认融合方案的环境披露见 [融合复现报告](prism_fusion_report.md#评测环境披露)；下表仅对应 **D16250 fallback**（`depth_d_16250`）。

| 项目 | 基本信息 |
| --- | --- |
| 评测平台 | BlockElite 云 GPU 平台，原生 Linux + Conda 双环境 |
| GPU 型号与数量 | A100-SXM4-80GB × 13（两个节点） |
| GPU 使用方式 | 上述数量为 D 组本次评测按节点和 GPU 索引去重后的分配数量；单模型推理及fallback入口 `eval.sh --variant lingbot_d16250` 均使用 1 张 GPU |
| 操作系统 | Ubuntu 22.04.4 LTS，x86_64 |
| NVIDIA 驱动 | 570.158.01 |
| CUDA / PyTorch | CUDA 12.8，PyTorch 2.8.0+cu128 |
| Python | 模型服务 3.12.15；仿真客户端 3.10.22 |
| 仿真 / 运动规划器 | RoboTwin 2.0、SAPIEN 3.0.0b1；cuRobo 0.7.8（机器人配置 `planner: curobo`），另安装 MPLib 0.2.1 依赖 |
| 推理设置 | 单一权重，BF16，FlashAttention 2.8.3；H=50、k=35、flow steps=10、combined 模式；关闭 torch.compile |

系统、驱动和软件版本于 2026-10-26 核对。完整依赖及安装步骤见 [环境安装与构建](../02_代码材料/env/README.md)，评测运行方式见 [代码 README](../02_代码材料/README.md)。

本次评测没有对应的 Dockerfile，使用原生 Conda 环境。包内已提交的 [上游 Dockerfile](../02_代码材料/src/lingbot-vla-v2/docker/Dockerfile) 是上游参考配方，其 PyTorch 2.5.1 环境与本次实际评测不同。
