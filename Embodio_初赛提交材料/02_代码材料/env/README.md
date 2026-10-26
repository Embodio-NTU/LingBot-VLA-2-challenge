# D16250 fallback 环境安装与构建

默认PrismWAM-Star融合模型使用独立依赖，见 [融合环境安装](../src/fusion/README.md#环境安装)。本页的模型环境仅用于D16250 fallback；仿真环境的构建由两方案共享。

实际评测平台、GPU 型号与数量、系统/驱动、PyTorch、运动规划器及 Dockerfile 状态汇总在 [评测环境披露](../../04_复现与调优说明/evaluation_environment.md)。本页提供原生 Conda 双环境的固定构建步骤；包内上游 Dockerfile 的版本组合不对应本次评测。

以下命令从 `02_代码材料/` 执行，只依赖本提交包及明确列出的公开上游资源。所有安装根、缓存、数据和运行目录放在包外。准备 Linux x86_64、可用的 NVIDIA CUDA/Vulkan 驱动、CUDA toolkit 12.8、GCC/G++ 12、Git、patch、CMake、Ninja、unzip、FFmpeg 及共享库、libGL、libEGL、libvulkan 和字体运行库。Ubuntu 可由管理员提供 `build-essential gcc-12 g++-12 cmake ninja-build git patch unzip ffmpeg libgl1 libegl1 libvulkan1 vulkan-tools fontconfig`；CUDA wheel 不包含 nvcc 或 Vulkan 驱动。

记录中的训练硬件是 8×A100 80GB，global batch 1024；评测可按默认入口在一个有足够显存的 GPU 上顺序执行。不同 GPU、驱动和仿真版本可能导致轨迹差异，不能仅凭种子承诺逐位一致。

## 固定版本与用途

| 组件 | 固定版本 | 用途 |
| --- | --- | --- |
| 模型环境 | Python 3.12.15、Torch 2.8.0+cu128、torchvision 0.23.0、FlashAttention 2.8.3 | 训练、导出、模型服务 |
| 仿真环境 | Python 3.10.22、Torch 2.8.0+cu128、SAPIEN 3.0.0b1、MPLib 0.2.1、Warp 1.12.0 | 官方环境和策略客户端 |
| LingBot | `be969b8fd117fb70550c5d4bf4bc328211b5b1b6` | 包内上游源快照，另应用团队补丁 |
| RoboTwin 评测 | `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f` | 当前评测，使用 `env_cfg/`、`scripts/` |
| XPolicyLab | `fa431ecd893ee706883e64fe5fe1464ec8cd928d` | 上述 RoboTwin 的固定子模块 |
| RoboTwin 离线转换 | `13c3c47ff4312dd62484bcd51be034af55c062d1` | 历史 clean 数据转换，使用 `policy/pi0/`；不是评测版本 |
| cuRobo | `d64c4b005459db10c5dd867d8b30a87d5bda9bdb` | CUDA 规划算子，0.7.8 |
| PyTorch3D | `75ebeeaea0908c5527e7b1e305fbc7681382db47` | CUDA 几何算子，0.7.8 |
| LeRobot | `v0.4.2` | 本地数据读取及转换 |
| utils3d | `3fab839f0be9931dac7c8488eb0e1600c236e183` | MoGe 几何工具，1.3 |

`model-requirements.txt`、`sim-requirements.txt` 根据实际安装记录和运行依赖闭包整理，排除了私有 editable 路径及无关的云端数据生成组件；源码包、Torch 和 FlashAttention 单独安装。它们是固定安装列表，不是一个可交给普通 resolver 的无冲突依赖解。以下构建脚本尚未在全新 GPU 节点完成整套构建验收，应执行本页的导入/算子检查及实际模型闭环烟测后再开始完整评测。

## 模型环境

在已有 Conda 命令可用的 shell 中创建独立环境，示例路径需替换：

```bash
export MODEL_ENV=/absolute/work/envs/model
conda create -y -p "$MODEL_ENV" -c conda-forge python=3.12.15 pip ffmpeg=6.1.2
export CUDA_HOME=/absolute/cuda-12.8
export CC=gcc-12 CXX=g++-12
export MODEL_RUNTIME_LIBS="$MODEL_ENV/lib"
export LD_LIBRARY_PATH="$MODEL_RUNTIME_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

按 `env/flash-attn-wheel.json` 中的官方 release URL 下载 wheel 到包外目录，将 `FLASH_ATTN_WHEEL` 设为其绝对路径。脚本校验文件名、大小、SHA256、Python 3.12 / Torch 2.8 / CUDA 12 / CXX11 ABI TRUE 后安装；不要使用其他 ABI wheel，也不要让 flash-attn 安装过程更换 Torch。

```bash
export FLASH_ATTN_WHEEL=/absolute/downloads/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
bash scripts/install_model.sh
"$MODEL_ENV/bin/python" -B scripts/check_environment.py model --gpu
```

模型源码和 MoGe/lingbot-depth 按包内路径安装；不采用上游安装脚本中已不存在的 `morgbd_clean/3rd/utils3d` 路径。FFmpeg 共享库必须能被 torchcodec 找到，训练可在 `paths.env` 设置 `RUNTIME_LIBS`，评测可设置 `MODEL_RUNTIME_LIBS`。

已知 metadata 冲突包括：LeRobot 0.4.2 声明的 Torch/torchvision/torchcodec、datasets、accelerate 范围与实际训练固定版本不一致；mdm 声明 Torch 2.6；numpydantic 1.9.0、plyfile 1.1.4 声明 NumPy≥2，但实际使用 1.26.4；mlflow 2.22.5 声明 pyarrow<20、mlflow-skinny 声明 packaging<25。MoGe 的 Gradio/pipeline、mdm 的 xformers、LeRobot 的机器人硬件/扩散策略可选组件未安装；OpenCV 使用 headless 包提供 cv2。保留这些已知安装策略是为了匹配实际训练环境，不代表 `pip check` 通过。脚本保存完整 `submission-pip-check.txt`；出现未列出的冲突须先排查，不能将退出码统一忽略后视为验收成功。

## 仿真环境与 CUDA 扩展

```bash
export ROBOTWIN_INSTALL=/absolute/work/robotwin-install
conda create -y -p "$ROBOTWIN_INSTALL/env" -c conda-forge python=3.10.22 pip ffmpeg=6.1.2
export CUDA_HOME=/absolute/cuda-12.8
export CC=gcc-12 CXX=g++-12
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$ROBOTWIN_INSTALL/env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bash scripts/install_sim.sh
"$ROBOTWIN_INSTALL/env/bin/python" -B scripts/check_environment.py sim --gpu
vulkaninfo --summary
```

如 CUDA toolkit 来自 Conda，另将 `CPATH` 指向其 `targets/x86_64-linux/include`，`LIBRARY_PATH` 指向对应 `lib`。脚本从可见 GPU 读取编译架构，`MAX_JOBS` 默认 2；在无 GPU 构建机上需显式设置实际目标的 `TORCH_CUDA_ARCH_LIST`。不要套用旧安装脚本的 Torch 2.4.1 或 cu121 配方。cuRobo、PyTorch3D 都使用 `--no-deps --no-build-isolation` 在当前 Torch/CUDA 下编译。

脚本按固定 RoboTwin 的 `scripts/_install.sh` 应用 SAPIEN UTF-8 读取及 MPLib screw planner 条件调整，固定 XPolicyLab 子模块，不运行会更新到 main 的 `update_xpolicylab.sh`。仿真安装记录包含两个 OpenCV distribution，安装列表保留该记录（实际 cv2 模块以后安装的 headless 包为准），所以导入检查和闭环烟测仍是必要验收。需要数据生成/云端语言服务的依赖不属于本评测链路。

`vulkaninfo` 必须识别 NVIDIA GPU；只有 llvmpipe 不足以运行本评测。使用系统可用 ICD，或显式设置 `ROBOTWIN_VULKAN_ICD=/absolute/path/nvidia_icd.json`。不要复制其他机器的驱动路径。容器运行需要 NVIDIA 的 graphics、compute、utility 能力。

## 仿真资产

只在新建的 RoboTwin 安装中，按包内 `assets/simulation_assets.manifest.json` 固定 revision 和 SHA256 获取官方 `background_texture.zip`、`embodiments.zip`、`objects.zip`；保留原目录结构和下载文件，禁止用训练 clean 数据替代测试资产。该步骤仅准备评测环境，不向训练输入添加数据。

```bash
export SIM_ARCHIVES=/absolute/downloads/robotwin-assets
"$MODEL_ENV/bin/python" -B scripts/download_assets.py --kind sim --output "$SIM_ARCHIVES"
cd "$ROBOTWIN_INSTALL/RoboTwin/assets"
unzip -n "$SIM_ARCHIVES/background_texture.zip"
unzip -n "$SIM_ARCHIVES/embodiments.zip"
unzip -n "$SIM_ARCHIVES/objects.zip"
cd "$ROBOTWIN_INSTALL/RoboTwin"
"$ROBOTWIN_INSTALL/env/bin/python" scripts/update_embodiment_config_path.py
```

重定位安装后仅在自己的安装中重新生成 embodiment 路径配置。需要存在 `env_cfg/task_config/demo_clean.yml`、`demo_randomized.yml`、`assets/embodiments/aloha-agilex/config.yml` 及其 URDF/meshes、对象和背景。运行时 `RTC/sim_env.sh` 设置全部 Python 路径、Vulkan 和隔离缓存；模型环境不导入 SAPIEN，仿真环境不加载 LingBot。

先按主 README 用真实提交权重运行一个任务/setting 的少量闭环烟测，成功后另建输出目录执行完整 10000 回合。CPU 检查、端口检查和扩展导入均不等于完成真实模型评测。
