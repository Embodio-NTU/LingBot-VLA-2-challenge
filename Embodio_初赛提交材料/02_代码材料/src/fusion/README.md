# PrismLingBot 融合与策略微调方案

PrismLingBot 是提交包的**默认方案**，实现标识保持 `prism_fusion`。PrismWAM-Star基础checkpoint来源为Hugging Face `THUSI-Lab/PrismWAM-Star` 的 `robotwin`，固定revision `4bee934a2e0c3b0244afadf0821e990e738d4c78`；团队以此与LingBot10500进行V2融合训练，之后的集成策略统一称为PrismLingBot。独立 LingBot D16250 作为fallback供赛方选择，入口为 `bash eval.sh --variant lingbot_d16250`。融合是否符合指定基座的参赛边界，由赛方判定；如不接受，请采用 D16250 及其配套结果。两套结果、权重和入口不混用。本文中的 V2/V3 是融合端口版本，不是历史图像增强实验的同名版本。

V2/V3主方法、训练环境、独立的历史初始化来源及复现限制见 [fusion500训练披露](../../../04_复现与调优说明/fusion500_training.md)。

## 结构和训练记录

V2为adapter融合阶段：以团队正式微调 LingBot step-10500 的视觉语言 prefix 为输入，经投影接入 PrismWAM-Star 的深度 image port。405步中仅训练adapter的投影和40层gate offsets，prefix及Star基础模块冻结。形成的PrismLingBot统一包含视觉语言prefix、RGB、深度和动作模块；其RGB、深度及动作基础模块继承自Star，动作由集成策略的动作模块输出。

| 阶段 | 初始化 | 训练步数 | 可训练部分 |
| --- | --- | --- | --- |
| V2 adapter融合 `convex_replace_v2` | LingBot10500 + 冻结 Star；本次投影初值来自早期实验，随后继续训练 | 405 updates | 仅adapter：prefix投影、40层gate offsets |
| V3 PrismLingBot策略微调 `segment_residual_v3` | PrismLingBot V2 `checkpoint_00000405`，新建 optimizer/sampler/scheduler | 500 updates | 保留V2参数，新增rank-8分段residual，并训练视觉语言prefix；基础RGB/深度/动作模块冻结 |

**V2/V3 累计 905 updates**。此数不含 LingBot 的10500步或此前初始化实验。V3 是参数继承后新建训练 run，不是恢复 V2 的优化器/采样器。V2→V3 保留投影及全部40个gate offsets，新增 residual 初始函数为 identity。V3 保存 721 个 prefix 张量及46个adapter张量。

两阶段各自的 cosine horizon 均为 **600**，warmup50，停止点分别405、500，不能把 horizon 改成停止点。AdamW：adapter lr1e-4→1e-5、betas(0.9,0.95)、weight decay0.01、clip norm1；V3 prefix lr为adapter的0.1倍，prefix weight decay0。global batch1024；历史V2 microbatch4、8卡时累积32，V3前25步microbatch1、8卡时每卡128批，完整恢复后26–500步microbatch6、每卡21×6+2样本。弹性入口以1024样本划分每次更新，实际卡数变化时保持有效batch。seed分别20261024、20261026。配置见 `../../configs/prism_fusion/`。

## 训练目标与内部策略参考分支

V2 adapter融合与V3 PrismLingBot策略微调均以clean demonstration动作作为主监督。V3同时采用 **PrismLingBot内部冻结策略参考分支的自蒸馏正则**，用于限制微调时已继承动作行为的偏移，并保持深度预测的一致性；这是训练目标的设计目的，不代表已单独验证该项带来的性能收益。

学习分支经过视觉语言prefix及adapter，冻结策略参考分支复用同一模型内的基础RGB/深度/动作模块、绕过adapter/prefix注入，并关闭仅用于训练的深度条件dropout。参考分支在相同带噪输入和时间步上生成动作及深度velocity目标，执行 `no_grad`/`detach`；匹配误差经学习分支反传至adapter，V3还反传至可训练prefix。参考权重沿用上述公开Star基座，不经过V2融合后的prefix→adapter路径。这里的“内部自蒸馏”特指这两条前向路径的一致性约束。

总损失为 `L = L_action(clean) + 0 × L_depth(estimated) + 0.5 × R_depth + w_action(t) × R_action`。`R_depth`、`R_action`按 `flow_loss` 的时间步权重和有效位mask，匹配参考分支的相应velocity。直接估计深度flow损失系数为0，但深度仍参与带噪输入与参考匹配。V2的 `w_action=0.5`；V3在前150步保持0.5，随后按600步周期cosine向0.1衰减，训练停止于500，尚未走到周期末端。

为保持已评测checkpoint及源码校验兼容，代码沿用 `star_reference`、`uses_star_anchor`、`anchor_depth`、`anchor_action` 名称，分别对应上述参考分支、正则开关、深度及动作匹配系数；实现见 `PrismWAMPort/s1_runtime.py` 的 `loss`/`star_reference`。MoGe2→LingBot-Depth的感知预处理用途单独见下节。上述术语及模型集成方式不构成对[规则§2.5](https://tianchi.aliyun.com/forum/post/1081761)的合规认定；公开策略权重和参考输出的使用由赛方判断，如不接受则采用D16250 fallback。

## 数据和输入

仅使用固定revision的2500条官方clean demonstrations；每任务45条训练、5条留出（2250/250），划分入口 `s1_data.split_episodes`，划分seed20261022。动作监督来自release动作，未用randomized示范训练。

训练深度由未增强的clean RGB经冻结MoGe2→LingBot-Depth估计，再使用 `s1_calibration.py` 的 `plane_mode_smallest_v1` 做逐视图尺度校准。此实现使用release相机矩阵及官方标准场景的桌面/墙面几何常数；没有读取仿真GT depth作为训练标签。无法拟合的视图沿用同一相机最近有效帧的尺度，不丢弃或重加权训练episode。原始深度、尺度sidecar与clean源文件均绑定哈希。`assets/prism_fusion/recorded_calibration.json` 保存历史处理摘要。

推理输入：三相机当前RGB、相机内参、14维关节状态、任务指令，以及**当前时刻对齐的仿真GT深度**。RGB历史为[-16,-12,-8,-4,0]，每执行一个原生动作记录一次观测；缺少早期历史时复制第一帧。不读取未来RGB或未来GT深度。H32、执行前24步后重观测、flow10，policy seed为候选seed+chunk index。模型内部可预测未来深度与动作；未来观测不作为推理输入。

## 环境安装

融合模型环境独立于D16250模型环境。已记录的评测环境：Python3.12.15、PyTorch2.10.0+cu128、torchvision0.25.0+cu128、Transformers4.57.3、FlashAttention2.8.3。其余直接依赖见 `../../env/fusion-requirements.txt`。模型服务每卡一实例，使用A10080GB，加载前要求至少72GiB空闲显存；历史完整任务由38个GPU槽位并发完成，提交入口可在一张卡上顺序执行。

```bash
# 从 02_代码材料 执行；新建个人环境，不更新共享环境。
python3.12 -m venv /absolute/envs/fusion
export FUSION_ENV=/absolute/envs/fusion
export CUDA_HOME=/absolute/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
"$FUSION_ENV/bin/python" -m pip install --upgrade pip setuptools wheel packaging ninja
"$FUSION_ENV/bin/python" -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
"$FUSION_ENV/bin/python" -m pip install -r env/fusion-requirements.txt
MAX_JOBS=8 "$FUSION_ENV/bin/python" -m pip install flash-attn==2.8.3 --no-build-isolation
```

运行使用随包PrismWAM源码（revision见 `PrismWAM/source_revision.json`），无需安装其上游默认训练依赖；保持Transformers4.57.3。深度预处理的MoGe/MDM扩展依赖按 `../../env/README.md` 中模型环境构建，其源码已包含于reference；可在该独立环境中设置本节PYTHONPATH运行预处理。GPU训练原记录使用B300；本包未重新进行905步训练或GPU全量评测，不声称不同GPU/内核逐位一致。

仿真环境沿用 `../../env/README.md` 的独立Python3.10环境、CUDA12.8、Vulkan/FFmpeg和cuRobo0.7.8构建方式；构建固定 RoboTwin `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f`，其`_base_task.py`和`put_bottles_dustbin.py`与本轮评测的专家源码哈希一致（入口会验证）。`FUSION_SIM_RUNTIME`下须有`env/`；FFmpeg/动态库可由环境或系统提供，也支持`local/usr/`布局。Vulkan可使用系统ICD、`ROBOTWIN_VULKAN_ICD`显式指定，或`local/vulkan/nvidia_icd.json`。评测平台、系统和驱动见复现报告的环境披露。没有本次实测构建的Dockerfile。

按主环境说明执行`bash scripts/install_sim.sh`并准备资产后，在该**新建的个人安装**中增加原评测使用的兼容目录链接；如`task_config`已经存在则保留原目录并核对内容，不覆盖：

```bash
test -e "$ROBOTWIN_INSTALL/RoboTwin/task_config" || \
  ln -s env_cfg/task_config "$ROBOTWIN_INSTALL/RoboTwin/task_config"
```

## 资产准备与运行目录

1. 下载 `../../assets/prism_fusion.manifest.json` 列出的公开固定版本资产，按其中相对路径放到一个weights根目录。文件大小与SHA256可逐项校验；Star policy、RGB/depth VAE、CLIP、T5、tokenizer均为必需依赖。
2. 准备正式LingBot10500完整DCP；可按主README前四阶段生成。执行下列prefix导出。基座与clean下载入口沿用主包 `../../assets/README.md`，融合release清单单独固定在 `assets/prism_fusion/`。
3. 为训练准备官方clean根目录及包含 `XPolicyLab/utils/process_data.py` 的官方RGB解码源码（**XPolicyLab** revision `fa431ecd893ee706883e64fe5fe1464ec8cd928d`）。上述仿真安装已包含该子模块，可将`--decoder-root`指向其RoboTwin根目录。训练解码revision与仿真revision分别固定。

```bash
"$FUSION_ENV/bin/python" -B src/fusion/PrismWAMPort/extract_prefix.py \
  --checkpoint /absolute/checkpoints/global_step_10500 --output /absolute/exports/prefix10500
export FUSION_RUNTIME=/absolute/work/fusion-runtime
"$FUSION_ENV/bin/python" -B src/fusion/prepare_runtime.py \
  --output "$FUSION_RUNTIME" --weights /absolute/models/fusion-weights \
  --prefix /absolute/exports/prefix10500 --verify-assets \
  --decoder-root /absolute/source/robotwin-decoder --clean-root /absolute/data/official_clean
export PYTHONPATH="$FUSION_RUNTIME/PrismWAMPort:$FUSION_RUNTIME/PrismWAM/src"
export PRISMWAM_WEIGHTS_ROOT="$FUSION_RUNTIME/weights"
```

`prepare_runtime.py`只接受新目录，复制本包源码，链接明确指定的外部资产；无开发仓库或内部机器路径依赖。仅做评测时可以不传decoder/clean根目录。运行目录和输出置于提交包外。

## clean深度缓存

`"$FUSION_ENV/bin/python" -B src/fusion/PrismWAMPort/stage_clean.py --manifest assets/prism_fusion/clean_archives.manifest.json --root /absolute/data/official_clean` 可下载并校验50个官方clean归档；`audit_clean.py`核验每episode及指令。以下原始depth生成需要4或8张显式指定的空闲GPU，launcher核验占用并加锁；全量必须设置 `--limit 0`。

```bash
mkdir -p /absolute/work/gpu-locks
"$FUSION_ENV/bin/python" -B "$FUSION_RUNTIME/PrismWAMPort/launch_depth.py" \
  --root "$FUSION_RUNTIME" --manifest assets/prism_fusion/clean_episodes.manifest.json \
  --out /absolute/data/raw-depth --run /absolute/work/depth-build \
  --lock-root /absolute/work/gpu-locks --gpus GPU-UUID-1 GPU-UUID-2 GPU-UUID-3 GPU-UUID-4 \
  --moge /absolute/models/MoGe-2-vitb-normal/model.pt \
  --mdm /absolute/models/lingbot-depth/model.pt --tokens 1200 --batch 16 --limit 0
"$FUSION_ENV/bin/python" -B src/fusion/finalize_data.py \
  --corpus /absolute/data/official_clean --depth-root /absolute/data/raw-depth \
  --output /absolute/data/calibrated-depth
```

`finalize_data.py`先验证原始缓存，生成尺度sidecar与45/5划分manifest，检查两组哈希、shape与有效尺度，最后写 `completion.json`；失败不伪造完成收据。原始缓存不覆盖。重新生成的manifest含本机路径，其文件哈希不必与历史绝对路径manifest相同。

## V2融合405步 → PrismLingBot V3微调500步入口

完整训练步骤见[训练披露第6节](../../../04_复现与调优说明/fusion500_training.md#6-v2v3训练步骤与显式初始化选择)。
新建V2必须二选一；以下是互斥示例，不应在同一输出目录依次执行：

```bash
# 已设置FUSION_ENV/RUNTIME/MANIFEST/CALIBRATION/OUT/LOCK_ROOT/MAX_SECONDS。
# A：使用原提交的历史投影初值（默认严格历史身份校验）。
export FUSION_V2_INIT=/absolute/initialization/historical-projection.pt
bash train.sh v2 --init historical-projection

# B：随机初始化投影，不改变10500/Star基础资产；不声称与A等效。
# unset FUSION_V2_INIT FUSION_LINEAGE_MODE FUSION_INIT_SOURCE_RUN FUSION_V2_RUN
# bash train.sh v2 --init random
```

本次提交投影weight/bias来自早期实验checkpoint500，在V2、V3均继续训练；早期LoRA/theta未继承。
团队报告早期实现存在bug、整体方案未达到预期；这不是随机等价或零收益的实验结论。
主方法不要求重训该早期实验，必要历史资产身份见[来源附录](../../../04_复现与调优说明/historical_initialization.md)。
直接加载提交checkpoint500推理无需早期训练；历史初始化的收益和必要性尚无受控消融证明。

V3固定从FUSION_V2_RUN的checkpoint_00000405继承投影和gate，新增residual并训练prefix。
新训练的V2有新run ID，连接到V3时unset FUSION_V2_INIT，显式设置FUSION_LINEAGE_MODE=method和
FUSION_INIT_SOURCE_RUN；原始V2资产保留默认historical校验。不能把新run冒充原始评测权重。

恢复同一阶段时使用相同输出加--resume，先unset初始化路径、source run和lineage覆盖项并省略--init。
FUSION_EXECUTION_PLAN仅限V3 --resume；仍需原源码／父checkpoint／验收收据绑定，不能只复制JSON。
默认不重演原始资源变卡或microbatch切换。源码支持随机投影不等于该训练变体已完成GPU验证。

## 评测入口与待补权重

本轮评测使用的格式是训练张量单文件safetensors及同目录 `SINGLE_COMPLETE.json`，仍需上述冻结资产和prefix基础张量。loader核对外层SHA256、内嵌tensor清单、721个prefix及46个adapter张量和关键源码，随后严格加载。本包已提供 `export_checkpoint.py` 与从工具分支精简移植的compact转换工具，写入并复核 `SINGLE_COMPLETE.json`；完整命令、外部冻结bundle前提及历史lineage限制见训练披露第7节。真实权重文件仍须另行提供，CPU合成测试不代表真实大权重已导出。

```bash
export FUSION_CHECKPOINT=/absolute/exports/fusion-v3-step500/model.safetensors
export FUSION_SIM_RUNTIME=/absolute/robotwin-install
export FUSION_SIM_ROOT="$FUSION_SIM_RUNTIME/RoboTwin"
export EVAL_OUTPUT=/absolute/eval/fusion-v3-step500
bash eval.sh
# 可选正式100/单元预算：使用新EVAL_OUTPUT，再设置 EPISODES_PER_CELL=100。
```

默认复现本次10回合/单元预算，50任务×2setting共1000回合，并从归档episodes.csv读取各单元的实际seed集合（不读取成功标签作为选择条件）。这些seed来自原分布式评测，不能替换成顺序0–9后声称重放同一组回合；归档seed若在当前环境变得不可行，入口保留记录并停止。使用`--fresh-seeds`或非10回合预算时，改用从`--seed-start`起的顺序候选seed。

单任务烟测可加 `--tasks adjust_bottle --settings clean` 并设置 `EPISODES_PER_CELL=1`。每次运行要求新输出目录，端口占用或资源缺失会拒绝启动；运行错误保留日志并停止，不作为失败/无效场景吞掉。专家不可行场景单独记录，策略成功/失败均计入有效回合。完整50任务×2setting才写官方字段格式的results.json，summary另记预算；只有target100才标记官方10000预算完成。GPU/内核差异仍可能改变重放结果。

提交归档为clean462/500、randomized346/500、总体808/1000（80.8%），不与D16250的10000回合预算混称同等样本量。归档校验：`python3 ../04_复现与调优说明/evaluation_prism_fusion/verify_results.py`（从代码目录执行）。
