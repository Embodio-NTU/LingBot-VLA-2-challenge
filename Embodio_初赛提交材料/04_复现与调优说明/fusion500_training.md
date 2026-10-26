# Fusion500：V2融合与V3联合训练披露

本文仅披露融合模型的训练，不使用其他模型的环境或结果替代本模型的证据。
本修正基于提交分支 `f1bbabd93652bd1aadee6aec7d9788866584ab9e`。
单文件导出工具及必要辅助函数来源为
`feature/single-compact-safetensors-20261025` 的 `bd0e958ada317987202635174143563592517a3d`；
只移植必需代码，不合入该分支历史、旧评测套件或早期训练框架。
以下 `C` 为 `../02_代码材料`，`F=C/src/fusion`，`P=F/PrismWAMPort`。

## 1. 主方法与初始化来源

主方法为V2融合训练和V3联合训练；团队10500与官方Star是提供的基础资产。
Star固定为HF `THUSI-Lab/PrismWAM-Star` 的robotwin，revision `4bee934a2e0c3b0244afadf0821e990e738d4c78`。
加载提交checkpoint500进行推理无需重训早期实验。

本次提交的V2投影weight/bias初始化自一个早期实验checkpoint500，并在V2、V3中继续优化；
该实验特有的LoRA分支和theta门控没有继承。团队报告早期实现存在bug、整体方案未达到预期，
这不是对投影与随机值等价的量化证明。没有受控消融证明该初始化相对随机初始化的收益或必要性。
该投影是本次权重的历史来源，不是V2/V3的必需算法阶段或已验证贡献。

```text
团队10500 prefix + 官方Star + 固定clean数据
  → V2融合405步（显式选择历史投影或随机投影，投影继续训练）
  → V3联合训练500步（继承V2投影和gate，继续训练投影并解冻指定prefix）
```

原始提交采用历史投影。选择随机投影得到的是新的训练变体，不能冒充提交权重的原轨迹或既有评测结果。
复建原始参数来源需相同投影初值；有已校验投影资产即可，不必重新训练其来源实验。
原始run与必要资产哈希见[历史初始化记录](historical_initialization.md)；本包不提供早期训练重建入口。
10500自身的训练配方不在本节重建范围；其完整DCP和来源身份仍是前置资产。

## 2. 模型、参数及训练目标

明确比较基线：官方LingBot-VLA 2.0源码 `be969b8fd117fb70550c5d4bf4bc328211b5b1b6`，
公开PrismWAM源码 `db87a67bc0e23c2572224078fdb67daab4a58f3d` 及上述Star robotwin权重。
本方法没有声称重现Star未公开的原始训练配方。

从10500保留视觉语言prefix、任务查询及相关投影，移除原动作expert，动作由Star动作模块产生。
冻结Star RGB/depth/action主干、T5、CLIP与VAE。新增融合端口接入深度分支image cross-attention，
因此不是单纯给未修改的LingBot动作头增加辅助深度损失。

| 配置 | V2端口训练 | V3联合训练 |
| --- | --- | --- |
| 拓扑 | `convex_replace_v2` | `segment_residual_v3` |
| 可训练部分 | 投影、40个gate | V2全部参数、四段rank8 residual、指定prefix参数 |
| 参数量 | 42张量／3,278,120参数 | adapter46张量／3,370,280；prefix721张量／4,466,656,768；合计4,470,027,048 |
| prefix | 冻结 | 726个保留张量中721个训练，input_perturbation的5个保留张量冻结；保持eval模式但开启梯度 |
| seed | 20261024 | 20261026 |
| 取用checkpoint | 405 | 500 |
| 学习率horizon／warmup | 600／50 | 600／50 |
| adapter峰值／下限LR | 1e-4／1e-5 | 1e-4／1e-5 |
| depth/action flow系数 | 0／1 | 0／1 |
| depth/action anchor系数 | 0.5／0.5 | 0.5／动作前150步0.5，随后按600步horizon余段cosine降至0.1 |

V2对VLM输入进行RMS尺度匹配，与CLIP经过同一冻结K/V；基础混合比例150步从0升至0.9，
每层偏移为 `0.1*tanh(gate)`。V3从基础比例0.9开始，保留全部偏移。
V3四段为图像、语言、当前深度查询、未来深度查询；scale/shift/up零初始化，down随机初始化，
故初始函数为identity，不能表述为全部新增参数为零。

V2和V3各自新建optimizer/sampler/LR进度；FP32继承直接写入optimizer masters，避免BF16往返精度损失。
原始V3内部step25恢复则保留完整训练状态，不重新初始化。
Anchor为同一带噪输入及同一时间步下冻结Star预测的velocity MSE；参考分支不使用新增深度dropout。
每项误差采用有效mask及Star scheduler的training_weight。深度与动作共享基础时间随机变量，
再经各自scheduler映射。深度flow系数为零不等于不使用深度分支、深度latent或深度anchor。

实现依据：`P/prefix.py:126-191`、`P/adapter.py:45-150,352-368`、
`P/s1_regraft.py:77-121`、`P/s1_split.py:49-59`、`P/s1_runtime.py:90-160`、
`P/s1_logic.py:197-229,288-300`。本修正不改变这些已绑定哈希的模型算术。

## 3. 数据、窗口和预处理

仅使用官方clean release `3dc3b798668feb99ac61cc9086d84cbcc3d79186`：
50任务×50条，固定每任务45训练／5留出，即2250／250，划分seed20261022。
历史manifest SHA256为 `965b7f42128870353f757b11ee63a2b2446a970b6ecfad8be93ef78e056d3b6a`；
新机器manifest含不同路径，文件哈希可能不同，但样本身份、划分、缓存内容和规则须保持一致。
按训练窗口打乱采样，无任务加权；读取原release第一条seen指令。

窗口使用14维当前关节状态、未来32步关节动作；RGB历史为t-16、t-12、t-8、t-4、t，
深度为t至t+32间隔4步。越界复制边界帧并以mask排除伪监督；深度VAE时间组只在组成帧全部有效时监督，
不同于上游任一有效策略。动作使用Star action statistics归一化。
Star输入将256×320头部图和两个128×160腕部图拼为384×320；prefix使用当前三相机及原有输入变换。

深度来自未增强RGB经冻结MoGe2→LingBot-Depth，XPolicyLab解码源码固定
`fa431ecd893ee706883e64fe5fe1464ec8cd928d`，不额外交换颜色通道。
生产缓存使用1200 tokens、batch16，FP32参数，MoGe FP16／MDM BF16 autocast，原始米制深度FP16存储。
模型逐文件哈希和解码规则见 `P/launch_depth.py:18-25`，不是helper的256-token默认值。
随后以 `plane_mode_smallest_v1` 使用release相机内外参及标准桌面／墙面几何逐视图校准，
没有读取仿真GT depth作为训练标签。无拟合视图用同相机整个episode最近有效帧回退，允许参考时间上较晚的帧。
历史552,287帧、1,656,861视图、1,294回退视图；未统计其中引用未来帧的数量。
深度clip到0–1.5米再映射[-1,1]，原始深度、尺度sidecar与源数据均绑定哈希。

RGB用V6 photometric增强，关闭几何变换；VLM和CLIP看到相同增强后的当前图像。
当前深度条件有尺度、平滑／锐化、噪声和孔洞扰动，目标深度不作该扰动。
深度CLIP、文本、RGB连接dropout上限0.5、0.2、0.3，style概率上限0.5；
V2/V3用150步升至上限，photometric概率1。
依据：`P/s1_data.py:22-75,148-183`、`P/s1_logic.py:32-55`、
`P/build_s1_manifest.py:22`、`P/calibrate_depth_sidecars.py:32-45`。

## 4. 优化、实际执行和恢复

AdamW betas=(0.9,0.95)，adapter decay0.01、clip1；V3 prefix LR为adapter的0.1倍、decay0，
prefix与adapter分别clip1。主干BF16前向、FP32 master/累积梯度/Adam状态；自定义FP32 all-reduce。
各rank保留完整训练状态；磁盘分片不是FSDP。全局每update恰好1024真实样本，不补虚样本。

| 有效轨迹 | 实际卡数与分组 | 恢复说明 |
| --- | --- | --- |
| V2 1–405 | 8卡，microbatch4，每卡32批 | 新optimizer/sampler |
| V3 1–25 | 8卡，microbatch1，每卡128批 | 新optimizer/sampler |
| V3 26–500 | 8卡，microbatch6，每卡21×6+2 | 完整恢复checkpoint25，验收后更改执行实现 |

V3第500次更新使用零基update499，adapter LR约1.71689240745e-5、prefix约1.71689240745e-6，
动作anchor系数约0.1469911853；停止点不得替换600步horizon。
主方法V2/V3共405+500次更新，各阶段optimizer独立，不能表述为同一优化器连续训练905步。
checkpoint须保留model、optimizer、runtime、sampler与各rank RNG；推理导出不能恢复训练。

提交的默认新训练不模拟资源抢占导致的变卡，也不自动生成原step25执行收据。
`FUSION_EXECUTION_PLAN`仅在V3 `--resume`时转发；其原源码、run/base/policy、父checkpoint和验收收据
必须满足 `P/s1_execution.py:21-78` 的绑定条件，不能用修改run ID或复制一个JSON规避验证。
默认全程microbatch1属于方法复现，不等于原数值轨迹。

## 5. 训练环境披露

V2/V3训练平台为单机8卡B300。
现存训练环境检查记录：Python3.10.21、PyTorch2.9.1+cu130、torchvision0.24.1+cu130、
Transformers4.57.3、NumPy2.2.6、safetensors0.6.2、FlashAttention2.8.3.post2、
Accelerate1.14.0、einops0.8.1、h5py3.13.0、Pillow11.3.0。
FlashAttention来自额外PYTHONPATH依赖目录；Star名为flash_attention的函数实际调用torch SDPA。
检查时GPU为NVIDIA B300 SXM6 AC，单卡报告275040MiB，驱动595.91.07，
Ubuntu24.04.5、内核7.0.0-38。V3记录峰值约141.8GiB（mb1）与230.39GiB（mb6）。
没有训练启动时的不可变完整pip/系统锁文件，不能证明环境此后完全未变；不把其他用途的安装示例当作历史训练环境。
这些版本是披露记录，不是未经验证的安装lock；未在新环境重跑全模型加载或训练。

## 6. V2/V3训练步骤与显式初始化选择

从C执行，先按 `F/README.md` 准备独立环境、公开资产、正确10500、runtime及校准manifest。
`prepare_runtime.py`使用路径无关的726张量源／运行时摘要校验10500身份。
主入口只接受v2/v3，不会自动执行早期实验。新建V2必须指定初始化方式，未指定或参数冲突直接拒绝。
“随机”仅指新融合投影，不是随机初始化10500或Star。随机投影使用当前配置seed和nn.Linear默认初始化；
其方法/性能未经GPU实验验证，不声称与原始warm-start等价。

```bash
# 共同变量：FUSION_ENV FUSION_RUNTIME FUSION_MANIFEST FUSION_CALIBRATION
# FUSION_LOCK_ROOT FUSION_MAX_SECONDS；所有输出使用新的外部目录。
export FUSION_OUT=/absolute/runs/v2

# 选择A：原提交使用的历史投影，需另行提供核验资产。
export FUSION_V2_INIT=/absolute/initialization/historical-projection.pt
bash train.sh v2 --init historical-projection

# 或选择B：随机投影；与A互斥，使用不同的新输出目录。
# unset FUSION_V2_INIT FUSION_LINEAGE_MODE FUSION_INIT_SOURCE_RUN FUSION_V2_RUN
# export FUSION_OUT=/absolute/runs/v2-random
# bash train.sh v2 --init random

# 连接新训练的V2到V3，显式承认它是新的run。
export FUSION_V2_RUN="$FUSION_OUT"
unset FUSION_V2_INIT
export FUSION_LINEAGE_MODE=method
export FUSION_INIT_SOURCE_RUN=$("$FUSION_ENV/bin/python" -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["run_id"])' "$FUSION_V2_RUN/base.json")
export FUSION_OUT=/absolute/runs/v3
bash train.sh v3
```

选择A固定执行原始投影文件SHA256及historical来源校验，不接受新来源run或method模式覆盖。
若仅复现V3，可直接提供真实历史V2 step405完整run，保留默认historical模式。
选择B不传--init-from，也不接受投影路径、来源run或lineage覆盖项；不存在静默fallback。

阶段内部恢复使用同一FUSION_OUT和 `bash train.sh v2 --resume` 或 `v3 --resume`。
先unset FUSION_V2_INIT、FUSION_V2_RUN、FUSION_INIT_SOURCE_RUN、FUSION_LINEAGE_MODE，并省略--init，
恢复只采用checkpoint已记录状态，不选择新的初始化。V3可额外传FUSION_EXECUTION_PLAN，仍受原始绑定校验。
V2/V3停止405／500而周期均600；默认新训练不重演原step25切换，也不保证原始数值轨迹。

## 7. 训练产物到默认加载器

本包提供本地模型分片staging、compact导出及FP32单文件工具，不含网络上传与旧评测工具。
原始checkpoint500的已验证transport路径为：

```text
完整V3 checkpoint → s1_v3_transport.stage → model-only shards
  + run共享base + 历史冻结基础bundle → segment_checkpoint --precision masters
  → export_checkpoint.py → model.safetensors + SINGLE_COMPLETE.json → 提交加载器
```

`s1_export_snapshot.py`的`.pt`目录不是单文件compact输入，不能重命名为safetensors。
完整恢复状态、model-only transport、compact推理权重三者用途不同。
**历史严格导出还需要外部共享run_base与冻结基础bundle**，其中冻结bundle manifest SHA256为
`e7341433e5803024862260a52f072d3ab6af6b0e142bb712ac1bbc9f118b2ea3`；它不是公开权重目录的别名，Git未包含这些资产。
`segment_checkpoint`保留原有严格历史lineage校验；新重训run不能假借历史收据通过它。
重训产物的通用compact组装仍需另行实现／验证，当前不宣称这一限制已经消除。

```bash
export PYTHONPATH="$FUSION_RUNTIME/PrismWAMPort:$FUSION_RUNTIME/PrismWAMPort/evaluation:$FUSION_RUNTIME/PrismWAM/src"
"$FUSION_ENV/bin/python" -B "$FUSION_RUNTIME/PrismWAMPort/s1_v3_transport.py" stage \
  --run "$ORIGINAL_V3_RUN" --checkpoint "$ORIGINAL_V3_RUN/checkpoint_00000500" --out "$MODEL_SHARDS"
"$FUSION_ENV/bin/python" -B "$FUSION_RUNTIME/PrismWAMPort/evaluation/segment_checkpoint.py" \
  --shared-base "$SHARED_RUN_BASE" --package "$MODEL_SHARDS" --frozen-base "$FROZEN_BASE_BUNDLE" \
  --out "$COMPACT_OUT" --precision masters \
  --expected-run-id 27d32e535ff94e5a961cc5d0bfed3520 --expected-step 500
"$FUSION_ENV/bin/python" -B src/fusion/export_checkpoint.py export \
  --compact-source "$COMPACT_OUT" --out "$SINGLE_OUT" \
  --expected-run-id 27d32e535ff94e5a961cc5d0bfed3520 --expected-step 500
"$FUSION_ENV/bin/python" -B src/fusion/export_checkpoint.py verify \
  --checkpoint "$SINGLE_OUT/model.safetensors" \
  --expected-run-id 27d32e535ff94e5a961cc5d0bfed3520 --expected-step 500
```

输出保持FP32 master字节，不量化；loader先验证完整内嵌收据、源码hash和源权重重建哈希，再读张量。
输出仍依赖公开冻结资产和10500基础张量，不含optimizer/RNG，不是独立基础模型，也不能训练resume。

## 8. 验证与尚未完成事项

CPU测试覆盖：小型训练分片→compact→单文件→提交loader的767个合成张量逐值一致、
FP32字节保真、损坏／错run／错step拒绝、禁止覆盖；10500路径无关身份检查；
错误历史投影checkpoint190和错误历史run拒绝；训练脚本及模拟入口检查。
合成形状特意缩小，不能代表真实767张量形状、完整模型加载或策略性能已经实测。
新环境完整训练、真实大权重导出与逐位轨迹比较均未执行。

| 层级 | 判定／剩余前提 |
| --- | --- |
| 按源码启动 | V2/V3入口显式区分历史投影与随机投影；仍需外部10500、冻结模型、数据及有效校准材料，未实跑GPU |
| 方法／数据复现 | 原始方法、参数来源、阶段区别已完整披露；GPU和生产预处理的跨环境一致性仍未验证 |
| 原始权重导出 | 代码链与CPU格式合同已补；仍需真实checkpoint、共享base、冻结bundle，未实际导出大权重 |
| 新重训run导出 | 历史严格导出器拒绝新lineage；通用导出适配尚待实现，不能伪造历史身份 |
| 数值／轨迹复现 | 不声称通过；相同历史投影初值、V3执行切换收据、历史环境锁定与完整状态均是额外条件 |

本次只更新源码、文档和小型CPU测试，不包含权重、原始数据或新运行产物，不触发训练／rollout。

### 本修正的CPU验证记录

使用新建临时环境 Python3.10、torch2.9.1+cpu、NumPy2.2.6、safetensors0.6.2，CUDA不可见。
本次清理后36项CPU测试通过：入口／初始化／依赖／提交加载合同15项、分片转换8项、单文件13项。
检查原始投影文件字节哈希、随机／历史／恢复的互斥选择，使用小型合成张量核对FP32逐值一致。
新增工具仅保留导出依赖闭包；旧评测kit测试随其工具删除，既有提交评测入口测试保留。
404个fusion Python文件通过语法解析，两层train.sh通过bash -n。
三个推理核心源码的既有固定哈希不变；不修改V2/V3训练算术。
此记录不是GPU验收、生产权重导出验收或策略评测。

从C执行：

```bash
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python -B -m unittest discover -s src/fusion -p 'test_*.py' -v
cd src/fusion/PrismWAMPort
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 PYTHONPATH=.:evaluation python -B -m unittest discover -s evaluation -p 'test_segment_checkpoint.py' -v
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 PYTHONPATH=.:evaluation python -B -m unittest discover -s evaluation -p 'test_single_compact_file.py' -v
```
