# RoboTwin 推理：组合方案与 RTC

默认 **`combined`、k=35、8k**：同回合固定初始噪声，并在归一化动作空间对旧块剩余段和新块做线性交叉渐变。`--mode rtc` 切换为 ΠGDM 引导，默认 β=10、α=1、d=0。两种模式均复用原 checkpoint，不重新训练、不修改 RoboTwin 执行器。

用户已结束本轮实验，后续阶段不再运行。默认组合方案是用户的部署选择；六任务探索结果没有证明 RTC 优于组合方案。结果、正确性和限制见 [结项报告](../Results/rtc/final-20261020/README.md)。

## 环境与路径

在已有 Linux GPU worker 环境中运行。沿用已验证的 Python3.12、PyTorch2.8/cu128、BF16、vision FA2，H50/flow10，不 compile。无需在本仓库安装或升级共享环境。

复制 `RTC/paths.json.example` 为被 Git 忽略的 `RTC/paths.json`，填入已有资产的绝对路径：

| 字段 | 要求 |
| --- | --- |
| `source` | 已验证的 LingBot-VLA-v2 模型源码，包含可反传的动作专家 |
| `model_env` | 已有模型环境，含 `bin/python` |
| `deployment` | 已验证 baseline 部署：`scripts/inference_policy.py`、`configs/inference.yaml`、`configs/robotwin_norm.json`、`models/<checkpoint>`（`RTC/config.py` 的 `CHECKPOINTS`：7k/8k/9k 及已核验导出的 `hard_p1p2_v6_11500`）；保留部署内原机器人配置路径 |
| `tokenizer` | Qwen3-VL tokenizer/config 目录 |
| `cuda` | 已有 CUDA toolkit 根目录 |
| `sim_install` | 已有仿真安装：`RoboTwin/`、`env/`、`local/`（Vulkan/动态库） |
| `seed_root` | 已冻结清单：`valid_seeds.json`、`cases/{clean,randomized}/{task}/{seed:03d}.json` |
| `seed_manifest_sha256` | `valid_seeds.json` 的 SHA256；模板为本轮 v1，不自动接受新清单 |

部署依赖是明确的：当前 loader 验证 `inference_policy.py` SHA256 `74b63e82374751e426cee9b14d82efdc2dda825590408f16600723f92112e418`，并使用它的输入预处理和反归一化。它不是任意 Hugging Face 权重的通用加载器；不应绕过哈希或替换统计量来强行兼容。已有 v1 清单位置与来源见 [seed 发布记录](../Results/rtc/shared-seeds-v1-20261019/README.md)。大资产、运行缓存和本机路径不上传 Git。

## 单机入口

从仓库根目录运行；`python` 使用已有模型环境。选用你已获分配且空闲的 GPU，先核对资源协调。每次给出**全新**输出目录，已有目录会报错而不覆盖。

```bash
# 默认组合方案；每任务 clean/randomized 各20回合。
python -m RTC --paths RTC/paths.json \
  --output /absolute/private/runs/combined-new-run \
  --tasks click_bell click_alarmclock place_can_basket --gpus 1

# 同配置切换RTC（beta10/alpha1/d0），使用另一个全新目录。
python -m RTC --paths RTC/paths.json --mode rtc \
  --output /absolute/private/runs/rtc-new-run \
  --tasks click_bell click_alarmclock place_can_basket --gpus 1

# 只准备一回合clean的不可变计划，不加载模型或占用GPU。
python -m RTC --paths RTC/paths.json --prepare-only \
  --setting clean --episodes 1 --tasks click_bell --gpus 1 \
  --output /absolute/private/runs/inspect-new-plan
```

可用 `LINGBOT_RTC_PATHS` 指定配置路径；`--k`、`--checkpoint`、`--beta`、`--alpha`、`--d` 均显式可改。`--episodes` 是每任务每设置回合数；`--start-index` 是清单索引，不是环境 seed。默认模型 RNG 为每回合 seed0，环境 seed 只从固定清单取。`--mode original` 和 `--mode grad_zero` 保留机制对照。k 不超过50，d不超过50−k。

启动器复制 RTC 源码快照到运行目录、写入计划/源码哈希，再调用同一个已评测的 `node_worker`。只有请求的任务会运行；结束后写 `report/episodes.csv` 与 `report/report.json`，不会启动其他阶段。运行日志为 `worker.log`，GPU服务器日志位于 `gpu*/server.log`。中断某次运行的新派发，可在**该次运行目录**创建 `STOP`；当前回合结束后释放自建模型服务器，不处理其他进程。

每个回合保留 `jobs/NNNNN/result.json`、三视角完整视频、每步动作、推理输出及逐去噪步数值审计。默认不重复保存推理点RGB，`--capture-rgb` 可开启。视频为每个高层动作一帧、20fps，含初始/结束帧，回放时间不是仿真或推理墙钟时间。

## 集成到已有客户端

如果已有观测/执行循环，可使用 `RTC.client.ChunkClient`。服务器可通过已有 `run_server.sh` 启动，环境变量含义如下：`RTC_CODE`=本仓库根，`RTC_MODEL_SOURCE`=`source`，`RTC_MODEL_ENV`=`model_env`，`RTC_DEPLOYMENT`=`deployment`，`QWEN3VL_PATH`=`tokenizer`，`CUDA_HOME`=`cuda`，`RTC_JOB`=新私有日志/缓存目录。用 `CUDA_VISIBLE_DEVICES` 指定已分配卡。

```bash
bash RTC/run_server.sh --deployment "$RTC_DEPLOYMENT" \
  --source "$RTC_MODEL_SOURCE" --checkpoint 8k \
  --output "$RTC_JOB/server" --port 29101
```

服务器未指定模式时默认combined；可加 `--mode rtc`。客户端reset中的显式模式优先，并在本session内固定。

```python
from deploy.websocket_client_policy import WebsocketClientPolicy
from RTC.client import ChunkClient

transport = WebsocketClientPolicy(host="127.0.0.1", port=29101)
with ChunkClient(transport) as policy:       # 默认combined、k35；mode="rtc"可切换
    executed = None
    while not done:
        # observation需含cam_high/left_wrist/right_wrist图像、state和task文本；
        # 使用现有预处理协议，不改变相机或成功判断。
        actions = policy.predict(observation, executed=executed)
        executed = 0
        for action in actions:
            if done:
                break
            env.take_action(action)        # 原官方执行器
            executed += 1
            done = env.eval_success or env.take_action_cnt >= env.step_lim
        if not done:
            observation = get_next_observation()
```

观测格式与 `RTC.recording.request_from_obs` 相同：`observation.images.cam_high`、`observation.images.cam_left_wrist`、`observation.images.cam_right_wrist`、`observation.state`、`task`。`predict` 返回前k个绝对高层目标（14维）；调用者传回**实际执行数**。封装自动反馈块编号、归一化哈希、下发块哈希，并在结束/错误后清理session。第一块无旧动作约束；每个新episode必须reset。运行记录可从 `policy.last_response` 获取。

缓存为最终交给执行器的完整50步高层目标块重新归一化后的值；组合缓存融合后的块。执行器内部夹爪裁剪和插值仍留在执行器，不前置。禁止在wrapper后静默修改目标，否则缓存不再对应实际执行动作。

## 验证与历史工具

```bash
python -m unittest discover -s RTC/tests -v
```

测试覆盖同内核零引导一致、VJP/符号、强约束toy、梯度边界、缓存生命周期、公共入口默认/切换、实际步数反馈、清单及输出保护。真实模型和仿真的既有证据见结项报告；封装阶段不新增策略评测。

`dispatch.py`、`stages.py`、`fallback_campaign.py`、seed筛选与视频分类工具保留用于追溯历史实验，含当时部署路径/资源约定。它们不是默认推理入口；本轮campaign已关闭。`manual_compare.py` 提供独立HTML录像比较页，视觉判定由用户负责。
