# History v2 main integration

本次按用户明确指令将历史路线合入 GitHub `main`。合并起点为 `b36e34177d4fb417bb8aba130dbf3972f0d83297`，历史来源为 `dev/history-memory` 的 `c4e0bd2e443bd9a63de0d94c058b2e41c9467945`。使用 RBS-PC 上独立 worktree，保留两侧提交历史。

## 代码与配置

- 导入 `History/`、训练接入补丁、离线探针、评测与报告工具，以及已提交的历史设计和结果证据。模型代码及 `Training/train.py` 与上述历史来源一致。
- 新增 `Training/configs/history_v2_8k.yaml` 和 `control_v2_8k.yaml`，把本轮实际使用的命令行覆盖项固化为可移植配置：完整原8k起点、1000更新、8500/9000保存、cosine horizon50000、seed42、global batch1024。
- 两组共享2.5倍歧义帧采样清单。历史组为20%整体旁路、独立AdamW、当步基准LR的20倍、前50步预热；对照组不启用历史编码器。旧 `history_8k` / `control_8k` 保留，不能把其默认值当作本轮v2设置。
- `HISTORY_SIDECARS` 通过本机路径文件提供，校验 `target_v2`、10个稀疏偏移、歧义帧采样策略和共享sidecar来源。机器路径不写入通用配置。
- 三处合并冲突分别保留RTC与历史结果索引、两条路线的完整决策日志，以及V6源文件选择/来源记录和历史准备逻辑。`Competition/`、`RTC/`、`Augmentation/` 相对main起点无修改。

## 实际配置核对

通过B6只读核对已完成训练的两份 `config.yaml`，hostname为 `lyg2112`、账号为 `chenyuhong`。路径与SHA见 [config_parity.json](config_parity.json)。

将新配置的机器路径替换为实际值，按 `prepare.py` 规则移除null配置、将采样清单路径解析为运行目录内副本，再应用第二段续训的 `--resume-step 8050`，两组完整配置字典均与实际训练配置相等，差异数均为0。默认profile仍从8000开始；已完成实验采用先8000→8050验收、再8050→9000续训的两段形式，共1000更新。核对没有修改远端配置、checkpoint或运行进程。

## 合并验证

环境：RBS-PC，已有 `AntiDataGen` Python3.11环境，CPU测试，`OMP_NUM_THREADS=2`、`PYTHONDONTWRITEBYTECODE=1`。

| 检查 | 结果 |
| --- | --- |
| `python -m unittest discover -s History/tests -v` | 94项，93通过、1跳过；本地缺生产环境的torchdata，跳过真实StatefulDataLoader预取恢复检查 |
| `python -m unittest discover -s RTC/tests -v` | 40项全部通过 |
| `python -m unittest Augmentation.V6.test_v6 -v` | 5项全部通过 |
| 新profile准备测试（包含在History94项内） | 4项通过：两组真实补丁应用/相同主干、V6源文件保留、拒绝旧统计及旧采样 |
| 实际已完成训练配置比对 | 历史/对照均无差异，见配置SHA记录 |

合计138通过、1跳过。完整旧增强26项测试需要已准备的训练source/data-view；本地首次调用因缺 `AUG_SOURCE` 未加载该套件，不计为通过。本次使用V6的5项合约测试及真实prepare集成测试验证冲突处理，没有重跑GPU训练、完整模型验收或仿真。此前真实8k双零门控、完整恢复及两组9k训练证据分别见 [探针修复验收](../v2_probe_repair_20261021/README.md) 和 [9k loss报告](../v2_loss_20261021_final/README.md)。

历史导入的CSV使用CRLF，生成SVG及原有推理包装文件含尾随空白，保留原证据字节；本次新增配置/测试及冲突解决内容的空白检查通过。不存在冲突标记。归档仅包含代码、配置、文档及可审阅结果；未加入checkpoint、TensorBoard事件、原始示范、sidecar数组或录像。
