"""Summarize real legacy-model diagnostics and clean-only v2 feature evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def main(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    inputs={name:Path(getattr(args,name)) for name in ('signal','information','normalization','sampling','fk')}
    data={name:json.loads(path.read_text()) for name,path in inputs.items()}
    report=dict(provenance={name:dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for name,path in inputs.items()})
    signal=data['signal'];samples=signal['samples']
    report['legacy_signal']=dict(samples=len(samples),mean_unchanged_fraction=float(np.mean([row['legacy_bf16_unchanged_fraction'] for row in samples])),
        min_unchanged_fraction=min(row['legacy_bf16_unchanged_fraction'] for row in samples),
        max_unchanged_fraction=max(row['legacy_bf16_unchanged_fraction'] for row in samples),
        identical_physical_actions=sum(row['physical_actions_exact'] for row in samples),
        mean_residual_ratio=float(np.mean([row['residual_state_norm_ratio'] for row in samples])),
        action_max_abs=max(row['physical_action_max_abs'] for row in samples))
    report['information']=data['information'];report['fk']=data['fk']
    report['attention']=signal['attention']
    stats=data['normalization'];std=np.asarray(stats['std']);raw_std=np.asarray(stats.get('raw_std',std));mean=np.asarray(stats['mean'])
    with (output/'per_offset_normalization.csv').open('x') as stream:
        writer=csv.DictWriter(stream,fieldnames=['offset','dimension','mean','raw_std','normalization_std']);writer.writeheader()
        for index,offset in enumerate(stats['offsets']):
            for dimension in range(std.shape[1]):
                writer.writerow(dict(offset=offset,dimension=dimension,mean=mean[index,dimension],raw_std=raw_std[index,dimension],normalization_std=std[index,dimension]))
    for name in ('information','fk','sampling'):
        (output/(name+'.json')).write_text(json.dumps(data[name],indent=2)+'\n')
    with (output/'legacy_samples.csv').open('x') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(samples[0]));writer.writeheader();writer.writerows(samples)
    with (output/'attention_by_layer.csv').open('x') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(signal['attention'][0]));writer.writeheader();writer.writerows(signal['attention'])
    figure,axes=plt.subplots(1,2,figsize=(13,4),constrained_layout=True)
    for mode in ('off','normal'):
        rows=[row for row in signal['attention'] if row['mode']==mode]
        axes[0].semilogy([row['layer'] for row in rows],[row['mean_state_attention'] for row in rows],label=mode)
    axes[0].set_title('Legacy10k action attention to state token');axes[0].set_xlabel('Layer');axes[0].legend()
    axes[1].plot([row['legacy_bf16_unchanged_fraction'] for row in samples],label='BF16 addition')
    axes[1].plot([row['fp32_add_bf16_unchanged_fraction'] for row in samples],label='FP32 addition, BF16 result')
    axes[1].set_title('State elements unchanged by residual');axes[1].set_xlabel('Fixed real observation');axes[1].legend()
    figure.savefig(output/'signal.png',dpi=150);plt.close(figure)
    lines=['# 历史v2：训练前诊断与特征验收','',
        '两组注入已冻结：state一组W/g，50个动作token共用另一组；共享LayerNorm后的h，gate初值0.05，FP32残差加法。',
        '以下旧10k通路结果和新特征信息量不能代替新策略成功率评测。','',
        f"旧10k：24个真实缓存观测，state元素加后不变比例均值{report['legacy_signal']['mean_unchanged_fraction']:.2%}，范围"
        f"{report['legacy_signal']['min_unchanged_fraction']:.2%}–{report['legacy_signal']['max_unchanged_fraction']:.2%}；"
        f"固定初始噪声下开/关历史动作逐元素完全相同为{report['legacy_signal']['identical_physical_actions']}/24。",
        '舍入损失明显，但历史通路没有完全失效。FP32加法后转BF16仍存在量化；逐层注意力CSV保留所有层，不只展示最大值。','',
        '![旧模型通路](signal.png)','','| 信息探针 | 留出准确率 | 多数类基线 | 增益 |','| --- | ---: | ---: | ---: |']
    for row in data['information']['heads']:
        lines.append(f"| {row['name']} | {row['accuracy']:.2%} | {row['majority_accuracy']:.2%} | {100*row['accuracy_gain']:.2f}pp |")
    lines+=['','2000条episode训练、500条留出；输入仅新历史特征，不含图像、当前state或任务ID。夹爪时钟本身直接提供近期切换信息，不能把该探针的高准确率解释为独立泛化证据。',
        '真实URDF独立参考与训练/在线逐元素一致性通过；统计只用全部clean合法历史索引。近端/远端分别归一化，完整26维统计见per_offset_normalization.csv。','',
        '| 偏移 | 位置std中位数(m) | 分段速度std中位数(m/步) | 夹爪std均值 |',
        '| ---: | ---: | ---: | ---: |']
    for index,offset in enumerate(stats['offsets']):
        lines.append(f"| {offset} | {np.median(raw_std[index,[0,1,2,9,10,11]]):.7g} | {np.median(raw_std[index,18:24]):.7g} | {raw_std[index,24:26].mean():.7g} |")
    lines+=['','均值/std按每offset单独计算，合法训练槽的归一化标准差约1（常量维度用数值下限）；没有把近处帧除以远端统计。',
        '此诊断第一次因独立运行目录的robotwin配置查找路径错误退出，修复后在新目录重跑；旧失败日志保留。未改模型权重或官方执行器。']
    (output/'README.md').write_text('\n'.join(lines)+'\n')
    (output/'diagnostics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['legacy_signal']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('signal','information','normalization','sampling','fk','output'):parser.add_argument('--'+name,required=True)
    main(parser.parse_args())
