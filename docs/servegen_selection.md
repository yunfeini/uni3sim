# UNI3SIM 调度器版本选型（截至 V34）

优先保留 **V29、V28、V27、V25** 四个外测基线。下一轮若只能选两个训练起点，建议 V29 和 V28。另保留 V34 的事件干预工具及权重、V30 的资源条件化对照。所有结论限于 PD 分离仿真，未证明可在共置或真实硬件上复现。UniBoost 继续作为默认对照。

## 同条件外测

[81 场景汇总](../experiment_logs/serving/policy_bench/pd_queue_sweep/summary.csv) · [逐场景配对](../experiment_logs/serving/policy_bench/pd_queue_sweep/paired.csv)

Azure、BurstGPT2、BurstGPT3 各覆盖 3 档负载、Q 为 1/2/4、K 为 2/4/8。此组固定总输入压力，预热 24 条后测 120 条。取 period=test 和 baseline=uniboost，对场景内百分比变化等权平均。延迟越低越好，吞吐越高越好。超限指 P99 增加超过 1% 或吞吐下降超过 1%。最后一列要求同一场景平均 E2E 降低且两项均未超限。

|版本|平均 E2E|P99|TTFT|TPOT|吞吐|超限|均值改善且未超限|
|---|---:|---:|---:|---:|---:|---:|---:|
|V29|−2.72%|+1.11%|−3.05%|−0.11%|−0.45%|15/81|10/81|
|V28|−2.43%|+1.13%|−2.73%|−0.10%|−0.37%|12/81|12/81|
|V27|−3.88%|+5.51%|−5.53%|−0.12%|−1.09%|34/81|8/81|
|V25|−2.38%|+1.34%|−2.77%|−0.12%|−0.61%|16/81|11/81|

四版的平均 P99 均高于 UniBoost，平均吞吐均低于 UniBoost。V29 与 V28 的平均 P99 仅差约 0.02 个百分点，不能据此认定有稳定优势。V27 在三个数据集上平均 E2E 分别变化 −3.17%、−6.32%、−2.14%，但其 40 个平均延迟改善场景中只有 8 个同时满足两项风险约束。

## 按目标选版本

|版本与设计说明|适用目标及关键机制|限制|冻结权重|
|---|---|---|---|
|[V29](servegen_v29.md)|连续积压时优先响应速度。对被跳过的长提示做配对干预，在 V28 上增加等待尾部奖励|连续流吞吐代价较大|[模型](../experiment_logs/serving/policy_bench/servegen_v29/final.json)|
|[V28](servegen_v28.md)|控制风险的 DRL 基线。分别学习均值、尾延迟和吞吐偏好，以教师 KL 约束 PPO|只在部分场景获得可用收益|[模型](../experiment_logs/serving/policy_bench/servegen_v28/final.json)|
|[V27](servegen_v27.md)|研究 P/D 协同与平均延迟。联合教师地图衡量对端策略对本池排序的影响|多队列外测尾部风险最大|[模型](../experiment_logs/serving/policy_bench/servegen_v27/final.json)|
|[V25](servegen_v25.md)|重复突发。按剩余 token 预算排序，集中式 Critic 为双池 Actor 分配收益|突发场景超限较多|[模型](../experiment_logs/serving/policy_bench/servegen_v25/round3/updated.json)|
|[V30](servegen_v30.md)|按 Q、K、负载和八高斯分位数调整双池排序权重|缺少同口径 81 场景外测|[模型](../experiment_logs/serving/policy_bench/servegen_v30/final.json)|
|[V34](servegen_v34.md)|研究可执行集合与跨池准入。672 次分支回放、高收益采样、自适应 KL PPO。Gate 共享 V34 权重|外部均值退化|[模型](../experiment_logs/serving/policy_bench/servegen_v34/final.json)|

## 其他证据与边界

[单队列长流试验](../experiment_logs/serving/policy_bench/servegen_v29/summary.csv) 中，连续流 3 组的 V29 平均 E2E 降低 22.71%，P99 增加 1.43%，吞吐下降 3.00%。重复突发 6 组中 V25 平均 E2E 降低 4.32%，P99 增加 2.29%，4 组超限。V27 的重复突发 P99 仅增加 0.20%，但吞吐下降 1.15%。这两类负载单独解释。

[V34 的 54 组外测](../experiment_logs/serving/policy_bench/servegen_v34/external_combined/summary.csv) 固定 K=4，按 Q 缩放压力，计入全部 144 条请求，取两个窗口。V34 平均 E2E 增加 0.385%、P99 降低 0.201%、吞吐增加 0.083%，3 组超限。Gate 对应 +0.312%、−0.100%、+0.256%，4 组超限。无法用这里的超限比例直接给旧版排名。

[V34 同条件 ServeGen 验证](../experiment_logs/serving/policy_bench/servegen_v34/summary.csv) 中 V33 的均值降低 0.587%，但 P99 上升 3.815%，9/18 超限。V30 和 V34 分别有 3/18、0/18 超限。V31 的 PPO 在配对验证中未改变蒸馏版指标，V32 Guard 在第三组验证仍有 3/9 超限。保留这些版本作消融参考。

下一次直接排名应在相同窗口、预热、负载缩放、队列数与容量下冻结复测。已反复查看的 Azure 和 BurstGPT 片段属于回归证据，最终泛化结论仍需未查看过的留出窗口。
