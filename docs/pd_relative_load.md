# PD 多队列相对负载实验

后续扫描默认按每槽压力配对。Q 是独立 PD 对数，K 是单池并发上限。P 和 D 各有 Q×K 个槽位。原单队列 K=4 的参考速率保持不变，Azure、BurstGPT2、BurstGPT3 分别取 700、800、430 输出 token/s。

总输入压力 = 参考速率 × Q × K / 4 × ρ。ρ 取 0.6、1.6、4.8。固定 Q、K 和 ρ 后，根据完整 144 请求片段的输出 token 总量与首尾到达时间差求回放倍率。以同一倍率缩放所有队列，按轮询拆分并保留各队列首请求的时间偏移。完整输出长度只用来离线配置负载，调度器沿用因果输入。正式测量去掉前 24 个请求，允许遗留积压。实测吞吐以测量请求的首到达至最后完成为分母。

ρ 是名义压力。K 对计算吞吐的影响可能非线性，增加 Q 也增加硬件资源。相同总槽位不能保证相同利用率、相同硬件成本或相同队列负载。需要控制实际饱和度时，应另用独立流量测量每档 K 的服务能力。

在 uni3sim 根目录运行以下命令。第一条检查 81 个场景，第二条运行 BurstGPT2 等槽位试验并出图，第三条运行完整矩阵并复用匹配的试验结果。

```bash
export PYTHONPATH=scripts/bench:. UNI3SIM_ALLOCATOR_TIMEOUT_S=1200
../.venv/bin/python scripts/bench/check_pd_loads.py
../.venv/bin/python scripts/bench/pilot_pd_relative.py
bash scripts/bench/run_pd_queues.sh
```

新结果写入 [pd_queue_relative_v1](../experiment_logs/serving/policy_bench/pd_queue_relative_v1/)。旧 pd_queue_sweep 使用固定总压力，保留作历史对照。新试验的 pilot_cells.csv 中 actual_full_output_tps 表示完整片段的到达压力，wall_tps 表示完成吞吐。原生仿真使用开发阶段时序预测。单片段结果只作为回归证据。
