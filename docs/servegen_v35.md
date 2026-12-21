# V35 阶段存档

本次配套 DBS 提交为 954717df4bc8a8b3eca6f15510f224454ab8437c。两个仓库放在同级目录。训练只使用 ServeGen。V35 从 V28 出发，等权合并 V27 联合策略地图与 V34 单事件反事实样本的两类损失，蒸馏多目标偏好后执行两轮带教师 KL 约束的 PPO。Hybrid 将 V29 的 Prefill 延后补偿层直接叠加到冻结的 Paper 上。对照为 UniBoost、V28 和原版 V29。

训练与 ServeGen 留出验证已完成。外测暂停时第一个窗口完成 210/315 个队列任务，第二个窗口尚未开始。暂时没有完整的外测结论。不要在原作业暂停时对同一目录再次启动实验。

- [蒸馏记录](../experiment_logs/serving/policy_bench/servegen_v35/distill.csv)
- [PPO 更新](../experiment_logs/serving/policy_bench/servegen_v35/updates.csv)
- [冻结模型](../experiment_logs/serving/policy_bench/servegen_v35/final.json)
- [留出验证](../experiment_logs/serving/policy_bench/servegen_v35/fresh_cells.csv)
- [训练与对照代码](../scripts/bench/servegen_v35.py)
- [执行入口](../scripts/bench/reproduce_servegen_v35.sh)
- [历史版本选型](servegen_selection.md)

Git 保留代码、配置、关键模型与汇总，未包含原始外部请求流、历史仿真缓存、依赖环境或进程内存。完整复现需要另备这些数据与依赖，包括 V27 教师轨迹和 V30 的 AA 训练轨迹。
