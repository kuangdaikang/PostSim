# Qwen3-8B/H200：原生 V2 采样成本

继承 `serving_range_sampler_v2` 的 dense、attention 和 lm_head，只替换 TP2 的 20 个 sampler 点。旧版使用 V1 Sampler；真实运行使用 `vllm.v1.worker.gpu.sample.sampler.Sampler`，两者不能仅因采样参数相同就视为成本等价。

由修正后的 `postsim.experiments.sampler_costs` 在空闲 GPU1 测量：BF16 完整词表 151936，temperature=0.7、top-k=20、top-p=0.8、processed_logprobs、logprobs=0。使用原生请求状态及槽位，固定 256-token 历史、无惩罚；每点预热后测 10 次 GPU 活跃区间并集，CPU 墙钟不写入表。已检查输出及 V2 sampled-logprob/rank 内核；所选卡未观察到外来进程。

[原始结果](../../../../../.artifacts/experiments/verl_calibration/backend_stage_recheck_20261020/sampler_v2_gpu1/results.json)和[成本比较](../../../../../.artifacts/experiments/verl_calibration/backend_stage_recheck_20261020/sampler_validation.json)保留测量范围。相同 597 个生成批次复算为 **2.815 s**，前版为 **2.754 s**，真实角色为 **3.198 s**；后者还含控制与结果就绪。随机 logits、其他采样合同、完整模型融合及 CPU 提交均需分别判断，本表不代表整程精度通过。

独立完整 36 层 TP2 decode 的 N=1/2/4/8 核对中，按 logits AllGather 完成至采样结束划定 GPU 区间，新表较各点较慢 rank 的中位数高约 **0.8%–1.9%**；不含请求准备和采样后状态更新，见[完整模型对照](../../../../../.artifacts/experiments/verl_calibration/backend_stage_recheck_20261020/decode_comparison.json)。
