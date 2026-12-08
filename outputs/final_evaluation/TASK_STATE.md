# 本轮执行状态与恢复提示

这是任务运行记录，不是最终结果报告。

用户目标：完成六个固定checkpoint的Greedy test、seed42三模型Beam3/5 test（共12条件，五指标、3次完整计时），图表、真实Attention、案例/句长分析、独立核验、8页写作摘要。禁止训练和修改原模型/配置/checkpoint/数据；允许评价代码正确性修复。用户已于2026-12-06明确批准采用经验证的等价Beam提前停止副本。

运行入口：run_evaluation.py，当前新队列从20:33启动，Codex exec session 61357。旧session19175及其4个Windows launcher/worker进程已按用户授权停止，不能恢复旧session。当前状态看status.json；完成条件查validation或predictions下metrics.json；逐句进度看logs/progress_*.json的updated_unix与completed_generate_calls（先5次预热）。避免启动重复队列，先查询现有进程或轮询当前session。

2026-12-06 20:54时：validation G1_b1和G1_b3完成，G1_b5进行中，尚无正式test结果。G1验证Greedy BLEU4=18.224298794703746，精确复现原训练记录；Beam3=19.42052646611152，777.6804196秒（单次validation，不能作为正式test速度）。

运行顺序：G1/A1/T1各验证1/3/5；G4/A2/T4验证1；freeze_protocol生成seed42/2026协议；再按冻结条件执行12个正式test。原evaluate入口仍负责数据、生成与五指标，worker将generate替换为已批准的等价副本并附实现SHA。

等价优化：decode_equivalent_candidate.py SHA17506b0648fb08b7c820a8121826b1e8214390cbee5b8e1fb41111d929eae3a1；仅在所有活动分支optimistic upper bound严格低于best finished时停止，保留tie规则。72组（6checkpoint×4固定validation样本×3width）输出/score/attention严格一致；4个新契约测试内815组旧/新对照通过。复用原8个解码测试是7pass/1fail，失败是原测试要求访问已被证明必败的分支，不是输出不等价；不得隐瞒。见BEAM_EQUIVALENCE_REVIEW.md和两个JUnit文件。原code/decode.py未改。

异常：19:38:32—20:13:16系统Application API睡眠2084.248916秒，仅影响后来停止的旧validation G1_b3，未进入test测速表。证据logs/sleep_20261206_1938.json。未来test若跨睡眠，执行trace的heartbeat_gaps及synchronizations会定位；audit_final.py会拒绝受污染计时。应保留原始结果，仅补做受影响计时，不能凭减去估计睡眠时长冒充GPU速度。

已备脚本：build_materials.py生成训练/参数图（已生成并视觉检查4张），在12test完成后生成所有定量CSV和其余图、固定30句translation_cases.csv；audit_final.py独立重算BLEU/ROUGE、核验BERT模型配置与逐句均值/协议/顺序/222文件保护SHA/各表格数据；build_report.py只有audit PASS和examples/case_review.json标记reviewed才生成FINAL_EVALUATION_REPORT.md和REPORT_READY_SUMMARY.md。尚未完成定性案例或两张Attention热图，也未运行最终报告脚本。

后续工作：
1. 继续监控队列，处理真实异常，已完成条件必须复用。BERTScore CUDA OOM时队列会保留预测并用CPU重试评分，参数不变。
2. 正式test结束后执行build_materials.py，读取固定30句，人工审查遗漏/重复/语序/实体语义，不夸张单参考差异；选A1 Greedy成功/失败各一例，用code/analyze.py plot_heatmap生成两张图。不要只挑有利案例。
3. 写examples/case_review.json，包含status=reviewed、analysis_markdown、findings_markdown、summary_markdown、remaining_items。所选例须解释选择理由；全部30句表保留。build_report.py使用这些字段，需根据真实test数字写3项核心发现和8页报告摘要。
4. 查看所有图表，查询任务期间系统睡眠事件，对照所有test执行trace排除计时污染；必要时安全补测并修正汇总来源，保留原指标文件。
5. 执行audit_final.py并核验PASS，执行build_report.py，复核生成报告不能保留错误的未完成/全完成声明。
6. 给用户简明完整总结与五指标三模型表、seed/Beam/Attention发现、3核心发现、文件链接及未完成事项。不得开始编辑报告模板或生成PDF。

注意worker首次较早版本的validation文件可能无worker SHA或无进度字段，这是记录增强过程；所有正式test尚未开始，后续应统一最终worker版本。当前worker记录模型/分词器加载、设备搬运、BERT计算时间，默认为指定backbone18层、batch64/idf=False/rescale=False。预训练缓存SHA已全部校验，离线下载时间0。


## 2026-12-07 09:55 更新（优先于以上旧快照）

同一队列session61357仍活跃，12个validation已完成、两份protocol已冻结。正式test G1_b1完成，G1_b3进行第二次完整计时；其余10条件待执行。所有正式test统一采用已批准副本。G1 Greedy BLEU4=18.39611643098215，ROUGE-L=.475234306653301，BERTScore=.7347179651260376，三次秒数183.0367/191.0659/195.7736，实际DeBERTa指定revision/18层已核实。

另一次睡眠：12月6日23:37:57至12月7日09:44:02，36364.425905秒，影响G1_b3第0次计时。证据logs/sleep_20261206_2337.json；不能将此原始重复用于最终测速。

新增recover_timing.py，必须等主队列退出后运行（共用evaluation.lock，禁止并发GPU）。只补测心跳/同步边界定位的污染重复，5句预热、完整1000句、逐句token与EOS等价核对；保存timing_recovery.json，不改原metrics/generation/predictions。timing_records.py将三个有效重复的中位数交给build_materials.py；audit_final.py同时核验原记录和修复及汇总的逐字段一致性。build_report.py动态列睡眠证据和原/新重复秒数。

最终执行顺序：run_evaluation结束 → recover_timing → build_materials → 人工案例审阅及两张热图 → audit_final PASS → build_report。数值和定性结论必须等真实结果，不能将当前状态写成全部完成。


## 用户要求停止并手动接管

后台队列及收尾辅助进程已全部停止。正式测试已完成G1_b1、G1_b3（后者第0次计时待补测），G1_b5未保存预测；其余测试未完成。用户运行 START_EVALUATION.ps1 即可续跑，已完成条件自动跳过，再补测污染计时并生成数值材料。continue_evaluation.py --check 已通过且未启动推理。手动案例分析、两张Attention热图、最终审计和报告尚待数值完成后处理。当前不再启动或监控评价进程。
