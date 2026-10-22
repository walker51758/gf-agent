# 直觉树验收台账

状态只有三种：**固定件**（测试固定件验过，条款的行为被断言钉住，并配了「改坏必须变红」的变异）、**真实数据**（用真实缓存或真实模型调用核对过）、**未演示**（附原因）。

计划原文见 `docs/gf_intuition_tree_plan.md`，下表按里程碑逐条对它的验收行。

## M2 · 数据与直觉根（计划第 584 行）

| 验收项 | 状态 | 证据 / 原因 |
| --- | --- | --- |
| 实际生成 5 个直觉，查重不过时允许少于 5 个 | 固定件 | `test_search_intuition.py::test_agent_returns_five_drafts_and_asks_once`、`::test_agent_does_not_pad_a_short_batch`；`test_search_novelty.py` 覆盖查重拒绝后少给的情形。提案者是脚本化后端，不是模型。 |
| 每个根有 1 到 6 个可用因子 | 固定件 | `test_m2bii_root_chain.py::test_factor_bounds_are_one_to_the_tree_ceiling`、`::test_parse_factors_accepts_one_factor_and_rejects_an_empty_set`、`test_m3_rebind.py::test_too_many_factors_is_refused`。 |
| 每个策略带回测期内的调仓频率 | 固定件 | `test_m2bii_root_chain.py::test_every_cadence_is_a_legal_frequency`、`::test_the_strategy_agent_output_carries_the_cadence`、`::test_a_factor_edit_keeps_the_cadence_the_strategy_chose`；频率进 `report.json` 与卡片。 |
| 报告里能看到每个根的直觉原文和因子表现统计 | 固定件 | `test_m4_report.py::test_both_branches_and_their_intuitions_reach_the_report`、`::test_the_factor_gate_verdict_is_reported_and_marked_informational`；`test_m5_viewer_cards.py` 的卡片字段。 |
| 价格与财务缓存覆盖 2020-01-01 至 2024-12-31 | 未演示 | 尚未重建。`git_ignore_folder/gf_quant/search_cache/` 里只有价量与日历（`adjclose`、`close`、`volume`、`amount`、`turnover`、`calendar` 与一份 manifest），manifest 记的区间是 2020-09-21 至 2026-09-18、60 只标的，起点不是 2020-01-01；财务与行业文件不在该目录。`rqdatac` 配额不可用，拉不动补齐所需的日线区间。 |
| 机制清单的 AB 有保留或撤掉的结论 | 未演示 | AB 没跑。清单块能整体撤掉这个开关已验（`test_search_intuition.py::test_taxonomy_block_can_be_removed_for_the_ab`），但两侧各三组、每组五个直觉的产出与比较需要真实模型调用，没有做。 |

## M3 · 批评与定向扩展（计划第 594 行）

| 验收项 | 状态 | 证据 / 原因 |
| --- | --- | --- |
| 至少两条分支各扩展两层 | 固定件 | `test_m3_expansion.py::test_two_branches_each_reach_a_second_layer`。 |
| 因子、策略、联合三种改动都出现过 | 固定件 | `test_m3_expansion.py::test_a_factor_only_expansion_rebinds_the_kept_strategy`、`::test_a_strategy_only_expansion_keeps_the_factor_set`、`::test_a_joint_expansion_emits_joint_edit_edges`；卡片里三种边各有中文标题（`test_m5_viewer_cards.py::test_a_joint_edit_is_named_as_one`）。 |
| 没有无效方案消耗额度 | 固定件 | `test_m3_expansion.py::test_a_plan_that_fails_data_validation_offers_nothing_and_costs_nothing`、`::test_a_credit_is_spent_only_when_a_backtest_actually_runs`、`::test_a_leaf_that_produces_nothing_twice_becomes_terminal`。 |
| 重绑定覆盖增、删、替换、分组权重、交互对、少于 1 个因子六种情况 | 固定件 | `test_m3_rebind.py` 十四条，逐种一条。 |

## M4 · 报告（计划第 601 行）

| 验收项 | 状态 | 证据 / 原因 |
| --- | --- | --- |
| 72 额度运行产出的 `report.json` 和 `run_report.md` 能对上 sidecar | 未演示 | 教学账号绑了 IP，当前网络不可达，跑不了 72 额度的真实运行。同一份 sidecar 生成两份产物、节点号与数字一致这一层已用固定件验：`test_m4_report.py::test_the_markdown_shows_every_node_and_number_the_json_holds`、`::test_writing_leaves_two_files_beside_the_sidecar`、`::test_the_per_leaf_credits_reconcile_with_the_sidecar_total`。 |
| 每个分支至少一个可读的叶节点 | 固定件 | `test_m4_report.py::test_every_leaf_of_a_branch_is_listed_in_descending_q`。 |
| 不做 top-2 截断 | 固定件 | 同上一条：一条分支三个可读叶全部列出。 |

报告里的 `intuition_source` 按「叶子的直觉与分支根是否不同」判：不同算 `node`，相同或没有算 `branch`。提案者会把分支的直觉一路下传给子节点，把副本当成叶子自己的会让这一列在整轮里几乎全是 `node`，那就等于没信息。对应 `test_m4_report.py::test_a_leaf_carrying_a_copy_of_the_branch_intuition_reads_as_the_branches`。

## M5 · 可视化与跨轮记忆（计划第 607 行）

| 验收项 | 状态 | 证据 / 原因 |
| --- | --- | --- |
| 界面上点开一个节点能看到「为什么改、改了什么、结果如何」 | 固定件 | 卡片由服务端从 sidecar 组装，前端只渲染：`test_m5_viewer_cards.py::test_the_card_carries_the_intuitions_own_words_and_its_tags`（为什么改）、`::test_the_two_boxes_are_reported_apart_from_the_diagnosis`（改了什么）、`::test_the_history_runs_from_the_branch_root_to_the_node`（结果与逐级变化）、`::test_the_server_serves_the_cards_with_the_tree`（走真实 HTTP 路由）。页面在真实运行上的观感没有截图留证。 |
| 连续三轮的直觉重复率低于 20% | 未演示 | 需要真实三轮运行（模型与缓存都到位），没有做。机制这层已验：`test_search_novelty.py::test_second_round_sees_the_first_round_in_its_recall`、`::test_a_duplicate_is_rewritten_once_and_the_rewrite_is_accepted`、`::test_a_duplicate_that_stays_duplicate_is_dropped_and_stored_rejected`。 |
| 第二、三轮能看到第一轮的机制标签 | 固定件 | `test_search_novelty.py::test_history_for_the_prompt_carries_titles_tags_and_adoption_without_q`、`::test_history_is_capped_at_the_prompt_width`、`test_search_intuition.py::test_history_block_shows_titles_tags_and_adoption_but_never_q`。 |

## M6 · 回归与对照（计划第 615 行）

| 验收项 | 状态 | 证据 / 原因 |
| --- | --- | --- |
| 测试全绿 | 未演示 | 全量 1783 条可收集（`pytest --collect-only -q` 6.3 秒，导入期没有网络行为）。已测得：13 个受影响文件 190 条 45.4 秒全过；四个含 `rqdatac` 字样的文件逐个跑 —— `test_fundamental_cache.py` 6 passed/1.8 秒、`test_search_cache_prep.py` 90 passed/85.7 秒、`test_strategy_mcts_chain.py` 41 passed/15.3 秒、`test_strategy_mcts_search.py` 26 passed/5.2 秒，四者都在 `sys.modules` 里放了桩，不碰真实客户端，「裸调 rqdatac 死在 TCP 超时上」这个假设不成立。全量单轮仍未跑完：一次并发运行 48 分钟累计 1943 秒 CPU 未结束，一次 40 分钟累计 650 秒 CPU 未结束，两轮同时在跑同一套件。耗时的来源指向套件体量（仅 `test_search_cache_prep.py` 就 86 秒）与并发，最慢的那个文件还没定位。这里不拿「跳过」当绿。 |
| AB 表能回答「叶扩展和宽扩展哪个好」 | 未演示 | 纯叶扩展与「内部节点再扩展一次」两臂都没跑。 |
| 旧分支可以独立复现旧结果 | 未演示 | 旧链条（M0）的基线产物已有，独立复现这一步没做。 |
| 机制清单 AB 的结论并入对照表 | 未演示 | 同 M2 那一行，AB 没跑。 |
| `docs/gf_strategy_mcts_redesign.md` 写进新流程 | 未写 | 还没动。 |
| `docs/engineering_pitfalls.md` 补窗口、门槛、注册表三件事 | 已写 | 随提交 `20b6787` 落盘。 |
