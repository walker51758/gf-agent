# 直觉树验收台账

状态只有三种：**固定件**（测试固定件验过，条款的行为被断言钉住，并配了「改坏必须变红」的变异）、**真实数据**（用真实缓存或真实模型调用核对过）、**未演示**（附原因）。

「改坏必须变红」是每次扫查现跑出来的观测，不是一次性结论：扫查本身不可信时，红和绿都会长得像真的。它失灵过三次、三次都给出过像样的数字，口径与重建后的事实见下一节。

计划原文见 `docs/gf_intuition_tree_plan.md`，下表按里程碑逐条对它的验收行。M6 的「测试全绿」那一行记的是一次实际运行的结果，不属于上面三类证据，单独说明。

## 固定件的效力取决于扫查本身

- **把「没跑起来」判成红。** 早期只问「退出码非零吗」，pytest 因为路径不存在退出 4（usage error）也算「测试抓住了」，一批红由此而来，改的其实是一段没人调用的代码。判据现在只认退出码 1，2/3/4/5 一律记 invalid。
- **把变异写进了真仓库。** `m3.py`、`m4.py` 曾把仓库根写死成绝对路径；旧版路径解析在映射不回扫查根时原样透传绝对路径，而 `副本 / 绝对路径` 仍是那个绝对路径。变异落到真仓库、pytest 在副本里跑，条目必然读成绿——当时 28 条绿里，`m4.py` 的 10 条全在内、`m3.py` 的 23 条里有 18 条；`m3.py` 剩下 5 条红全部指向同一个链路测试，那条测试在那套副本上本来就不过，红也不能归给它对应的变异。旧脚本上已复现到这一步：打印出的写目标是 `D:\BigFiles\gf-agent\rdagent\...\report.py`，紧跟一条 `[GREEN]`。
- **副本带进了未提交的改动。** 副本曾用 `shutil.copytree` 从工作区拷，工作区里任何未提交的东西都会跟着进副本；那段时间工作区里就有一条被外部杀掉的残留变异（`agent_source.py`），它一旦在副本生成之前落在工作区，副本必然带着它，一条与在测变异无关的测试会恒定变红。

重建之后的口径（`scripts/gf_mutation_sweep.py`，提交 `5429010`）：副本只从 `git archive <sha>` 取，sha 默认 `HEAD` 并打印在头部；工作区与所扫提交不一致时拒绝运行。53 条跑下来 **guarded 53 / survived 0 / skipped 0 / invalid 0**；两条自检每次先跑——空白变异必须保持绿、不存在的 node 必须记 invalid，任一不符退出码 3；53 个 node 在未变异副本上全绿（`temp/_node_baseline.log`：`nodes checked: 53, red before any mutation: 0`），所以那些红都不是测试本来就红。写目标必须落在副本内，越界即中止。

## M2 · 数据与直觉根（计划第 584 行）

| 验收项 | 状态 | 证据 / 原因 |
| --- | --- | --- |
| 实际生成 5 个直觉，查重不过时允许少于 5 个 | 固定件 | `test_search_intuition.py::test_agent_returns_five_drafts_and_asks_once`、`::test_agent_does_not_pad_a_short_batch`；`test_search_novelty.py` 覆盖查重拒绝后少给的情形。提案者是脚本化后端，不是模型。 |
| 每个根有 1 到 6 个可用因子 | 固定件 | `test_m2bii_root_chain.py::test_factor_bounds_are_one_to_the_tree_ceiling`、`::test_parse_factors_accepts_one_factor_and_rejects_an_empty_set`、`test_m3_rebind.py::test_too_many_factors_is_refused`。 |
| 每个策略带回测期内的调仓频率 | 固定件 | `test_m2bii_root_chain.py::test_every_cadence_is_a_legal_frequency`、`::test_the_strategy_agent_output_carries_the_cadence`、`::test_a_factor_edit_keeps_the_cadence_the_strategy_chose`；频率进 `report.json` 与卡片。 |
| 报告里能看到每个根的直觉原文和因子表现统计 | 固定件 | `test_m4_report.py::test_both_branches_and_their_intuitions_reach_the_report`、`::test_the_factor_gate_verdict_is_reported_and_marked_informational`；`test_m5_viewer_cards.py` 的卡片字段。 |
| 价格与财务缓存覆盖 2020-01-01 至 2024-12-31 | 未演示 | 尚未重建。`git_ignore_folder/gf_quant/search_cache/` 里只有价量与日历（`adjclose`、`close`、`volume`、`amount`、`turnover`、`calendar` 与一份 manifest），manifest 记的区间是 2020-09-21 至 2026-09-18、60 只标的，起点不是 2020-01-01；财务与行业文件不在该目录。`rqdatac` 配额不可用，拉不动补齐所需的日线区间。 |
| 机制清单的 AB 有保留或撤掉的结论 | 真实数据 | **几次小样本互相矛盾，数据未定论**，任何一次的「撤掉」都不当结论用。产出都在 `git_ignore_folder/gf_quant/ab_taxonomy/` 下，一次一个子目录（json 与 markdown，外加当次运行日志）：① `20261022_223338_wired/`——每臂 3 组 × 5 条，生成温度 1.2、评审温度 0.2，模型 `deepseek/deepseek-flash`，组洞见度 3.33 对 3.50（-0.17），评审归类机制族数 5.00 对 4.67（+0.33），脚本判定 remove；② `20261022_224900_g3/`——同参数，改用修好适配器签名与后端接线的脚本重跑，组洞见度 3.67 对 3.70（-0.03），机制族数 5.00 对 4.33（+0.67），判定 remove，但洞见度差落在噪声级别。另有一次更早的 3+3 跑，结论是「未见下降」，它的产出我在这台机器上没找到，路径待补。三组对三组只能看方向，差值不当效应量引用。机制清单目前在代码里是**保留**状态——这一轮没有删清单块，也没有加开关——改不改属于产品判断，不由这次 AB 代表。 |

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

上表三行的变异证据锚定在提交 `856a08d`。`report.py` 在 M5 那一笔里又改过，所以钉的是当时的证据，不是当下的行号。

报告里的 `intuition_source` 按「叶子的直觉与分支根是否不同」判：不同算 `node`，相同或没有算 `branch`。提案者会把分支的直觉一路下传给子节点，把副本当成叶子自己的会让这一列在整轮里几乎全是 `node`，那就等于没信息。对应 `test_m4_report.py::test_a_leaf_carrying_a_copy_of_the_branch_intuition_reads_as_the_branches`。

## M5 · 可视化与跨轮记忆（计划第 607 行）

| 验收项 | 状态 | 证据 / 原因 |
| --- | --- | --- |
| 界面上点开一个节点能看到「为什么改、改了什么、结果如何」 | 固定件 | 卡片由服务端从 sidecar 组装，前端只渲染：`test_m5_viewer_policy.py::test_the_q_printed_is_the_servers_reading_and_not_a_gated_average`（结果读服务端给的 `own_q`，不是前端自己算的门槛均值——门槛失败也照样显示）、`::test_both_directive_boxes_are_drawn_and_the_empty_one_says_so`（改了什么：两个意见框都在，空的那个写明为空）、`::test_the_card_set_is_refetched_when_a_node_is_measured_not_only_when_one_arrives`（节点被评一次就要重取卡片，否则打开的那一屏停在展开时的状态）；`test_m5_viewer_cards.py::test_the_report_and_the_card_agree_on_where_the_intuition_came_from`（为什么改：报告与卡片对直觉来源给同一个答案）、`::test_a_live_runs_node_gets_a_card_before_the_sidecar_exists`（运行中还没写 sidecar 的节点就已经有卡片）。页面在真实运行上的观感没有截图留证。 |
| 静态树和动态树都展示直觉、边类型（含联合改动）、两个意见框、指标、因子统计、调仓频率 | 固定件 | 六项均已验，静态与动态两条来源各有一条：静态 payload 走 `test_m5_viewer_policy.py::test_a_node_the_server_described_is_rendered_from_its_card`，运行中的 journal 走 `test_m5_viewer_cards.py::test_a_live_runs_node_gets_a_card_before_the_sidecar_exists`。六项各自的钉子：直觉与标签 `::test_the_card_carries_the_intuitions_own_words_and_its_tags`，边类型含联合改动 `::test_a_joint_edit_is_named_as_one`，两个意见框 `test_m5_viewer_policy.py::test_both_directive_boxes_are_drawn_and_the_empty_one_says_so`，指标 `::test_the_q_printed_is_the_servers_reading_and_not_a_gated_average`，因子统计 `test_m5_viewer_cards.py::test_factors_report_availability_and_rank_ic_as_separate_fields`，调仓频率 `::test_the_cadence_is_the_nodes_own_then_the_runs`。整屏观感仍无截图。 |
| 连续三轮的直觉重复率低于 20% | 未演示 | 需要真实三轮运行（模型与缓存都到位），没有做。机制这层已验：`test_search_novelty.py::test_second_round_sees_the_first_round_in_its_recall`、`::test_a_duplicate_is_rewritten_once_and_the_rewrite_is_accepted`、`::test_a_duplicate_that_stays_duplicate_is_dropped_and_stored_rejected`。 |
| 第二、三轮能看到第一轮的机制标签 | 固定件 | `test_search_novelty.py::test_history_for_the_prompt_carries_titles_tags_and_adoption_without_q`、`::test_history_is_capped_at_the_prompt_width`、`test_search_intuition.py::test_history_block_shows_titles_tags_and_adoption_but_never_q`。 |

## M6 · 回归与对照（计划第 615 行）

| 验收项 | 状态 | 证据 / 原因 |
| --- | --- | --- |
| 测试全绿 | 已跑（一项既有失败） | 整份 `test/scenarios/gf_quant` 在提交 `7e473c0` 上单轮跑完：**1786 passed, 1 failed in 26:08**，无并发、无残留变异，运行前后 `git diff HEAD` 都只有用户自己那处 plan 文档改动。唯一失败是 `test_calibration.py::test_orientation_sign_and_direction_adjusted_profile_metrics`（`sharpe` 为 `nan`，`assert 0.0 == 0.0` 之外的那条）；同一用例在 M0 基线 tag `105174d` 的隔离副本上同样失败（21 passed / 1 failed），不是本分支引入。此前两次「全量跑不完」的成因是两轮同一套件并发、外加工作区带着一条残留变异；单轮独占机器 26 分钟即可跑完。 |
| AB 表能回答「叶扩展和宽扩展哪个好」 | 未演示 | 纯叶扩展与「内部节点再扩展一次」两臂都没跑。 |
| 旧分支可以独立复现旧结果 | 未演示 | 旧链条（M0）的基线产物已有，独立复现这一步没做。 |
| 机制清单 AB 的结论并入对照表 | 未演示 | 同 M2 那一行，AB 没跑。 |
| `docs/gf_strategy_mcts_redesign.md` 写进新流程 | 已写 | 从直觉、查重、因子、策略、批评、定向改进到选择、Q 与门槛、额度、报告逐段对上实现；另补「界面」一节，写清卡片在服务端组装、运行中的节点由 journal 补出、卡片固定六项、两个意见框始终是两个、树上的 Q 与卡片同读 `own_q`、直觉来源只有一套判据、重取按事件序号而不是节点个数。 |
| `docs/engineering_pitfalls.md` 补窗口、门槛、注册表三件事 | 已写 | 随提交 `20b6787` 落盘；后又补「变异扫查本身也会骗人」一节（三种形态、各自怎么发现、现在拦在哪）与「副本里 `rdagent` 仍是命名空间包」这条残留限制。 |
