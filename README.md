# 广发 A 股因子智能体

因子写成 DSL 表达式（行情与财务字段套算子），策略写成声明式结构（信号变换、门槛、加权、权重上限、调仓频率），两者进同一条搜索：树上每个节点是一组因子加一套策略结构，回测参数由运行统一给出，任意两个节点的 Q 可以直接比。这条 MCTS 风格的联合搜索由五个智能体分工推进，跑完留下树、报告和一条能边跑边看的事件流。早期那两条远端循环（因子循环与按 epoch 推进的策略循环）保留为对照路径。

## 一次运行发生什么

起手产根。直觉智能体按当下的数据条件写 5 条经济直觉，查重智能体对着跨轮记忆表（`git_ignore_folder/gf_quant/intuition_memory/`）判重，重的重写一次，仍重则丢。存活的每条交给因子智能体出 1 至 6 个因子表达式，先过本地 RankIC 评测与验收门槛（数据机不可达时它就是远端评测的替身），算不出值的重写一次后丢掉；再交给策略智能体出一套结构。一个直觉落成一个根节点，每个根花 1 个额度，少于 5 个根也算合法的一轮。

选叶与扩展。从虚根按分数走到没有子节点的叶，只有叶展开（`--widen-cap 1` 是计划里「内部节点再多买一批」的对照臂，默认关）。展开前批评智能体读这个节点的指标、因子统计、门槛结论和同门兄弟的读数，填两个意见框——该动因子层还是该动策略层。填了的框变成提案，一次 2 至 4 个（余额度不超过 10 给 2，不超过 24 给 3，其余 4）。一个叶连续两次出不了可用提案就标终结，转它的兄弟。

回测与回传。每个提案跑一遍本地组合回测（`strategy/backtest.py` 配 `composition.py`、`costs.py`），基准是缓存内全部标的的截面等权，买卖各 10bp，Q 取年化超额收益。观测不足 60 个交易日、或平均持仓不足 3 只的读数不参与选择，仍留在记录里。有效读数沿路径回传。

选谁。`score = tanh(own_q / 0.05) + c_puct · φ · P · sqrt(N_parent) / (1 + N_child)`，`c_puct` 取 1.0，`φ = 1 − 已用/总额度`，先验 `P = 1/k`。5 个百分点的年化超额映射到 0.76，10 个百分点到 0.96，探索项与它同量级。额度默认 72，冒烟用 20。额度耗尽、树无可扩展叶、被页面叫停、节点数到 200，四种收场都写进 `exit_reason`。

一次运行只有一个评测窗口，因子评测与策略回测共用（默认 2020-01-01 至 2024-12-31，`--eval-start` 与 `--eval-end` 可改）。真正打分的是它与缓存交易日的交集，请求、生效、是否截断三样一起落盘，截断时报告第一条明说每个 Q 描述的是生效窗口。

因子门槛共十道，按家族从基准池校准。当前只启用 `coverage` 与 `observations`，其余八道在 `gate_policy.py` 里临时停用，理由逐条写在文件开头，有按窗口长度重标的，也有按操作者判断先不拦的。停用的门槛照算，结论写进 `skipped_gates`。清空 `TEMPORARY_DISABLED_GATES` 与 `TEMPORARY_STANDARD_OVERRIDES` 即恢复十道。模型调用受一轮 200 次、单次 300 秒的护栏约束，同一提示词按内容哈希落缓存。

## 安装与数据

Python 3.10 以上。`pip install -e ".[test]"` 装包并注册控制台入口，`.env` 从 `.env.example` 复制，至少填 `GFAGENT_DEEPSEEK_API_KEY`。

搜索读本地缓存 `git_ignore_folder/gf_quant/search_cache/`，`manifest.json` 记着区间与标的。本机这份是 60 只成分股、2020-01-02 至 2024-12-31，价量、估值、三张财务报表与行业中分类都在，直接就能跑。重建或扩宽用 `python scripts/prepare_search_cache.py`，它要 rqdatac 的许可（环境变量 `RQDATAC_USER`、`RQDATAC_PASSWORD`、`RQDATAC_ADDR`，或本机已装的 licence），先 `--probe` 验配额；`rqdatac` 不在 `requirements.txt` 里。

`.env.example` 中的 `GF_DATA_*` 只服务远端：两条远端循环、远端 worker、基准校准。广发数据机当前不可达，这些命令在这台机器上跑不通，本地搜索不依赖它。

## 入口

一次搜索：

```powershell
python -m rdagent.app.gf_rd_loop.search --credits 20
```

默认 72。`--no-agent-chain` 换成声明因子集，完全不调模型；`--data-root test --run-name <名字>` 写到 `git_ignore_folder/gf_quant/search_test/<名字>`，不碰生产路径；`--cache-root` 指别的缓存；`--fresh-tree` 丢开旧树重开；`--report` 另存一份 JSON 摘要。

本机实测的一次机械运行（6 个额度、不碰模型、用已有缓存）约 25 秒跑完，7 个节点，额度用尽：

```powershell
python -m rdagent.app.gf_rd_loop.search --credits 6 --no-agent-chain `
  --data-root test --run-name readme_smoke `
  --cache-root git_ignore_folder\gf_quant\search_cache
```

产物在 run 目录的 `sidecar/`：`mcts_tree.json` 是树，`mcts_events.jsonl` 是逐事件流水，`report.json` 与 `run_report.md` 是按分支列叶的报告；`work/` 下放这次运行自己的因子登记表。

看运行：

```powershell
python -m rdagent.app.gf_rd_loop.viewer
```

默认 `127.0.0.1:8848`，默认根是生产根，页面列出根下所有 run（生产的、隔离测试的、归档的），选一个看树，正在跑的会跟着长。节点卡片给出边类型、改动摘要、批评原文、两个意见框、指标、因子统计与调仓频率。页面能暂停、继续、停止一次运行。事件字段契约见 `docs/gf_viewer_agent_stream.md`。

两条远端循环走控制台入口，需要数据机与 key：

```powershell
gf-factor-agent factor --loop-n 5
gf-factor-agent strategy --epochs 2 --trials-per-epoch 5
```

控制台只有 `factor` 与 `strategy` 两个子命令，搜索和页面用 `python -m` 起。单条远端请求与基准重校准也是脚本，同样要数据机：

```powershell
python scripts/gf_quant_remote_controller.py --request configs/gf_quant/candidates/price_volume_reversal_20.json --result artifacts/live/pv_reversal_20.json
python scripts/gf_quant_benchmark_controller.py
```

`benchmark_controller` 的 `--skip-remote` 复用已下载的基准摘要，省掉一次远端跑；`scripts/register_gf_live_results.py` 把远端评估结果写进登记表。

## 算子

因子 DSL 有 58 个函数算子，覆盖滚动统计、滚动标准化、滞后、定向财务、双面板、截面变换、稳健变换与逐元素数学，窗口和位移必须是正整数字面量，目录见 `docs/factor_operator_catalog.md`。策略侧有 68 个结构化算子，分信号、选择、约束、加权、调仓执行、风险、评价核查、候选池八组，释义见 `docs/gf_strategy_structured_operators.md`。因子算子在远端 worker 与本地校验器各有一份契约，一致性由 `test/scenarios/gf_quant/test_operators.py` 盯着。

## 文档

- `docs/gf_intuition_tree_plan.md` 提案树改造的完整方案与分阶段验收。
- `docs/gf_strategy_mcts_redesign.md` 一条搜索链从直觉到报告的逐段说明，与实现对齐。
- `docs/gf_intuition_tree_validation.md` 各期验收台账，写明哪条已有测试钉住、哪条还没在真实运行中演示。
- `docs/engineering_pitfalls.md` 踩过的九个坑与各自的重现判据。
- `docs/factor_operator_catalog.md`、`docs/gf_strategy_structured_operators.md` 两套算子目录。
- `docs/gf_viewer_agent_stream.md` 界面读的 journal 事件契约。
- `docs/gf_benchmark_calibration.md` 家族门槛的校准口径与数值。
- `docs/gf_strategy_agent_design.md` 双时间尺度 epoch 层（对照路径）的设计。
- `docs/gf_intuition_m2b_i_notes.md` 直觉、查重、记忆库三块的模块与接口。
- `docs/strategy_operators_logs.md` 策略层本地与 worker 两端的实现差异清单。
- `docs/basic_fundamental_factors.md` 米筐财务因子清单与公式。
- `docs/mcts_proposals_first_round_review.md`、`docs/mcts_successful_1round_tree.md`、`docs/gf_price_volume_factor_families.md` 真实运行留下的记录：首轮 39 条提案明细、一次成功运行的树、105 条价量提案的表达式与自述。
- `docs/广发因子智能体v1-产品视角业务说明.html` 产品视角的业务说明。

## 目录

- `rdagent/scenarios/gf_quant/strategy/search/` — 引擎、树、journal、提案源、本地评测器。
- `rdagent/scenarios/gf_quant/strategy/search/viewer/` — 服务端、卡片、前端资源。
- `rdagent/scenarios/gf_quant/strategy/` — 策略规格、信号与组合、回测、成本、登记。
- `rdagent/scenarios/gf_quant/` — 因子侧：DSL 校验、评测、登记表、门槛口径。
- `rdagent/app/gf_rd_loop/` — 四个入口模块与 LLM 后端接线，控制台命令在 `rdagent/app/cli.py`。
- `scripts/` — 远端 worker、控制器、缓存构建；`configs/` — 家族标准与两个候选配置。
- `git_ignore_folder/gf_quant/` — 运行落盘：`search_cache/`、`search_sidecar/`、`search_test/`、`intuition_memory/`，及每个运行目录下的 `sidecar/` 与 `work/`。

## 测试

```powershell
python -m pytest test/scenarios/gf_quant -q
```

慢用例带 `slow` 标记，`-m "not slow"` 跳过；跑单个文件直接给路径。

评估结果只用于研究筛选，不代表收益承诺。
