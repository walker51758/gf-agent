# GF 量化搜索的工程陷阱

行号对应提交 `0d6512f` 的代码。

## 一、评测窗口：请求的区间和打分的区间不是同一个

### 症状

报告写着评测期 `2020-01-01..2024-12-31`，同一份策略换个日子重跑，Q 差一点对不上；因子统计里的观测天数小于窗口内的交易日数，前几个月像是凭空消失。

### 根因

窗口常量是写死的字面量（`factor_eval.py:71-72`），缓存能服务到哪一天是另一回事。早期代码把「请求」直接当「事实」：拿请求区间去切面板，缓存里没有的日期被 `dropna` 吃掉，剩多少天就按多少天年化，于是「评测期」这个标签和数字脱钩。暖机是同一个坑的另一面——`build_panels` 必须用整段缓存历史算滚动窗口，再切到决策日（`evaluator.py:279-292`、`runner.py:761-764`）；反过来先切后算，60 日因子的第一个有效截面落在评测期开始之后一个季度，节点被一段与它无关的空窗判分。

### 现在的做法

`effective_window()` 取请求与缓存交易日的交集（`factor_eval.py:77-101`），交集为空直接抛 `ValueError`，不返回零宽窗口。请求、生效、是否截断三样一起落盘（`runner.py:173-180`），截断时报告第一条就写明「every Q in this run describes the effective window, not the request」（`runner.py:786-791`）。暖机由 `settings_for_cache` 定成 `warmup_days=130`、`label_horizon=5`（`factor_eval.py:308-312`），算不出截面的调仓日整条丢弃、不补值（`evaluator.py:196-213`）——补出来的暖机是用假数据驱动真仓位。

实测生产缓存：价格覆盖 `2020-09-21..2026-09-18`，1,454 个交易日；请求 `2020-01-01..2024-12-31`，生效 `2020-09-21..2024-12-31`。日历天数从 1,827 掉到 1,563，前面 264 天没有价格，真正能打分的交易日 1,037 个。

`effective_window` 只交集交易日，不看字段。缓存里只有 7 个价量文件时，基本面因子一个值都取不到，而 `window_truncated` 可以是 False——它说的是日历，不是字段。

### 怎么快速识别它又回来了

- 报告里 `evaluation_window` 只有一对日期，或 `window_truncated` 为 False 而 `effective_*` 与请求不等。
- 因子统计的观测数小于窗口内交易日数：暖机被算成了评测期的一部分。
- 一行判据：`effective_window(SearchDataCache(cache_root)) != DEFAULT_EVALUATION_WINDOW` 时，报告必须出现那句 note。

## 二、门槛把 Q 清零，整棵树退化成 bonus 竞赛

### 症状

一轮跑完，被评节点几十个，`gate_passed` 全 False、`own_q` 全 0。搜索照常分叉，但那几十次选择由 bonus 和深度项决定，跟策略好坏无关。

### 根因

`has_valid_q` 早期写成 `q_valid > 0 and gate_passed`（`tree.py:259-270` 的注释记的就是这段历史）。门槛回答的是「能不能交付」，被接进了「这个节点值多少」的读数；一个 run 里所有配置都过不了门槛时，整棵树的 Q 全为零，UCT 只剩探索项在工作。第二处混淆让问题更难看出：`q_value` 在 `own_q is None` 时返回 `0.0`（`evaluator.py:83-87`），于是「没算出数」和「算出来是 0」在读者眼里一样。

### 现在的做法

Q 与门槛并列、从不相乘（`evaluator.py:19-23`）。背测算出数就记 `own_q`，门槛失败只写进 `gate_failures` 这个标签（`evaluator.py:425-434`）；只有完全产不出数字时 `own_q` 才是 `None`，缺字段与非有限值都按「没数」处理，不写 0（`evaluator.py:455-479`）。决定这个数能不能进排名的是样本充分性 `measurement_valid`——观测少于 60 天或平均持仓少于 3 只即不可用，字段缺失一律判不可用（`tree.py:68-69`、`:414-429`）。`has_valid_q` 现在是 `q_valid > 0 and measurement_valid`（`tree.py:270`）。

### 实测

口径修正前后各一批，数字取自已归档的 sidecar，只统计真正被评的节点：

- `search_test/round_2223_b24` 与 `round_2223_expanded`：各 72 个被评节点，`gate_passed` 为 0，`q_valid > 0` 也是 0。这两轮的失败文本是 `ValueError: factors have no registered panel: ['amihud_illiq_20']`——Q 为零是「根本没算出数」和「必须过门槛才算数」两件事叠在一起，不能单算门槛的账。反过来也说明，两处故障会互相掩护。
- `round_2223_qualityonly_epoch1`：149 个被评节点，124 个算出 Q，111 个过门槛，13 个有数但没过门槛，`own_q` 从 -0.0576 到 0.0515。
- `round_2223_proposalcheck`：77 个被评、66 个有数、58 个过门槛、8 个有数而没过门槛。
- `viewer_run`：24 个被评、17 个有数、15 个过门槛、2 个有数而没过门槛。

旧规则下，最后这 13 个、8 个、2 个的 Q 会被抹成 0；现在它们进排名，门槛只影响报告里的标记。

### 怎么快速识别它又回来了

- `gate_passed` 少于 `q_valid > 0` 是正常的；`evaluated` 大于 0 而 `q_valid > 0` 为 0，先查 `has_valid_q` 里有没有 `gate_passed`。
- 任意一轮的 `own_q` 取值恰好只有 `0.0`，同一条判据。
- 某个节点有回测指标却没有 Q，看它的 `error` 字段：非空就是没算出数，不是门槛压的。

## 三、两个注册表，同一种身份冲突

### 症状

改了因子的表达式、名字没动，注册时抛 `sqlite3.IntegrityError: UNIQUE constraint failed: factors.name`；或者反过来，同名在库里只有一行，新版本把旧的覆盖掉，历史结果指不回去。

### 根因

身份键换了，约束没跟着撤。因子身份现在是 `(name, expression)` 的哈希（`registry.py:152-156`，唯一取值处是 `service.py:439`），写入的冲突键也换成了 `factor_id`（`registry.py:98`），但建表语句里 `name TEXT NOT NULL UNIQUE` 还在（`registry.py:51`）。`CREATE TABLE IF NOT EXISTS` 不改已存在的库，所以这条约束在老库和新库里都活着。策略那边刻意是另一张表、另一个文件（`strategy/registry.py:1-8`），形状一样：`strategy_id` 按哈希（`:169`），`name` 同样 UNIQUE（`:59`）——只修一边，另一个还留着同一个洞。

### 现在的做法

一半。`factor_id` 已按 `(name, expression)` 版本化，同名不同表达式得到两个 id，`upsert` 走 `ON CONFLICT(factor_id)` 能就地更新同一版本。但 `name` 的 UNIQUE 仍在 schema 里，同名新表达式照样撞。要真版本化，得撤掉那条约束，或把名字拆成显示名加版本号，这一步没做。

### 实测

探针对同名 `momentum_20`、表达式分别取 20 日与 60 日均值：两个 id 不同（`gf_3c2732f717b641b5` 与 `gf_2261260a3d7e6c7a`），第二次写入抛 `IntegrityError: UNIQUE constraint failed: factors.name`，库里仍是 1 行。

### 怎么快速识别它又回来了

- `sqlite3 .schema factors` 里还能看到 `name TEXT NOT NULL UNIQUE`。
- `SELECT name, COUNT(*) FROM factors GROUP BY name HAVING COUNT(*) > 1` 恒为空——不是没有重名，是重名写不进来。
- 拿同名不同表达式的两条记录连续 `upsert` 一次，抛 `IntegrityError` 就是它。
