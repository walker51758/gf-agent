# GF 量化搜索的工程陷阱

行号对应 `feat/intuition-proposal-tree` 上本次注册表改动之后的代码。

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

改了因子的表达式、名字没动，注册时抛 `sqlite3.IntegrityError: UNIQUE constraint failed: factors.name`——报错里的约束是 `name`，而代码以为自己按 `factor_id` 写入。策略表同一个形状，同一个错。

### 根因

身份键换了，表上的约束没跟着撤。因子身份是 `(name, expression)` 的哈希，策略身份是 `(name, spec)` 的哈希（`registry.py:194`、`strategy/registry.py:207`），写入的冲突键也早就换成了 `factor_id` / `strategy_id`；但两张表建表时都写着 `name TEXT NOT NULL UNIQUE`。插入先撞 `name` 的唯一索引，`ON CONFLICT(factor_id)` 根本没机会生效。`CREATE TABLE IF NOT EXISTS` 只保证表存在，不修改已有表的定义，所以老库会一直带着这条约束，光改建表语句治不了。

### 现在的做法

两张表的 `name` 都不带唯一约束（`registry.py:26`、`strategy/registry.py:31`），身份只认哈希 id：同名不同表达式是两个 id、两行并存；同名同表达式再写一次落到 `ON CONFLICT(<id>)`，就地更新而不是插第二行。

老库不用手动处理。构造注册表时会检测 `name` 上的唯一索引，发现就重建表搬数据（`registry.py:79`、`strategy/registry.py:91`），两个表走同一个助手（`sqlite_migration.py:54`）。SQLite 没有 `ALTER TABLE ... DROP CONSTRAINT`，所以是「建新表 → 按列拷行 → 校验行数 → 删旧表 → 改名」。拷贝前后比对行数（`sqlite_migration.py:99`），不一致就回滚并抛 `RegistryMigrationError`；重建后再跑 `PRAGMA foreign_key_check`，`dedup_of` 悬空的库同样回滚，宁可失败也不留半张表。约束已经不在时直接返回、不写数据，所以每次构造都可以放心调用。

迁移后的表与新库逐字相同：两边共用同一份列定义常量，测试里有一条专门比对括号内的定义体。

`get_by_name` 的语义跟着变了。名字不再唯一，它返回最近更新的那一行（`registry.py:162`、`strategy/registry.py:181`），按名字问的调用方拿到的仍是这个名字当前的状态。

### 实测

迁移前，探针对同名 `momentum_20` 的两条表达式（20 日与 60 日均值）写入第二条时抛 `IntegrityError: UNIQUE constraint failed: factors.name`，库里 1 行。现在同样的两步写入，两个 id（`gf_3c2732f717b641b5` 与 `gf_2261260a3d7e6c7a`）都在，`list()` 返回 2 行。

真实归档库副本（`search_archive_2223_budget12` 下那份 `factor_registry.sqlite`）：迁移前 53 行且带唯一约束，迁移后仍是 53 行、逐行内容一致、约束消失。

### 怎么快速识别它又回来了

- `sqlite3 .schema factors` 里又出现 `name TEXT NOT NULL UNIQUE`。
- `SELECT name, COUNT(*) FROM factors GROUP BY name HAVING COUNT(*) > 1` 返回空——这条查询现在本来就该有结果，空说明版本化没生效。
- 同名不同表达式连续 `upsert` 一次，抛 `IntegrityError` 就是它。

### 已知限制

- 并发首次打开同一个旧库：重建走 `BEGIN IMMEDIATE`，两个进程不会同时改；后到者拿到锁后可能再重建一次，行不会丢，只是白做一遍。等锁超时会抛 `database is locked`，重开一次即可。这一条没有实测。
- 数据库必须可写。只读介质上打开旧库会在重建时报错，不会退化成「只读也能用」。
- 重建失败一律抛 `RegistryMigrationError`，不回退到「同名加版本后缀」的临时方案：改名会污染身份，宁可失败让人看见。
- **迁移后的表与全新表，列定义逐字相同，`sqlite_master` 里的整句 DDL 却不同。** `ALTER TABLE ... RENAME TO` 会给表名重新加上引号，正文还会多一层换行，所以 `SELECT sql FROM sqlite_master` 直接比字符串必然不等。要比对就只比括号里的定义体（把空白归一化后再比），别比整句——这条曾经让一条本该通过的漂移检查误报。
- **老表缺少新 schema 要求、且 `NOT NULL` 又没有默认值的列时，库会一直打不开。** 这种形态下迁移不会硬塞一个值（那等于凭空写数据），而是比对列集合后直接抛错、回滚，一行不丢，缺的列名写进错误文本（`factors: the legacy table has no created_at (NOT NULL, no default); cannot migrate without inventing values`）。后果是每次构造注册表都在同一处抬错，直到有人补上这一列或显式放弃迁移——这点与其它失败不同，它不会自愈。

## 四、变异扫查本身也会骗人

变异测试的结论是「这条断言守住了这段行为」，而这个结论只由扫查给出。扫查自己错了，红和绿都会长得像真的：假绿看得见（清单大面积为绿），假红正好长成想要的结果。三种形态都踩过，判据与拦法都在 `scripts/gf_mutation_sweep.py`（提交 `5429010`，下面行号对应该版）。

### 形态一：把「没跑起来」判成红

症状：一批变异全报「测试抓住了」，改的却是一段没人调用的代码；手工把同一处改坏，测试照样绿。

怎么发现的：`_node_under_base()` 对 `test_x.py::test_y` 与 `test/scenarios/gf_quant/test_x.py::test_y` 两种写法都加了一次目录前缀，第二种变成 `test/scenarios/gf_quant/test/scenarios/gf_quant/...`，pytest 退出 4（usage error，文件不存在），而判定只问「退出码非零吗」。于是「测试没跑」被读成「断言失败」。

现在怎么拦：判据只认 `PYTEST_FAILED = 1`（`:177`），`_run_one()` 里 2/3/4/5 一律记 `invalid`（`:278`），汇总里 invalid 非零即返回失败，不再混进 guarded。另加两条自检（`_self_check()`，`:197`）：空白变异必须 `survived`，不存在的 node 必须 `invalid`，任一不符整个扫查以退出码 3 结束——扫查先证明自己能分辨这两件事，再谈它报的红。

### 形态二：副本从工作区拷

症状：一条与在测变异无关的测试恒定变红，其余条目读成绿；或者整份清单读成绿而单独跑一定变红。

怎么发现的：副本曾用 `shutil.copytree(ROOT, ...)` 造，工作区里任何未提交的东西都会跟着进副本。那段时间工作区里躺着一条被外部杀掉的残留变异（`agent_source.py` 里一行带 `# mutation` 的改动），它一旦在副本生成之前落在工作区，副本必然带着它，一条链路测试因此恒定失败并被记成「这条变异被抓到了」。残留本身是靠 `git hash-object <path>` 对 `git rev-parse HEAD:<path>` 逐字比对发现的：工作区与 `HEAD` 的 blob 不一致就是它。

现在怎么拦：副本只从 `git archive <sha>` 取（`_archive_copy()`，`:95`），sha 默认 `HEAD` 并打印在头部；工作区与所扫提交不一致时直接拒绝运行（`_dirty_paths()`，`:87`），只有 `docs/gf_intuition_tree_plan.md` 与显式 `--allow-dirty` 的路径豁免，且每个豁免项打在头部。归档出来的文件是 CRLF，副本统一归一成 LF，否则带 `\n` 的锚点一条也匹配不上（这一条曾让四条变异报 SKIP）。

### 形态三：`副本 / 绝对路径` 还是绝对路径

症状：整份清单读成绿，同一个变异单独跑却一定变红。

怎么发现的：`m3.py`、`m4.py` 曾把仓库根写成 `ROOT = Path(r"D:\BigFiles\gf-agent")`，条目里的路径都是绝对路径。旧版 `_relative()` 在 `relative_to(ROOT)` 失败时 `return resolved`，把绝对路径原样交出去，而 `Path(base) / Path("D:/...")` 的结果就是 `D:/...`——变异落到真仓库，pytest 在副本里跑，条目必然读成绿。那一次 28 条绿全部落在这两份把根写死的清单上。用带打印的旧脚本复现到过：`MUTATED D:\BigFiles\gf-agent\rdagent\...\report.py new_present 1 ... cwd ...\gf_mutation_copy_...`，紧跟一条 `[GREEN]`。同一条变异在归档副本上稳定报红。

现在怎么拦：清单从 `__file__` 推根（`<repo>/scripts/mutations/<name>.py` 往上三级），拷到哪里就以哪里为根；`_relative()` 映射不回根直接退出（`:136`，抛在 `:149`）；`_run_one()` 再断言写目标 `is_relative_to(base)`，不满足就中止（`:238-240`）；还原后逐字节比对原文件，不一致也中止（`:275`），免得后面的条目跑在已被改坏的代码上。

### 怎么快速识别它又回来了

- 头部没有 `archive: <sha>` 那行，或者某次扫查的 `invalid` 不是 0。
- 大片 survived、只有一两条红：先把那条红的测试放到未变异的副本上单独跑一次，绿了就说明红是污染给的。
- 清单里出现绝对路径。一行判据：`Path(path).resolve().is_relative_to(Path(__file__).resolve().parents[2])` 必须为真。
- 扫查期间工作区出现 `# mutation` 注释：写目标越界了，立刻比对 `git diff HEAD --name-only`。

### 残留限制：副本里的 `rdagent` 仍然是命名空间包

副本只从提交抽出，但 `rdagent` 不是普通包：`import rdagent` 之后，`rdagent.__path__` 里除了副本目录，仍然挂着工作区目录和 editable 安装的 finder，实测形如 `['<副本>\rdagent', 'D:\BigFiles\gf-agent\rdagent', '__editable__.gf_factor_agent-0.1.0.finder.__path_hook__']`。查找顺序偏向副本，所以只要被测模块在副本里存在，量到的就是副本那一份，测量成立——这是这套扫查现在还能用的前提。

口子在一个「工作区有、所扫提交没有」的模块上：未跟踪文件，或者提交之后才新增的文件，只存在于工作区，导入就落到工作区那份。默认的脏工作区拦截挡住了它——`_dirty_paths()`（`:87`）把未跟踪文件也列进拒绝清单（`git ls-files --others --exclude-standard`），只要工作区与提交不一致就直接不跑。**`--allow-dirty` 会重新打开这个口子**：被豁免的路径不再进拒绝清单，而它引用的、只在工作区存在的模块仍可能被导入，于是测量对象里混进了一份提交里没有的代码。所以这个开关只该用来豁免不参与被测代码的路径（例如正在编辑的扫查脚本本身），不要用它放行产品代码。

## 五、注册表里有因子，策略侧说没有面板

### 症状

因子侧的注册表里有这个因子，因子评价也给出了 RankIC；策略侧节点的指标却是空的，`gate_failures` 里是 `ValueError: factors have no registered panel: ['amihud_illiq_20']`，`own_q` 跟着是 null。

### 根因

策略侧评价器启动时只注册了代码里写死的声明因子（`runner.py:881-888`）。因子侧把新因子写进注册表和 artifact，两半之间没有接线，评价器手里的面板集合与注册表的行是两套东西。注册表有一行，不等于回测能读到这张面板。

### 现在的做法

`LocalBacktestEvaluator.ensure_registered()` 在每次回测前把候选里未注册的名字按 registry 的 `artifact_path` 载入（`evaluator.py:247-288`），`__call__` 第一件事就是调它（`evaluator.py:341-346`）。载入的是因子阶段已经写盘、过了闸门的 artifact，不在策略侧重算表达式（`panel_source.py:12-29`）；`FactorPanelSource` 先查 registry，再按清洗后的名字查 artifact 目录（`panel_source.py:81-160`），runner 把它挂到 evaluator 上（`runner.py:919-923`）。解析不到的名字记进 `_panel_errors`，错误文本带上试过的路径与 registry 是否认识它（`evaluator.py:274-285`、`:347-355`）。

### 怎么快速识别它又回来了

- 新因子第一次进树，`gate_failures` 出现 `no registered panel` 就是接线断了，不是因子不好。
- 这条消息对「刚提出、还没经过因子阶段」也是正常状态：先看 registry 有没有那行、`artifact_path` 在不在，再判断是缺接线还是缺一次因子评价。

## 六、「机械运行」不等于不调模型

### 症状

想要一次纯记账的对照，命令里加了 `--no-proposals`，跑完 `llm` 段 calls 不是 0，账单上仍有模型调用。

### 根因

`--no-proposals` 只关 `auto_wire_proposals`（`search.py:219`），影响的是因子提案引擎与策略提案引擎的装配（`runner.py:910-933`）。`agent_chain` 是另一个开关且默认开（`search.py:114-123`）；`proposals is None` 而 `agent_chain` 为真时，照样解析后端、起直觉／查重／因子／批评四个智能体（`runner.py:958-1038`）。

### 现在的做法

要一轮完全不碰模型，用 `--no-agent-chain`。此时 `proposals` 落到 `DeclaredProposalSource`，notes 里写「proposal source: declared factor sets (the agent chain is switched off)」（`runner.py:1038-1040`）。`--no-proposals` 保持原义：别把因子提案接进注册表（`runner.py:1041-1047`）。

### 怎么快速识别它又回来了

- 跑之前看命令里有没有 `--no-agent-chain`。
- 跑之后看 `llm` 段：机械运行时 `calls` 是 `null` 而不是 0——没有护栏就没有计数，reason 写着这一轮没起 agent 链；把它读成「调用了 0 次」是把「没量」当成「量过」（`runner.py:957`、`report.py:873-880`）。

## 七、同一节点第二次扩展给出同一批提案

### 症状

开 `--widen-cap 1` 做对照，第二批子节点的 `config_hash` 与第一批逐一相同；回测大量命中缓存，额度几乎没花；`arm` 段的 `widen_decisions` 有数，树却没长出新配置。

### 根因

`DeclaredProposalSource` 按「这个节点还没用过的声明因子」出题，按名字顺序取前 k 个（`runner.py:598-622`）。节点的因子集没变，同一个问题就得到同一份答案；`config_hash` 只由因子集与三个 spec 决定（`engine.py:637-644`），第二批与第一批同 hash，`simulate` 直接回放、不扣额度（`engine.py:1278-1281`）。

### 现在的做法

这条源只用来让没有模型的搜索跑通记账（`runner.py:548-563`），宽扩展的对照不能拿它做。第二臂要问的是「同一个岔口再要一批，会不会给出不同方案」，只有 agent 链按批评重新出题才成立；所以宽扩展 AB 必须开 agent 链跑，声明源跑出来的 arm 段只能证明候选进得了比较。

### 怎么快速识别它又回来了

- 对比两批子节点的 `config_hash`，相同就是它。
- 同一次运行的 `cache_hits` 接近被评节点数（`runner.py:1151`），说明大半配置走的是回放。
- `widen_decisions > 0` 而节点数没有相应增长，同一条判据。

## 八、run_id 铸了两次

### 症状

直觉库里这一轮的草稿按 `run_id` 过滤返回空；sidecar 与 journal 里的 id 和表里那批行对不上。

### 根因

id 曾在两处各铸一次：智能体链拿到一个，sidecar 写另一个，表被盖上一个没有任何文件命名的 id，「这一轮」于是翻不出来（`runner.py:943-949` 的注释记着这段历史）。

### 现在的做法

只在 `run_search` 入口铸一次，链、sidecar、journal 共用（`runner.py:950`、`:1017`、`:1080`）；每条事件都带这个 id（`journal.py:154-178`）。收尾时读回刚写的 sidecar，`run_id` 或 `runs_completed` 不符就抛（`runner.py:1217-1225`）。续跑时旧文件保留原 id，新一轮再铸新的。

### 怎么快速识别它又回来了

- 用报告里的 `run_id` 查 `SELECT COUNT(*) FROM intuitions WHERE run_id = ?`，为 0 就是这一类。
- 比 journal 首条的 `run_id` 与 sidecar 的 `run_id`，不等就是又铸了两次。

## 九、计数类读数必须与分母对齐

### 症状

决策率贴着 0 或 1，兄弟 Q 极差大得不合常理；同一份 journal 两个人算，数不一样。

### 根因

几种不同性质的事件若共用一个分母，读数就会算坏：宽扩展那一行带着岔口自己的 Q 参加兄弟比较，会把「选中更好的孩子」算成没选中；平局若按「不低于」判就会算成选中；候选表被截断后仍按残缺列表认「最好的兄弟」；一个子节点都没选中的拒绝事件（`chosen` 为空）被算成一次决策。

### 现在的做法

`_decisions()` 一次把口径定死（`readings.py:109-174`）：只有 `chosen` 非空的 `select` 事件算决策；`widen` 单独计数并从决策率与极差里剔除（`readings.py:143-145`）；`candidates_truncated` 的跳过；参与比较的只有非终态兄弟，少于两个跳过；有兄弟没有 Q 的跳过。平局按严格大于判负，同一个值只从列表里删一份（`readings.py:228-245`）。每一类单独记数并写进 `basis` 的 `excluded` 尾巴（`readings.py:130`、`:177-190`），分母仍是这一轮全部 `select` 事件（`readings.py:239-242`）。

journal 侧候选表最多留 64 行，超出打 `candidates_truncated`（`journal.py:81`、`:219-225`），读到就该把这一跳排除，不按残缺列表算。

### 怎么快速识别它又回来了

- `readings` 的 `basis` 出现 `0 of N select events` 而 N 很大，先看 `excluded` 的五类计数。
- 决策率与兄弟极差两个 `basis` 里的决策数必须相等，不等就是其中一条又自己定了一套口径。
