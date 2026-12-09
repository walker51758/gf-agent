# 观察界面：智能体对话与分数决策

界面要回答两件事：每个分支上五个智能体各说了什么，以及搜索凭什么分数走到下一个节点。数据全部来自 journal，页面不重算。

## 一、journal 新增事件：`agent`

一条事件记一次智能体发言。`seq` 由 journal 分配，同一线程内按 `seq` 递增即为对话顺序。

```json
{
  "seq": 12,
  "t": 1792688082.09,
  "run_id": "search_5e8f198dbdfa",
  "event": "agent",
  "agent": "intuition | novelty | factor | strategy",
  "phase": "draft | judge | rewrite | propose | screen | repair | design | refuse",
  "thread": "round | int:<intuition_id> | node:<node_id>",
  "intuition_id": "int_57fd03bef335",
  "node_id": null,
  "title": "5 intuitions drafted",
  "status": "ok | partial | refused | error",
  "payload": {}
}
```

- `thread` 是分组键。`round` 是整轮的开场（五个直觉一起生成、一起判重）；`int:<id>` 是一个直觉从草稿到根节点的链条；`node:<id>` 是某个已存在节点上的一次扩展（批评 + 改动方案）。
- `intuition_id` / `node_id` 可以为空，但至少一个用于把事件挂回树；唯一的例外是整轮开场那两条，它们两个都空，靠 `thread=round` 分组。
- `title` 是一行摘要，给时间线用；完整内容在 `payload`，不做截断。
- 批评不新增事件：已有的 `critique` 事件就是批评智能体的发言，前端把它并进同一线程（`thread = node:<node_id>`）。

### 1.1 直觉（`agent=intuition`, `phase=draft`, `thread=round`）

`drafts` 的每一条是 `Intuition.as_payload()` 的逐字段输出，17 个键：

```json
{"requested": 5, "returned": 4,
 "drafts": [{"intuition_id": "...", "title": "...", "thesis": "...", "mechanism": "...",
             "mechanism_tags": ["..."], "signal_source": "...", "signal_horizon_days": 60,
             "universe": "全部 A 股", "direction": "long_high", "failure_mode": "...",
             "status": "proposed", "verdict": "novel | duplicate", "nearest_id": "",
             "steer": "", "reason": "", "rewritten": false, "extra_tags": []}],
 "error": ""}
```

`status` 到 `reason` 是查重写回草稿的判定：刚生成时是 `proposed` / `novel` / 空串，判重之后带着结论。`rewritten=true` 表示这条草稿本身是某次重写的产物；`extra_tags` 是参考标签表之外的机制族，原样记录、不做归并。

### 1.2 查重（`agent=novelty`）

`phase=judge`，`thread=round`：

```json
{"judged": [{"intuition_id": "...", "title": "...", "verdict": "novel | duplicate",
             "nearest_id": "...", "reason": "...", "steer": "..."}],
 "counts": {"novel": 3, "duplicate": 2}}
```

`phase=rewrite`，`thread=int:<新草稿 id>`：每一条重写一行。

```json
{"original": {"intuition_id": "...", "title": "..."},
 "reason": "为什么判重", "steer": "建议转向",
 "rewritten": {"intuition_id": "...", "title": "...", "...": "与 1.1 同：Intuition.as_payload() 的 17 个键"},
 "verdict": "novel | duplicate",
 "dropped": false}
```

`phase=refuse`：重写没有产出可用草稿，`payload={"original": {...}, "reason": "...", "dropped": true}`。

### 1.3 因子（`agent=factor`）

`phase=propose`，`thread=int:<id>` 或 `node:<id>`：

```json
{"mode": "root | sets", "requested": 6, "returned": 2, "set_count": 1,
 "sets": [{"index": 0, "drafts": [{"name": "...", "family": "fundamental", "expression": "...",
                                   "hypothesis": "...", "intuition_id": "..."}]}],
 "directive": "批评的因子意见框原文，根节点为空串"}
```

`requested` 与 `returned` 数的都是**因子条数**：根节点按 `factors_per_root` 要，扩展按方案数要，回答一律按条数报。`set_count` 单独给方案个数（`mode=root` 时是 0 或 1）。两个计数同单位，一行才能读成“要 6 个、给了 2 个”。

`drafts` 的每一条是 `FactorDraft.as_payload()`。因子的方向不单列字段，符号写在表达式里。

`phase=screen`：一个方案一条事件，紧跟在它自己的数据校验之后、该方案的策略设计之前。联合改动因此读作 `propose → screen(0) → design(0) → screen(1) → design(1)`。

```json
{"sets": [{"index": 0,
           "verdicts": [{"name": "...", "expression": "...", "family": "...",
                         "status": "data_available | expression_unparseable | field_not_in_cache | not_registered | evaluation_failed",
                         "reason": "", "data_available": true,
                         "rank_ic": 0.019, "rank_icir": 0.137, "coverage": 0.93, "turnover": 0.021,
                         "gate_status": "...", "gate_failures": [], "gate_skipped": []}],
           "kept": ["..."], "dropped": ["..."],
           "rebound": true, "refusal": ""}]}
```

**通过与否看 `data_available`，不看 `status`。** `status` 是数据校验这一层自己的读数，五个取值分别说清为什么算不出来；`data_available` 才是布尔结论。`rank_ic` 不参与判断，跟着结论一起进报告。

`gate_status` / `gate_failures` / `gate_skipped` 是因子门槛（收益口径）的判定，由受理服务写入：`gate_status` 取受理记录的状态（`accepted` / `rejected` / `duplicate`），和上面因子校验的 `status` 不是一套词，两处都叫 status 是历史原因。搜索只按数据可得性筛，这三个字段只进报告与批评，任何分支都不读——所以一个 `gate_status=rejected` 的因子照样可以是 `data_available=true`。

`rebound` 表示这套因子已经落到节点的策略结构上；`refusal` 非空表示这套方案没走成（换结构失败、或与节点自己的因子集相同），此时该条的 `status` 是 `partial`，不会是 `ok`。`kept` / `dropped` 在页面上按名字逐个列出——只给两个计数，读者看不出活下来的是哪一个因子。

`phase=repair`：一次重写补救，写在该方案的 `screen` **之前**——补救发生在校验内部，再由校验给出这一套的结论。

```json
{"attempt": 1, "refused": ["..."],
 "rewritten": [{"name": "...", "status": "data_available | ...", "reason": ""}],
 "dropped": ["..."], "note": "可选，补救失败时的说明"}
```

`phase=refuse`：整套因子方案被拒，`payload={"layer": "factor_set", "reason": "...", "directive": "...", "index": 0}`。`index` 只在这条拒绝针对某一套方案时才出现；`layer` 是拒绝发生在哪一层，因子侧目前只有 `factor_set`。

### 1.4 策略（`agent=strategy`, `phase=design | refuse`）

```json
{"index": 0, "name": "a_qcashmargin_12", "hypothesis": "...", "rule": "",
 "factor_names": ["..."],
 "composition": {"top_n": 12, "weighting": "equal", "weight_cap": null},
 "signal": {"transform": null, "transform_scale": 1.0, "transform_shift": 0.0,
            "winsorize_lower": 0.01, "winsorize_upper": 0.99, "...": "完整键见 SignalSpec.as_payload()"},
 "gating": null,
 "rebalance_frequency": "monthly", "frequency_note": "",
 "directive": "批评的策略意见框原文，根节点为空串"}
```

`composition` / `signal` / `gating` 三个字段是各自 spec 的 `as_payload()`，键随启用的开关增减，不在本文件里另列一份。没有门槛层时 `gating` 是 `null`：空的 `GatingSpec` 编码为 `null` 而不是 `{}`，“没有门槛层”和“空的门槛”不是一回事。

`signal.transform` 只在启用单调变换时非空（`linear` / `log` / `signed_log` / `sqrt`）；横截面百分位排名是流程本身的一步，不写在这个字段里，所以常见值是 `null`。

`phase=refuse`：`{"layer": "strategy | joint", "index": 0, "reason": "为什么这个方案作废", "directive": "..."}`。`layer=joint` 是联合改动里策略那一半没做出来——因子方案本身可能是好的，只是没配上策略。

### 1.5 发言与提案的对应：渲染层拼接，不新增字段

智能体先说话，扩展的 `proposal` 事件后写。所以一条发言不可能自带自己的结局，页面按 `node_id` 把两边的记录对起来：发言事件与 `proposal` 事件都带 `node_id`，同一节点上若有多次 `proposal`（重新扩展），取最后一条。

`proposal` 事件的形状就是 `node_id / kind / offered / accepted / refusals`（见 `journal.py` 的 `emit_proposal`）。页面据此在发言卡片上给一行关系：

- `proposal` 段：`N offered`；当 `accepted` 与 `offered` 不等时补 `· M accepted`；`refusals` 非空时补 `· K refused`。相等的两个数只写一次——“3 offered · 3 accepted”是一个不携带读数的标签。
- `tree` 段：该节点的树上结局，只从事件里读，不推断。`evaluate` 事件给出 `evaluated` 与 `gate passed / gate failed`；节点有 `expand` 记录则补 `expanded`；`skip` 事件给出 `skipped: <reason>`；一条都没有则写 `not evaluated yet`。

对不上的情形一律写少不写多：没有 `proposal` 事件就只画 `tree` 段；`node_id` 为空（整轮开场、根节点生产阶段的发言）两段都不画；节点不在日志里时，发言行上的节点标签画成不可点的灰字。

`critique` 事件里的 `offered`（这次扩展随后向智能体要了几个候选）也画在批评卡上，写作 `asked for N candidates`；旧日志没有这个字段时不补任何标签。

## 二、页面结构

顶栏和树上原有的信息不动。观察区横跨全宽，位置在运行栏与回放控制之下、树之上；五个页签，第一个是日志，也是页面打开时看到的那一个。

### 2.1 Log：运行过程的时间线

journal 记了这次运行的全部过程，树只记了它长成什么样。日志把前者按 `seq` 从早到晚排成一条时间线：每条记录一行，序号、时刻、阶段、事件名、节点 id、标题、摘要；点开才见证据。默认视图只有一行，正文、表格和原始记录都在第一次展开时才建出来——一次运行几百条记录，全部预先建好会把页面拖垮。

阶段五个：`run`（运行开始、结束、检查点、暂停与恢复）、`think`（智能体发言与批评）、`propose`（提案与跳过）、`choose`（选择与扩展）、`measure`（测量与回传）。严重程度四档：`info`、`notice`、`warn`、`error`。筛选条上四个问题互相独立：阶段、声音、严重程度、节点 id（子串匹配）；四个都留空就是全部。

日志上方是这次运行自己的情况，全部从事件里读，所以在回放游标上同样成立：run id、额度（本次预算、此前已花、结转进来的节点数）、universe、seed、三个窗口（评估窗口、生效窗口、计分窗口）、窗口是否被截断、backend、`q_scale`、`c_puct`。运行已结束时再补实际花掉的额度、剩余、未花完的额度、phi、退出原因、最好节点、写出的检查点次数，以及检查点的设置（是否开着、多久写一次）。

各事件给出什么：

- `run_start` / `run_end`：额度、窗口、种子、backend、搜索参数；结束时补退出原因、各类额度、检查点。
- `state`：检查点设置、暂停、恢复、停止。`state=checkpoint` 记的是设置，不是已经落盘的检查点：它写明检查点是否开着、多久写一次；真正写了几次由 `run_end` 的 `checkpoints_written` 说。间隔为 1 表示每完成一次评估就写一次（评估命中缓存、没有花额度也算一次），大于 1 才是每记满 N 点额度写一次。
- `agent`：发言摘要、角色、阶段、状态、所问与所回的数量；被拒的方案逐条写出是哪一层、为什么。
- `critique`：诊断、信心、点了哪几个框、要了几个候选；证据、必须保留、两个意见框各自成段。
- `proposal`：给了几个、收了几个、拒了几个；每条拒绝写明是哪一套、为什么。
- `select`：候选表——标签、子节点、`own_q`、`q_norm`、`bonus`、`prior`、`score`、类别、是否 terminal；选中的那一行前面加标记。选中的类别单独写一行（`child` 或 `widen`）。旧 journal 的候选带 `prior` 就保留这一列，不带的整列去掉，不画成一列破折号。
- `expand`：父节点、深度、取了哪一个、当时给了几个候选。
- `evaluate`：`own_q`、测量是否有效、过没过门槛、门槛失败与跳过的项、是不是走了缓存、是不是回收了之前的读数、错误、花掉的额度、phi；再列几个头条指标（sharpe、年化、超额、信息比、最大回撤、年换手、日换手、胜率、样本数）。
- `backprop`：每个祖先的 `own_q`、子树最好值、访问次数。
- `skip`：跳过的原因，以及当时给了几个、收了几个、要求几个。

引擎写出而页面此前没画的字段，现在画出来：`run_end` 的 `exit_reason`、`credits_unspent`、`checkpoints_written`；`run_start` 的有效窗口、计分窗口、窗口截断、backend、`q_scale`、`c_puct`、`continued`、`nodes_loaded`、`prev_credits_total`；`select` 的 `chosen_category`；`proposal` 的每条拒绝理由；`evaluate` 的 `recovered` 与 `cached`；`state` 的检查点设置。`backprop` 的 `visited[]` 写的是 `own_q` 与 `subtree_best`，旧 journal 写的是 `q_value`，两种都读。

不认识的事件也画成一行，写明它是什么、带了哪些字段：journal 由更新的引擎写出时，页面是少一行，不是少一整段。

### 2.2 其余四个页签

1. **Talk**：智能体对话。按 `thread` 分栏，线程内按 `seq` 排列；每个发言一张卡片，角色色块 + 一行摘要 + 可展开的结构化正文。相邻发言之间用一条带方向的细线连接，形成“谁把什么交给谁”。一行摘要上除状态外还挂该发言所属的节点 id（可点，点了在树上选中该节点；节点还没进日志时是不可点的灰标签），摘要下方一行写这次扩展的提案与树上结局（见 1.5）。
2. **Decisions**：选择账本。把连续的 `select` 事件合成一次下降（从根到叶），每一次下降一张卡：路径、每一跳的候选表、赢家、领先幅度。每跳候选用两根条（`q_norm` 与 `bonus`）展示分数构成。
3. **Branches**：按直觉分支汇总：标题、机制标签、节点数、最好 `own_q`、过门槛节点数、花掉的额度、当前状态。
4. **Coverage**：现有因子覆盖与额度流两张卡并排。

树上新增：边类型着色（`intuition_root` / `factor_edit` / `strategy_edit` / `joint_edit`），最近一次下降的路径高亮；点节点后 Talk 自动聚焦该节点的线程。

运行选择器（顶栏左上）里每一项显示运行自己的相对路径：保存下来的运行都住在同一个叫 `sidecar` 的目录里，那个目录名说明不了是哪一个运行，所以名字取 `search_test/talk72` 这样的路径。下拉项的值仍是运行本身的路径，不改。

## 三、硬约束

- 页面不算分、不重排：`score = q_norm + bonus` 由引擎写入，页面只展示。
- 不贴 JSON。所有内容按语义拆成表格、标签、短段落；长文本默认折叠，展开后全文可见，不丢字段。
- 空值写 “—”，不冒充 0。
- 发言与提案的对应只在渲染层做：两边靠 `node_id` 与事件先后对齐，不为可读性改动写入顺序，也不给发言补写结局字段。
- 对不上就不画：没有 `proposal` 事件、没有 `node_id`、节点不在日志里，都只画已知的那部分，不猜。
- 旧 journal 里没有的字段（`proposal` 事件、`offered`、`kept`/`dropped` 名单）不生成空标签，卡片与现在一致。
- 直播视图轮询 `/api/events` 即可获得新事件，不需要新路由；已完成的运行从 journal 全量重放。
- 旧 journal（没有 `agent` 事件）必须照常可用，Talk 页签给出“这一轮没有记录智能体发言”的说明。
- 回放游标只看得见游标之前发生的事：游标之后的事件不画，游标之前还没量出来的节点不显示它的读数。侧车文件里已经量好的结果不补到尚未测量的节点上，节点卡片也要等这个节点被测量之后才用。
- 直播时列表跟着最新一条走，但只在读者已经停在底部时跟；读者往回读了什么，下一条记录就不把他拽回底部。
- 行是逐条对上的，不是整块重建：读者在某一格里选中的字、行展开的状态，都不因为下一次轮询而消失。
