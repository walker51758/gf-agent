# M2b-i：直觉、查重与记忆库

对应 `docs/gf_intuition_tree_plan.md` 的 4.4 直觉/查重两行、5.1 的 5 个直觉、7.1–7.5，以及第九节 M2 的「直觉、查重」部分。只做这三块：不接因子/策略智能体，不改根生产链条，不动引擎。

## 一、模块与接口

### `search/intuition_taxonomy.py`

12 个机制族，每族 `tag`（ASCII、稳定、跨轮做连接键）、中文名、一句定义。清单按 plan 7.4 的顺序排列。

- `MECHANISM_FAMILIES`：12 个 `MechanismFamily`。
- `family_for(value)` / `canonical_tag(value)`：中文名与英文 tag 都归一到同一个 tag，所以模型这一轮写「存货与经营周期」、下一轮写 `inventory_cycle`，在记忆库里是同一个机制。
- `is_known(value)`：清单外返回 `False`，不报错。清单外族是允许的，报告里单列。
- `MIN_MECHANISM_TAGS = 2`、`MAX_MECHANISM_TAGS = 4`：plan 7.1 的「2 到 4 个机制标签」。
- `taxonomy_prompt_block(families)`：`families=()` 时返回空串。A/B 的两臂只差这一处，其余提示词一字不动。

不设配额，也没有「至少要覆盖几族」的约束。plan 7.4 的顾虑是给 12 个框会诱导模型在框里挑最顺手的那个，所以这里只提供词汇，不做约束。

### `search/intuition.py`

`Intuition` 九个业务字段按 plan 4.3 / 5.1：`intuition_id / title / thesis / mechanism / mechanism_tags / signal_source / signal_horizon_days / universe / direction / failure_mode`。另有五个随查重携带的字段：`status`、`verdict`、`nearest_id`、`steer`、`reason`，以及 `rewritten`、`extra_tags`（清单外标签）。

`intuition_id` 是 `title + mechanism` 的哈希，不是计数器。理由有两个：同样的提示词重跑能得到同样的 id，便于复现；重写草稿与原稿必然不同 id，否则库里会撞主键。

`parse_intuitions(response)` 是唯一的结构闸门，只管形状不管内容：

- 缺字段、类型不对、`mechanism_tags` 不在 2–4 个、`direction` 不在三选一、`signal_horizon_days` 不是 1–750 的整数、标题或论点过短过长，任何一种都抛 `IntuitionFormatError`。
- 包了 `` ```json `` 围栏的会剥掉再解析；截断的 JSON 不猜、不补。
- 整批校验，不做逐条跳过。半通过的批次会让报告说不清「模型只给了四条」还是「解析器吃了一条」。

`IntuitionAgent.generate()` 一次要 5 个，结构失败重写一次，仍失败返回少于 5 个并带 `error`。不补候选、不拿模板兜底。`rewrite()` 只对判为重复的槽位请求一次重写，提示词里写明「这些机制已被占用」和查重给的改道建议。

`load_data_families(cache_root)` 读缓存目录，给出提示词里「可用数据族」那一段：价量有哪些字段、财务有几张表几个字段、有没有行业分类、财务覆盖到哪个季度。缓存不存在时不报错，返回「缓存里没有 X」，让提示词仍可构造 —— 这一条是为了让模型别再把基本面直觉写进没有数据的字段里。

### `search/novelty.py`

**记忆表**：`git_ignore_folder/gf_quant/intuition_memory/intuitions.sqlite`，字段逐条对应 plan 7.2。两个枚举列在 SQL 层用 `CHECK` 锁死：

- `status ∈ {proposed, selected, rejected}`，**没有 `variant`**。
- `verdict ∈ {duplicate, novel}`。

没有变体降级是计划的本意（7.3 第 5 条）：同一机制换个持有期、换个因子表达式还是同一个想法，包装成变体只会让分支数目虚高。

**检索**：不引向量库。标签重合度（Jaccard，权重 1.0）加标题与论点的字符二元组 Dice 相似度（权重 0.5），取最近 5 条。权重按 plan 7.3 的顺序取，不是调出来的参数：plan 说「先按机制标签重合度排序，再用二元组相似度补足」，先与补的差别就是这个权重差。同分按 id 排序，保证同一张表两次检索顺序一致 —— 拒绝率是要跟踪的指标，排序抖动会让它无故变化。

**检索排除两类行**：草稿自己（`intuition_id` 相同就是同一个想法，自比无意义），以及本轮的 `rejected` 行（它们留在表里只为报告能点名，放进召回会让一个被丢弃的想法否决整轮同机制的其他尝试）。

**重写必须看到被它替代的原稿**。原稿在重写送判之前就写成 `rejected` 落库，而 `rejected` 被召回排除 —— 所以 `judge(drafts, also=(original,))` 显式把原稿塞回召回集。没有这一步，第二遍查重只看历史轮，把换个说法的同一个机制判成 `novel`，严格去重就失效了。这一条在实现中改过一次：最初的写法把整批草稿都从召回里排除，结果重写「看不见自己替代的东西」，一个改写的说法就能过关。

**判定**：一次批量调用，返回 `duplicate / novel` 加 `nearest_id / reason / steer`。

- 判定失败按重复处理（plan 4.4）：调用异常、响应不是 JSON、verdict 不在两个值里、`nearest_id` 不在给出的召回清单里，都落到 `duplicate`。
- `nearest_id` 不在召回清单里时回落成该草稿召回的第一条，因为一个无法指认邻居的 duplicate 没法执行。

**`ensure_novel` 的流程**（plan 5.1 第 2 条、7.3）：

1. 五个草稿连同各自召回、本轮内部标签重叠的伙伴一起送一次判定。
2. 判为重复的，带「已被占用的机制 + 改道建议」重写一次。
3. 重写仍重复的，这个位置空着 —— 不降级成变体、不从别处补一个、不硬凑 5 个。
4. 通过的全部入库 `proposed`；本轮选为根的在调用方那里改成 `selected`（`mark_selected`）；重写后仍重复的记 `rejected`，保留最近邻与原因。
5. 原稿如果被重写，原稿与重写失败的稿子都留在表里为 `rejected`：前者是第二遍查重的对照物，后者是这个空位的记录。

### `scripts/ab_intuition_taxonomy.py`、`scripts/chat_client.py`

同一提示词两臂（给清单 / 不给清单），每臂 3 组、每组 5 条。评审模型按洞见度（1–5）打分，机制多样性由「每组用了多少个不同机制族（归一到 canonical tag）」统计。

`chat_client.py` 是一个最小的 OpenAI 兼容客户端，只依赖 `requests`，用于本机未装 `litellm` 的情况。它只报告失败、不修复失败：非 200、响应体不是 JSON、没有 `choices` 都抛错，由调用方记进 JSON 的 `error` 字段。密钥只从环境或 `.env` 读，不打印。

## 二、验证

| 命令 | 结果 |
| --- | --- |
| `python -m pytest test/scenarios/gf_quant/test_search_intuition.py -q` | 26 passed |
| `python -m pytest test/scenarios/gf_quant/test_search_novelty.py -q` | 29 passed |
| `python -m pytest test/scenarios/gf_quant/test_ab_intuition_taxonomy.py -q` | 6 passed |
| `python scripts/ab_intuition_taxonomy.py --groups 3` | 两臂各 3 组、6 次生成 + 6 次评审，无错误，见 `temp/ab_intuition_taxonomy.json` |

测试全部用假模型，无真实网络请求。覆盖的契约：5 个草稿的结构校验、结构失败重写一次、重写仍失败返回少于 5 个且不补位、批内重复与跨轮重复、重写后仍重复丢弃、库内没有 `variant` 状态（SQL `CHECK` 与 Python 写入两层各有一例）、库 round-trip、检索排序与稳定性、上一轮输入只含标题/标签/是否采用且不含 Q、清单有与无两种提示词、重写能看到被替代的原稿。

## 三、A/B 结果

2026-10-19 执行，`deepseek-flash`，两臂各 3 组。原始数据 `temp/ab_intuition_taxonomy.json`、`temp/ab_intuition_taxonomy.md`。

| 条件 | 组数 | 洞见度（组均值） | 洞见度（条均值） | 不同机制数（组均值） | 清单外标签数 |
| --- | --- | --- | --- | --- | --- |
| 给清单 | 3 | 3.50 | 3.53 | 8.0 | 0.0 |
| 不给清单 | 3 | 3.50 | 4.00 | 15.0 | 14.3 |

**洞见度持平，多样性明显下降。按 plan 7.4 的口径（清单让洞见度或多样性下降就撤掉），结论是撤掉清单。**

读数时要注意两件事。

第一，给清单那一臂里出现了三次 PEAD、三次应计、三次存货，五条草稿反复落在同几个族里；不给清单那一臂五条互不重叠，而且出现了 `cost_stickiness`、`category_pricing`、`value_trap`、`liquidity_provision` 这类清单外的机制。这正对应 plan 7.4 写下的担心：给出 12 个框，模型在框里挑最顺手的那个。

第二，「不同机制数」这一列对两臂不是同一把尺子。给清单那一臂的标签被归一到 12 个 canonical tag 上，不给清单那一臂的标签是模型自创的，每个都是新字符串，自然更多。所以这个差值里有一部分是度量本身的口径差，不能当作纯粹的行为差。真正可比的两条是：清单外标签数（给清单 0，不给清单 14.3）以及审阅意见里反复出现的「教科书级异象复述」——评审对给清单那一臂的评价里，PEAD、应计、彩票型高估被点名三次。

三组样本只能看方向，不能做显著性判断。按二值结论使用：撤掉清单。

## 四、刻意的口径

- **判定失败算重复**。plan 4.4 写的是「判定失败按重复处理，重写一次」。反过来做（解析失败就当 novel）会让最不可信的响应直接进树，而且事后没有痕迹可查。
- **整批校验，不逐条跳过**。见上文的理由。
- **id 用文本哈希**。便于复现和区分原稿与重写稿；代价是两条完全相同的草稿会同 id，这在本轮内部视为同一个想法，符合预期。
- **`signal_horizon_days` 是经济衰减期，不是调仓间隔**（plan 4.3）。提示词里明写，单位是交易日。
- **上一轮只给标题、标签、是否采用，不给 Q**（plan 7.5）。`HistoryEntry` 结构上就没有 Q 字段，任何调用方都传不进 Q，不依赖提示词模板自觉。

## 五、没做到 / 留给下一轮

- 没有接因子智能体和策略智能体，所以本轮没有任何端到端的直觉 → 因子 → 策略 → 回测链条；`novelty.write_branch_result` 已留好回写 `best_q / gate_passed` 的入口，供 M3/M4 使用。
- 引擎、树、评价器、runner 一行未改，因子与策略模块一行未改。
- A/B 目前只有评审模型的分数，没有人评。如果认为模型评审会偏好措辞工整的长句，应该补一轮人工盲评再定论。
- 拒答率、机制覆盖率这些计划第 6 节的指标依赖真实轮次跑起来，本轮没有可报的数据。

## 六、检索口径的改变会影响历史数据吗

不会。记忆表是本轮新建的，路径 `git_ignore_folder/gf_quant/intuition_memory/` 之前不存在。以后接向量库只替换 `nearest_neighbours` 这一处，判定契约与表结构不变（plan 7.1）。
