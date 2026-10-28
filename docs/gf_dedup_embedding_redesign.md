# 查重检索改造：语义向量检索 + 多轮改道

## Summary

把查重智能体的近邻检索从「机制标签 Jaccard + 字符二元组 Dice」换成「文本向量 + 余弦相似度」，并重塑喂给查重智能体的信息。

范围只限查重（新颖性判定）这一条链路：检索方式、给查重智能体的信息内容、失败提案的传递方式、以及重写次数。不动 MCTS 打分、不动因子与策略智能体、不动回测。

有一处因为加了多轮上下文而**取消**：原计划在提示词里单列「本轮失败提案块」（前几轮被拒提案的标题 + 它们重复对象的标题）。有了真多轮上下文后，这些内容本来就在对话历史里——而且历史给的是全文（论点、机制、标签都在），比只给标题信息更多。这块删掉，改为在跨角色引述查重判定时把 `nearest_id` 解析成标题。详见第 6 节。

四项关键决定：

1. **向量存在 `intuitions.sqlite` 的新表里**，与直觉表同一个库文件（`intuitions_embeddings`）。
2. **现有 92 条历史记录全部先转成向量**，由一次性回填脚本完成。
3. **embedding 接口失败或超时 → 整轮判重失败、停止并报错**，不退回旧算法。
4. **重写机会从 1 次改为 5 次，串行执行**（重写 → 判定 → 再重写，最多 5 轮）。

另有四项由用户拍板：

5. **同批草稿全部进判定，不做标签重合度预筛**。本轮 5 条草稿一次性给查重智能体，由它自己判断谁跟谁重复。旧的重合度口径与 `_peer_pairs` 一并删除。
6. **`nearest_id` 允许指向同批草稿**。`known_ids` 扩成「库内近邻 ∪ 本批全部草稿」，让「和同批另一条重复」这个判断能被如实记下来。
7. **改道链路加真多轮上下文**。用底座后端本来就有的 `former_messages`（上限 10 条历史消息），直觉智能体的重写调用与查重智能体对这些重写稿的判定共用同一份对话历史。跨轮记忆（最近 20 条）与首次生成 5 条草稿那次调用维持现状。
8. **查重调用不计入 200 次护栏**。`LlmGuard` 开一条明确的不计数旁路通道，查重的判定与它触发的重写走这条；旁路上仍有超时保护与内容哈希缓存。报告里「搜索期调用」与「查重调用」分列。

「机制统计」口径：给查重智能体的是**全库累计占比**（不是标签统计、不是本轮占比）。统计对象是十二个机制族，按库内所有记录的族标签归集，每族给出占全库记录的百分比。标签本身不再出现在给查重智能体的信息里（草稿、库内近邻都不带标签），标签只以占比数字的形式出现。

## 已核实的事实

### 端点与模型（已实测）

- `qwen3.7-text-embedding` 确为阿里云百炼在售模型，官方文档列出维度可选 256/512/768/1024(默认)/1536/2048/2560，单行最大 128,000 token。
- 用用户提供的 base_url 与 key 实测：`POST /compatible-mode/v1/embeddings`，请求体 `{"model","input","encoding_format":"float"}`，返回 `data[].embedding`。
- 默认维度 **1024**，向量已 L2 归一化（norm = 1.0），因此余弦相似度 = 点积。
- 三条样本的余弦：两条金融直觉互为 0.635，与「今天天气」仅 0.207。区分度可用。
- **批量读取会断连**：一次请求 20 条时抛 `IncompleteRead`（读了 234652 字节，声明还差 3738）。降到 8 条一批并加重试后 92 条全部成功。实现必须**小批量 + 重试**。
- **LiteLLM 可以直连这个端点**（实测）：`litellm.embedding(model="openai/qwen3.7-text-embedding", input=[...], api_base=<百炼地址>, api_key=<key>)` 返回正常，1024 维，`response.model` 为 `qwen3.7-text-embedding`。仓库底座 `rdagent/oai/backend/litellm.py` 的 `_create_embedding_inner_function` 走的就是 `litellm.embedding(model=..., input=...)` 这条路。
  - **因此不必另写 HTTP 客户端**：直接复用底座的 `create_embedding`，只需把 `LITELLM_SETTINGS.embedding_model` 指向 `openai/qwen3.7-text-embedding` 并给出 `api_base`。
  - 但**批量 8 条的限制仍然适用**——那是服务端/连接层的问题，与客户端库无关。`create_embedding` 一次传整个列表，所以要在**调用方**分批，不能指望底座。
  - 另注：LiteLLM 启动时会去拉远程的模型价格表，本机网络拉不到会退到本地备份（耗时约 30 秒，有 WARNING）。这不是错误，但会让每次首次调用变慢。

### 多轮上下文的技术基础（已核实）

底座后端**本来就支持多轮**：

- `rdagent/oai/backend/base.py` 的 `build_messages_and_create_chat_completion(user_prompt, system_prompt, former_messages, ...)` 接受 `former_messages`。
- `_build_messages` 的实现是：`[system] + former_messages[-max_past_message_include:] + [user]`，`max_past_message_include` 默认 **10**（`llm_conf.py:48`）。
- 也就是说多轮历史最多保留 10 条消息，底座自己截断。

当前 `IntuitionAgent` 与 `NoveltyAgent` 都**没有用**这个参数：

- `_ClientAdapter.create`（`intuition.py:680`）只传 `user_prompt` / `system_prompt` / `temperature`，调用 `build_messages_and_create_chat_completion` 时**不带** `former_messages`。
- `JudgeClient.create`（`intuition.py`）同样只传三样。

所以「加上下文」不需要改造底座，只需要在这两个适配层把 `former_messages` 透传下去。

### 新旧检索的真实对比（用库里 92 条实测）

检索文本取「标题 + 论点 + 机制」。十组同机制草稿对，新法余弦与排名：

| 草稿对 | cos | 新法排名 | 旧法排名 |
|---|---|---|---|
| 行业龙头先动 vs 行业内龙头基本面领先 | 0.780 | **1** | 15 |
| 行业龙头先动 vs 先披露财报外溢 | 0.734 | 2 | 1 |
| 先行披露财报 vs 先披露财报外溢 | 0.873 | 1 | 未进前五 |
| 首发解禁 vs 解禁日 | 0.748 | 1 | 未进前五 |
| 归母裂口 vs 少数股东损益 | 0.872 | 1 | 未进前五 |
| 利润现金含量 vs 应计现金含量 | 0.896 | 1 | 未进前五 |
| 商誉减值 vs 商誉是买来的净资产 | 0.840 | 2 | 未进前五 |
| 费用刚性 vs 成本刚性 | 0.870 | 1 | 未进前五 |
| 在建工程转固 vs 迟迟不转固 | 0.863 | 1 | 未进前五 |
| 涨跌停截断信息 vs 涨停被打开 | 0.705 | 1 | 未进前五 |

十组全部进入新法前二。旧法漏掉的那组正是上次讨论中「标签颗粒度不一致导致真重复排第 15 位」的例子，新法排第 1。

全库两两余弦分布：P5 = 0.350、P25 = 0.412、P50 = 0.462、P75 = 0.520、P95 = 0.610、P99 = 0.815、max = 0.939。**相似机制的典型余弦落在 0.70–0.90，与 P95 的 0.61 之间有明确间隔**。实现应取 top-K 而非硬阈值；如需阈值，取 0.65 一档（高于 P99 与同机制的 0.70 之间有缓冲）。

### 代码现状

- `novelty.py`：`retrieval_score`（标签 Jaccard ×1.0 + 二元组 Dice ×0.5）、`nearest_neighbours`、`bigrams`、`bigram_similarity`、`neighbour_pool`、`judge_prompt`、`_peer_pairs`、`NoveltyAgent.ensure_novel` / `judge` / `_rewrite` / `_persist`、`IntuitionMemory.record` / `_migrate` / `_ADDED_COLUMNS`。
- 记忆表 `intuitions` 现有 17 列，**无向量列**；`reason` 是后加列，靠 `_ADDED_COLUMNS` + `PRAGMA table_info` 检查做 `ALTER TABLE` 迁移。新向量表走 `CREATE TABLE IF NOT EXISTS` 即可，同样在 `_migrate` 里执行。
- 库文件：`git_ignore_folder/gf_quant/intuition_memory/intuitions.sqlite`（155,648 字节，92 条），旁边有 `intuitions.sqlite.before_real72_20261023` 备份。
- `judge_prompt` 当前给每条草稿：标题、论点、机制、机制标签、信号来源、衰减期、本轮内部标签相近的草稿（**给的是 id**）、库内近邻（id + 标题 + 标签 + 机制）。
- `_peer_pairs` 当前的口径是「标签有交集就算」（`set(a) & set(b)` 非空）。
- **失败传播链是干净的**：`agent_source.py:458` 调 `ensure_novel` 无 try/except → `runner.py:1026` 调 `produce_round()` 无 try/except → 异常一路抛到 run 循环外。这正好是「整轮失败、停止报错」需要的行为，不需要额外加护栏。
- `llm_guard.py`（351 行，已落地）只包对话的两种调用形态（`create`、`build_messages_and_create_chat_completion`），**embedding 是独立端点，需另做**。
- 额度：`budget.py` 只对回测、因子评估、审计重跑计数（各 1 分）。**直觉与查重的模型调用不扣额度**，所以 5 次重写不花额度，但会多花模型调用与时间。

### 两个智能体之间怎么传信息（现状）

**每次调用都是无状态的。** 两个智能体都不保留对话历史——`IntuitionAgent.generate` / `rewrite` 每次都是拼一份完整的提示词、发一次 `client.create`；`NoveltyAgent.judge` 每次也是拼一份完整提示词、发一次调用。没有多轮会话，没有「上一轮我说过什么」。

**跨调用的连续性靠提示词里的文字，不靠会话。** 具体的传递链：

- 直觉 → 查重：直觉智能体产出 5 条草稿 → 5 条草稿**一次性**作为一批交给查重智能体（`judge(drafts)` 一次调用判定全部 5 条）。
- 查重 → 直觉（改道）：只有**被判重复的那一条**会触发重写。`runner.py:742` 的 `regenerate` 把被判重的草稿单独包成 `[(0, draft)]` 传给 `intuition_agent.rewrite`，注释写得很明确：「给它被拒的那一条，而不是整批——批改道会用同一次调用把每个重复都搬走」。
  - 所以**其它 4 条（包括另外也被判重的）不会出现在重写提示词里**。直觉智能体在改道时看不到同批其它草稿。
  - 重写提示词里给它的信息是：被拒草稿的标题与标签、查重智能体给的 steer、机制分类法清单、最近 20 条直觉（标题 + 标签 + 状态 + Q + 门槛 + 拒绝原因）、当前缓存可用的数据族。
- 改道后的稿子 → 查重（第二轮）：`judge((rewritten,), also=(judged,))`，单条判定。被拒的原稿通过 `also=` 塞进重写版的检索集，让它能被拿来对照。

**因此「5 条里有 2 条和库里重复」时，直觉智能体收到的是**：2 次**各自独立**的改道调用，每次只带那一条被拒的草稿 + 该条的 steer + 全库最近 20 条历史。两条被拒草稿之间不会互相提及。

**这正是 5 次重写要改的地方**：改成串行之后，第 2 次重写时应当能看见第 1 次失败的那条提案（标题）以及它被判重复的对象（标题），这样模型不会在第 2 次原样重犯第 1 次。

### `nearest_id` 能否指向同批草稿（现状）

**不能，会被丢弃。** `judge()` 传给 `judgement_from` 的 `known_ids` 只来自 `recall[draft.intuition_id]`（库内近邻的 id）。模型若判定「草稿 A 与同批草稿 B 是同一机制」并给出 B 的 id，这个 id 不在 `known_ids` 里，于是被 `judgement_from` 替换成「库内第一近邻的 id」——指向一条其实不相干的旧记录。库为空时就是空字符串。

后果是「与本轮另一条重复」这个事实被记歪了。实测库里 17 轮里出现过 3 次同批互撞（`int_fb353c5237e7` 撞 `int_65ba10bf6019`、`int_d8ad510d6acd` 撞 `int_fb353c5237e7`、`int_e794970cacf6` 撞 `int_65ba10bf6019`），前两条因为指向了同批的另一条草稿，被记成了别的记录。

### 凭据与配置

- `.env` 已被 git 忽略（`.gitignore:2`），仓库根的 `.env` 存在，50 行；`.env.example` 同步维护键名。
- 现有关键字命名：`GFAGENT_DEEPSEEK_API_KEY`（key）、`GF_LLM_CHAT_MODEL`、`GF_LLM_BASE_URL`。
- `gf_quant/conf.py` 的 `GFScenarioSettings` 持有 `deepseek_api_key_env: str = "GFAGENT_DEEPSEEK_API_KEY"`、`llm_base_url: str`、`llm_chat_model: str`。embedding 沿用同一模式：新增 `embedding_api_key_env`、`embedding_base_url`、`embedding_model`、`embedding_dimensions`。
- **凭据只经环境变量进入**，不得出现在文件、commit、日志、manifest、错误信息里。用户给的 key 写入 `.env`（已忽略）与 `.env.example` 只写键名。

### 工作区状态（改造的落点）

分支 `feat/intuition-proposal-tree`，HEAD `d40fb29`。工作区有未提交改动，与本改造重叠的文件：

- `novelty.py`（+40 行：给 `NoveltyOutcome` 加 `first_pass` / `rewrites`，`ensure_novel` 记录两轮判定）
- `intuition.py`（+30 行）
- `agent_source.py`、`engine.py`、`journal.py`、`factor_agent.py`、`viewer/*`、三个测试文件

**本改造必须在这些未提交改动之上进行，不回退它们。** `novelty.py` 的 `ensure_novel` 正是要改 5 次重写的函数，两批改动会叠在同一处，合并时要小心。

### 受影响的测试

`test/scenarios/gf_quant/test_search_novelty.py`（980 行）里 6 条测试把旧检索算法钉死了：

- `test_retrieval_ranks_tag_overlap_first`（:297）
- `test_retrieval_fills_the_rest_with_bigram_similarity`（:308）
- `test_retrieval_honours_the_five_row_limit`（:318）
- `test_retrieval_order_is_stable_for_equal_scores`（:324）
- `test_bigram_similarity_is_symmetric_and_bounded`（:331）
- `test_tag_match_outweighs_shared_wording`（:337）

另有 `test_judge_prompt_shows_drafts_peers_and_recall`（:348）断言 judge 提示词的内容，`test_search_intuition.py` 也涉及重写提示词。

## 实现方案

### 0. 计划文档落到仓库 `docs/`（用户要求）

把本计划文档写进工作目录的 `docs/`：

- 路径：`D:\BigFiles\gf-agent\docs\gf_dedup_embedding_redesign.md`
- 命名沿用 docs 目录现有的 `gf_<主题>.md` 习惯（`gf_intuition_tree_plan.md`、`gf_strategy_mcts_redesign.md`、`gf_intuition_m2b_i_notes.md` 等）。
- 内容：本计划全文（去掉「已核实的事实」这类只对本次规划有意义、但对后来的读者仍然有用的部分保留；实现完成后在文末补一节「实施记录」，写实际落地的文件清单、与本计划的偏差、以及实测结果）。
- **不要动 `docs/gf_intuition_tree_plan.md`** —— 那是用户自己的计划文档，有未提交的高亮改动，不提交、不回退、不格式化。
- 这一步是实施的第一个动作，与第 1 步（配置）一起做。

### 1. 配置（`rdagent/scenarios/gf_quant/conf.py`）

在 `GFScenarioSettings` 新增：

```
embedding_api_key_env: str = "GFAGENT_EMBEDDING_API_KEY"
embedding_base_url: str = "https://ws-9xj6bzk2j3wrbl3j.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
embedding_model: str = "qwen3.7-text-embedding"
embedding_dimensions: int = 1024
embedding_batch_size: int = 8
embedding_timeout_seconds: int = 120
embedding_max_attempts: int = 3
```

`.env` 增加 `GFAGENT_EMBEDDING_API_KEY`（写真实 key）与 `GF_EMBEDDING_BASE_URL`；`.env.example` 同步键名（key 留空占位）。

### 2. 新模块 `rdagent/scenarios/gf_quant/strategy/search/embedding.py`

职责：调接口、算余弦、存取向量。三部分：

**`EmbeddingClient`**
- 底层走 **LiteLLM**：`litellm.embedding(model="openai/qwen3.7-text-embedding", input=[...], api_base=<base_url>, api_key=<key>)`（已实测可用，1024 维）。
  - 复用底座已有的 `create_embedding` 路径（`rdagent/oai/backend/litellm.py` 的 `_create_embedding_inner_function` → `litellm.embedding`），**不另写 HTTP 客户端**。
  - 但 LiteLLM 的 `embedding()` 不接受 `api_base` 之外的「每模型 base_url」配置时，需要在调用处显式传 `api_base` / `api_key`；或者在 `LITELLM_SETTINGS` 里配 embedding 专用的 `api_base`（需确认底座 `_create_embedding_inner_function` 是否透传——目前它**只传 model 与 input**，不传 api_base）。**这一点需要在实现时确认到底走哪条路**：
    - 路线 A：给底座的 embedding 实现补上 `api_base` / `api_key` 透传（改 `rdagent/oai/backend/litellm.py`，影响面较大）。
    - 路线 B：`EmbeddingClient` 直接调 `litellm.embedding(...)` 并显式传 `api_base` / `api_key`，不碰底座。**倾向路线 B**——底座的 embedding 逻辑是旧链（因子挖掘）用的，改它风险大。
- 从环境变量读 base_url / key / model，key 缺失时抛明确异常（照 `configure_gf_llm_backend` 的做法：拒绝回退到环境里的同名变量）。
- `embed(texts: Sequence[str]) -> list[list[float]]`：小批量（默认 8）+ 指数退避重试（默认 3 次）+ 单次超时。
- **批量大小上限硬编码为 8**：实测 20 条会 `IncompleteRead`。这条要写进注释和测试。底座的 `create_embedding` 一次传整个列表，所以分批必须在**调用方**做。
- 失败抛 `EmbeddingUnavailable`（继承 `RuntimeError`），消息里带原因、批大小、已重试次数，**绝不带 key、也不带正文**。
- 返回前校验条数与维度，不符即抛。

**`cosine(a, b) -> float`**：点积（向量已归一化），但仍显式做除法以防换模型。输入长度不等或含非有限数时抛。

**向量存储**（在 `novelty.py` 的 `IntuitionMemory` 上加方法，或独立 `EmbeddingStore`；推荐独立类，避免记忆表与向量表纠缠）：
- 表 `intuitions_embeddings(intuition_id TEXT PRIMARY KEY, model TEXT, dimensions INTEGER, vector BLOB, text_hash TEXT, created_at TEXT)`。
- vector 用 `numpy` 的 float32 数组 `tobytes()` 存，读回 `frombuffer` 还原。1024 维 × 4 字节 = 4 KB/条，92 条约 376 KB。
- `text_hash` 存「标题+论点+机制」的 SHA-256。检索时若 hash 不符，说明那条记录的文本被改过（重写会 replace 同 id），向量过期 → 必须重算，不得用旧向量。

### 3. 记忆表接线（`novelty.py`）

- `_migrate` 里加 `CREATE TABLE IF NOT EXISTS intuitions_embeddings (...)`。
- `IntuitionMemory` 增加 `embedding_store` 属性（默认指向同库的向量表）。
- `record()` 写入/替换一条记录时，同步清除该 id 的旧向量（文本可能变了）。或者更简单：`record()` 之后由调用方统一 `upsert_embedding`；但为避免读到过期向量，**`record()` 内部直接删除对应向量行**更安全。

### 4. 检索改造（`novelty.py`）

**删掉**（用户已定）：`retrieval_score`、`bigrams`、`bigram_similarity`、`TAG_WEIGHT`、`BIGRAM_WEIGHT`、`BIGRAM_SIZE`、`_peer_pairs` 全部删除，不保留为 legacy。

理由：旧算法的标签口径本身不自洽（92 条里用了 72 个标签，60 个是自造的，48 个只出现一次），保留它只会让人误以为还能用；新旧对照用本计划里已经跑出的实测数字（十组同机制对的余弦与排名）即可，不需要留代码。删除后 `test_search_novelty.py` 里那 6 条钉死旧算法的测试一并删除。

**保留**：`neighbour_pool`（本轮 rejected 行的排除规则不变）、`NEIGHBOUR_COUNT = 5`。

**新增**：
```
def nearest_neighbours_by_cosine(query_vector, pool_with_vectors, *, limit=5) -> tuple[Neighbour, ...]
```
- 对每个候选算余弦，按 `(-score, intuition_id)` 排序（稳定序，与旧法一致）。
- 返回的 `Neighbour.score` 存余弦值。

**`NoveltyAgent._recall` 改造**：
1. 取 `pool = memory.neighbour_pool(current_run_id=self.run_id)`。
2. 过滤掉本轮已 rejected 的行（沿用现有 `neighbour_pool` 的语义）。
3. 收集需要算向量的文本：「标题+论点+机制」。
4. 库里已有向量的直接读；缺的现算并回填。
5. 草稿向量单独算。
6. 按余弦取 top 5。

**向量缺失的兜底**：库里 92 条先由回填脚本补齐（见下）。运行期若发现某条缺向量，**现算并回填**，不报错——这是「新增记录天然没向量」的正常路径。真正会报错的是**接口不可用**（连不上、超时、返回不合规）。

### 5. 回填脚本 `scripts/backfill_intuition_embeddings.py`

- 读记忆库所有 92 条，算「标题+论点+机制」的向量，写进 `intuitions_embeddings` 表。
- **小批量 8 + 重试**。
- 支持 `--dry-run`（只报会算多少条）、`--memory-path`。
- 幂等：已有向量且 text_hash 匹配的跳过。
- 打印统计：总条数、新算条数、跳过条数、失败条数。失败条数非零时以非零码退出。
- 凭据从环境变量读，命令行参数不接受 key。

### 6. 查重智能体的信息重塑（`judge_prompt`）

**草稿块**（每条）：
- 标题、论点、机制
- **去掉**：机制标签、信号来源、衰减期
- **不加**同批草稿的重合度筛选（见下方「同批草稿」）

**库内近邻块**（每条草稿的 5 条）：
- 标题、论点、机制
- **去掉**：机制标签
- **保留**：id。id 是 `nearest_id` 的锚，去掉会让判定结果指不回具体条目。

**同批草稿**：
- **本轮全部 5 条草稿都进判定**，不做标签重合度预筛，不设上限。
- 理由：只有 5 条，全给智能体自己判断，比用标签重合度做一层机械预筛更准——标签体系本身就不自洽（60 个自造标签、48 个只出现一次），用它预筛等于把噪声当规则。
- 因此**删掉 `_peer_pairs` 函数**和提示词里的「本轮内部标签相近的草稿」那一行。
- 5 条草稿在同一份提示词里各占一个块，块里带自己的 id，因此同批草稿之间的重复关系由智能体自行判断。

**`nearest_id` 允许指向同批草稿**（重要修正）：
- 现状：`judgement_from` 的 `known_ids` 只取自 `recall`（即库内近邻的 id）。模型如果判定「草稿 A 与同批的草稿 B 是同一机制」并给出 B 的 id，这个 id **不在 `known_ids` 里，会被丢弃**，然后被替换成库内第一近邻的 id——指向一条并不相干的旧记录。
- 改造后：`known_ids` = 库内近邻的 id ∪ 本批全部草稿的 id。
- 这样「和同批另一条重复」这个判断才能被如实记进 `nearest_id`。
- 副作用：`nearest_id` 指向同批草稿时，那条草稿本身可能也是 novel（两个重复里只判一个 duplicate，另一个判 novel）。这是正常的——查重的产出是「谁跟谁重复」，不是「谁该被留下」。留下的取舍由后续的槽位规则决定，不由 `nearest_id` 决定。
- 判定为 novel 时 `nearest_id` 仍为空串（现有逻辑不变）。

**机制统计块**（全局一份，不逐条重复）：
- 十二个机制族各自占全库记录的百分比
- 全库 92 条里，一条记录可带 2–4 个族标签，**所以各族占比之和大于 100%**，这一点要在提示词里写明，否则模型会误读
- 提示词要说明这个统计的用途：**识别已被挖过很多次的族，倾向于提还没被挖透的族**

**原先设计的「本轮失败提案块」取消**（有了多轮上下文后多余）：
- 那块原本要做的事是「让模型知道自己已经试过什么、每次撞上了谁」，做法是把前几轮被拒提案的标题 + 它们重复对象的标题列在提示词里。
- 有了真多轮上下文之后，这些内容**本来就在对话历史里**——前几轮被拒的草稿是 assistant 消息的原文（比标题信息更多：论点、机制、标签都在），前几轮的判定也是 assistant 消息的原文。历史给的是全文，失败块给的只是标题。
- 所以**删掉这个块**，提示词不再单独列失败提案。
- **唯一的前提**：跨角色引述查重的判定时，要把 `nearest_id` **解析成它的标题**再引述（例如「查重智能体说：A' 与《存货周转与毛利率背离》重复」），否则直觉侧的历史里只有一个不透明的 id（「与 int_xxx 重复」），模型没法据此转向。`Neighbour` 带 `title` 字段，库内近邻与同批草稿的标题都查得到，解析是现成的。
- 附带的好处：少一块提示词，也少一个「两处信息可能不一致」的来源（提示词里的失败块与历史里的真实对话一旦不同步，模型会读到矛盾的东西）。

**保留下来的东西，各有各的理由，不能一起删**：

| 原设计 | 有上下文后还在不在 | 为什么 |
|---|---|---|
| 失败提案块（前几轮失败标题 + 重复对象标题） | **删** | 历史里已有全文，信息量更大 |
| steer（查重给的改道建议） | **留** | 它是改道这项任务的框架。第 1 轮改写时历史是空的，steer 只能从提示词来；且它是查重的判断结论，不是对话内容 |
| 机制统计块（各族占比） | **留** | 全局信息，与对话无关，每轮都要重算 |
| 库内近邻（向量检索 top 5） | **留** | 每轮重新检索的结果，不是对话 |
| 本批 5 条草稿全给判定 | **留** | 判定要能指向同批草稿，就得看得见它们 |

### 7. 5 次重写 + 真多轮上下文（串行）

**改造 `ensure_novel`**：

```
for draft in drafts:
    first = judge(drafts) 的判定
    if novel: 收下
    else:
        开一个对话历史 history = []
        for attempt in 1..5:
            重写（带 history）        -> 把这次的提问与回答追加进 history
            判定（带 history）        -> 把这次的提问与回答追加进 history
            if novel: 收下，break
            记录失败（提案标题 + nearest 的标题）
        if 5 次都没过: 丢弃这个槽位
```

**当前只有 1 次重写的代码要拆开**：
- `_rewrite(duplicate)` 现在只传一条 draft。新的重写要传「该槽位的对话历史」。
- `judge()` 现在的 `also=` 参数用于「把被拒的原稿放进重写版的检索集」。这个机制**必须保留**——它是防止「要求转向」被写成同机制复述的关键。5 次重写时，被拒的原稿和前几次的重写稿都要以 `also` 传入。
- 每轮重写稿写入库时状态为 `rejected`（与现在一致），这样下一轮的检索能看到它。

### 7b. 真多轮上下文怎么接

**范围（用户已拍板）**：只给**改道链路**加上下文——直觉智能体的重写调用 + 查重智能体对这些重写稿的判定调用。跨轮的记忆（最近 20 条）维持现状不动；最初的「生成 5 条草稿」那次调用也维持现状（它是一次性产出，没有前序对话可续）。

#### 「共享上下文」和「每槽位独立历史」是两件事

用一轮 5 条草稿、其中 2 条被判重复举例：

```
本轮生成 5 条：草稿 A、B、C、D、E
查重智能体一次性判定全部 5 条（一次调用）
  → A、B 被判重复；C、D、E 判为 novel

A 的改道对话（独立的一份历史）：
  直觉: 写 A'（带 steer）  →  查重: 判 A' 仍重复  →  直觉: 写 A''  →  查重: 判 A'' novel，收下
B 的改道对话（另一份独立的历史）：
  直觉: 写 B'（带 steer）  →  查重: 判 B' 仍重复  →  直觉: 写 B''  →  ...
```

- **「共享上下文」= 在同一个槽位内部，查重与直觉共用同一份对话历史。** A 的改道对话里，查重说过的理由（为什么 A 被拒、应该往哪转）与直觉写出的草稿都在同一串消息里。查重下一轮判定时看得见直觉上一轮试了什么；直觉下一轮改写时看得见查重上一轮为什么拒。
- **「每槽位一份独立历史」= A 的对话和 B 的对话互不相干。** A 的历史里不会出现 B 的任何内容，反之亦然。

为什么不能 5 条共用一条长对话：A 与 B 是**两个互不相干的问题**（「A 这个机制被占了，换一个」和「B 这个机制被占了，换一个」）。混在一条对话里，模型看到 4 条互相冲突的失败提案，很难判断自己这一轮要改的是哪一条。分开之后，每条对话从头到尾只讲一件事。

用户拍板的是「只给改道链路：直觉智能体 + 查重智能体」——即**每个槽位内部，查重与直觉共享一份历史**；槽位之间不共享。

#### 技术路径

底座后端已经支持 `former_messages`（见「多轮上下文的技术基础」），所以要改的是**两个适配层**：

1. `_ClientAdapter.create`（`intuition.py:680`）增加 `former_messages: list[dict] | None = None` 参数，透传给 `backend.build_messages_and_create_chat_completion`。
2. `JudgeClient.create`（`intuition.py`）同样增加该参数并透传。
3. `IntuitionAgent.rewrite` 增加 `former_messages` 参数。
4. `NoveltyAgent.judge` 增加 `former_messages` 参数（只用于改道后的那次判定；第一次批量判定不传）。

#### 「共享」在实现上具体是什么

两个智能体的**系统提示词和温度都不同**（直觉 1.2、查重 0.2；`_SYSTEM` 是「你是直觉层，提出机制」，`_JUDGE_SYSTEM` 是「你是新颖性闸门，判定是否同一机制」），所以**不能真的共用一条 API 消息序列**——那会让查重拿到直觉的角色设定，或者让直觉在 0.2 的温度下写草稿。

实现上采用**两份平行历史、内容相同、系统提示词与温度各自不同**：

- 直觉侧那份：`[直觉系统提示] + [改道提示词, 草稿JSON, 查重的判定（引述）, 草稿JSON, ...]`
- 查重侧那份：`[查重系统提示] + [判定提示词, 判定JSON, 直觉提交的稿子（引述）, 判定JSON, ...]`

两边看到的是**同一串对话内容**，只是各自带着自己的角色设定与温度。

**引述的写法（关键）**：对方发言不能原样塞进对方角色的 assistant 位——那会让模型以为那话是自己说的。要写成引述：

- 引述查重的判定：`查重智能体说：这条与《存货周转与毛利率背离》重复，建议转向「……」`
  - **`nearest_id` 必须解析成标题**。判定 JSON 里只有 id，而直觉侧要靠这个标题才知道自己一直撞的是哪个机制。`Neighbour` 有 `title` 字段，库内近邻与同批草稿的标题都查得到。
- 引述直觉的稿子：`直觉智能体提交了草稿《标题》：论点……机制……`

**改道链路的判定提示词要带上同批其它草稿**：批量判定那一次，5 条草稿全在提示词里，所以查重能指向同批。但改道链路的判定是**逐条**的（`judge((rewritten,), also=(judged,))`），提示词里只有被判的那一条。若要 `nearest_id` 能指向同批草稿，改道链路的判定提示词里也必须列出本批另外 4 条（至少标题+论点+机制），否则模型看得见却指不了。

#### 其余要点

**`llm_guard` 的缓存键要跟着改**：`llm_guard.prompt_digest(system_prompt, user_prompt, params)` 只哈希这三样。加了历史之后，**同样的提示词在不同历史下是不同的请求**，缓存键必须包含历史，否则第二次调用会命中第一次的缓存、拿到过时答案。`prompt_digest` 要加一个 `former_messages` 参数，把历史的规范化形式一并哈希进去。

**长度控制**：底座的 `max_past_message_include` 默认 10，即最多保留 10 条历史消息。5 次重写每轮 2 条消息（直觉 + 查重），最多 10 条，正好用满。若超出会被底座截断——截掉最早的那轮，语义上正好是「最旧的那次失败」，可以接受。**但要在代码里显式检查并记录**（例如报告里写「上下文已截断，丢弃了最早 N 轮」），不静默截断。

**`also=` 与历史的关系**：`also=` 是把被拒的原稿塞进**检索集**（让向量检索能召回它），历史是让模型**记得**对话。两者都要，不是替代关系。

**多轮已实测可行**：用仓库真实的 deepseek-flash 后端跑了两轮对话——第 1 轮问了流动性估值，第 2 轮说「刚才那条与库里重复，换个机制」，第 2 轮输出的是限售股解禁（与第 1 轮不同的机制），确实接住了上下文。

**每轮判定的成本**：一条被判重的草稿最多触发 5 次重写 + 5 次判定。判定是**逐条**的（现在重写后也是逐条判定，`judge((rewritten,), also=(judged,))`）。5 条草稿全被判重 = 25 次判定调用 + 25 次重写调用 = 50 次。**这不扣额度**（额度只算回测/因子评估/审计），但会显著拖长一轮的时间——按实测单次调用 80–275 秒，50 次串行约 67–229 分钟。这是 5 次重写的真实代价，写在这里供决策参考。

**历史会变长，调用也会变慢**：每轮请求带上历史，prompt token 数随轮次增长。5 轮之后单次请求的 token 量大约是第 1 轮的 3–5 倍，耗时也会相应上升。底座有 `chat_token_limit` 保护，但要注意别撞上。

**每轮不设重写总次数上限**（用户已拍板）：每条被判重的草稿各自最多 5 次，5 条全被判重时最多 50 次重写 + 50 次判定。一轮的最坏耗时因此按串行调用推算可达数小时——这是「不设总上限」的直接代价，实现时不做任何隐性截断（不静默截断、不提前放弃），全部跑完为止。

### 7a. 与 200 次调用护栏的关系（必须处理）

`llm_guard.py` 的 `DEFAULT_CALL_LIMIT = 200` 是计划 §6.4 的「单轮最多 200 次模型调用」。护栏在 `runner.py:659` 处套住对话后端，**超限时抛 `LlmCallLimitExceeded`（不返回占位答案）**。

**冲突**：5 次重写最坏要 50 次重写 + 50 次判定 = 100 次对话调用；再加上直觉生成 1 次、因子提案、策略提案、批评、双树扩展的调用，一轮完全可能撞上 200 次上限。撞上就抛错、整轮失败——这不是「5 次重写」想要的语义。

**处理办法（用户已拍板）：查重调用不计入护栏。**

- 理由：查重是每轮一次的前置步骤（`runner.py:1026` 的 `produce_round()` 在引擎跑之前），性质与搜索过程中的调用不同。200 次护栏管的是因子、策略、批评、双树扩展这些搜索期调用，把查重算进去是混口径。
- 实现：`LlmGuard` 增加一条**明确的旁路通道**（例如 `create_uncounted` / `build_messages_and_create_chat_completion_uncounted`），查重智能体的判定调用、以及查重触发的重写调用走这条通道。**不偷偷绕过计数**——旁路上的调用照样走超时保护与内容哈希缓存，只是不计入 200 次的额度。
- 计数与报告：旁路调用单独计数（`uncounted_calls`），在报告的 `llm` 段里**分开列**（「搜索期调用 N 次 / 查重调用 M 次」），不与护栏上限混在一起看。护栏的上限仍是 200。
- 护栏超限时抛 `LlmCallLimitExceeded` 的行为不变。

### 8. 失败传播

- `EmbeddingUnavailable` 从 `ensure_novel` 一路抛出，不被任何一层 catch。
- 现有的传播链（`agent_source.py:458` → `runner.py:1026` → run 循环外）已经满足「整轮判重失败、停止并报错」，**不需要新增 try/except**。
- 但要确认 run 循环不会因为这个异常写坏 sidecar。需要在实现时检查 runner 的 checkpoint 逻辑，确保异常前已落盘的中间状态仍然可读。

### 9. 报告与读数

- 报告的 `llm` 段（`report.py:875` "## Model calls"）加一行 embedding 调用次数与缓存命中。embedding 不走 `llm_guard`，所以单独计。
- 机制族占比统计进报告（现在 `mechanism_coverage` 只数标签去重个数，见 `readings.py:326`；要改成给出族占比，并单列清单外的族——这正是计划第 515 行「报告里单列」的要求）。
- 查重拒绝率口径不变（`readings.py:358`）。
- 改道链路的**上下文轮数**进报告：每个槽位用了几轮对话、是否发生过上下文截断（截掉最早 N 轮）。
- `llm` 段按上面 7a 的要求分列「搜索期调用 / 查重调用」。

### 10. 配置与凭据的最终形态

- `.env`：`GFAGENT_EMBEDDING_API_KEY=<用户给的 key>`、`GF_EMBEDDING_BASE_URL=<base_url>`。
- `.env.example`：同样的键名，key 留空。
- 代码里**不出现** key 的任何片段。
- 错误信息里不出现 key、不出现请求正文。

## 测试与验收

### 新增 `test/scenarios/gf_quant/test_search_embedding.py`

1. `cosine` 的数学性质：自身 = 1.0；正交 = 0.0；对称；维度不等时抛异常。
2. `EmbeddingClient` 用**假 HTTP 层**（注入 transport，不打网络）：
   - 批量 8 条 → 返回 8 个向量，顺序对应输入。
   - 第 2 次尝试时第 1 次失败（`IncompleteRead`）→ 重试成功，且批量大小 ≤ 8（断言请求体条数）。
   - 连续失败 3 次 → 抛 `EmbeddingUnavailable`，**异常消息里不含 key、不含正文**（埋一个独特字符串断言其不在消息里）。
   - 返回条数与输入不符 → 抛。
   - 维度与配置不符 → 抛。
3. 向量表：写入→读回浮点值一致；`text_hash` 不符时视为过期；`record()` 覆盖一条记录后其向量被清除。
4. 回填脚本：幂等（跑两次，第二次全跳过）；`--dry-run` 不写库；失败时非零退出。

### 改写 `test/scenarios/gf_quant/test_search_novelty.py`

- **删除**那 6 条钉死旧算法的测试（旧函数本身也删了，测试留着必然 ImportError）：
  `test_retrieval_ranks_tag_overlap_first`、`test_retrieval_fills_the_rest_with_bigram_similarity`、
  `test_retrieval_honours_the_five_row_limit`、`test_retrieval_order_is_stable_for_equal_scores`、
  `test_bigram_similarity_is_symmetric_and_bounded`、`test_tag_match_outweighs_shared_wording`。
  替换为向量检索的等价断言：
  - 余弦相同时按 id 稳定排序（对应 `test_retrieval_order_is_stable_for_equal_scores`）
  - 取 5 条上限（对应 `test_retrieval_honours_the_five_row_limit`）
  - 向量检索能把「措辞不同、机制相同」的两条排到前面（用真实的一对：行业龙头先动 / 行业内龙头基本面领先）——这条是本次改造的核心验收
- `test_judge_prompt_shows_drafts_peers_and_recall` 改为断言新信息形状：
  - 提示词里有草稿的标题/论点/机制，**没有**「信号来源」「衰减期」
  - 库内近邻里有标题/论点/机制，**没有**「标签：」
  - 有机制族占比块，且写明占比之和大于 100%
  - **本轮 5 条草稿全部出现**（不再按标签重合度筛），每条带自己的 id
  - 提示词里**不再有**「本轮内部标签相近的草稿」这一行
- 新增 `nearest_id` 指向同批草稿的测试：
  - 模型判定「草稿 A 与同批草稿 B 重复」并给出 B 的 id → 该 id **被原样保留**（现状会被丢弃，这是本条改造的核心）
  - `known_ids` 含同批全部草稿 id
  - 判定为 novel 时 `nearest_id` 仍为空串
- 新增 5 次重写的行为测试：
  - 连续 5 次判重 → 槽位丢弃，`dropped_slots` 正确
  - 第 3 次重写被判 novel → 收下，且前两次失败被记录
  - **提示词里不再有独立的「失败提案块」**（这一块已取消，前几次失败靠对话历史携带）
  - `also=` 机制仍生效：前几次的重写稿确实出现在下一轮检索集里
  - 一次判定中 2 条被拒时，两条**各自独立**触发改道，互不提及对方的标题（这是现状语义，改造后仍成立）
- 新增失败语义测试：假 embedding 客户端抛 `EmbeddingUnavailable` → `ensure_novel` 抛出（不被吞）。

### 新增多轮上下文的测试（新建 `test/scenarios/gf_quant/test_search_context.py`）

1. **`former_messages` 真的传到了后端**：用假后端记录收到的 `former_messages` 参数，断言第 2 轮重写时它非空且长度 = 前两轮追加的 4 条。
2. **两份平行历史、系统提示词各自独立**：
   - 直觉侧那份的第 0 条是 `_SYSTEM`（直觉角色），查重侧那份的第 0 条是 `_JUDGE_SYSTEM`（查重角色）。
   - 直觉侧那份里，查重那轮的内容以「查重智能体说：」引述形式出现，**不是**裸的 assistant JSON（防止模型以为那话是自己说的）。
3. **`nearest_id` 被解析成标题**（这次改造的关键前提）：
   - 直觉侧历史的引述里出现的是重复对象的**标题**（如「与《存货周转与毛利率背离》重复」），**不是** `int_xxx` 这个裸 id。
   - 查重侧历史的引述里出现的是直觉稿子的**标题+论点+机制**，不是裸 JSON。
   - 变异：把引述改回裸 id → 这条变红。
4. **历史内容正确**：断言历史里同时有直觉那轮的 user/assistant 与查重那轮的 user/assistant（各有 role）。
5. **跨槽位隔离**：两条草稿各被判重时，A 的历史里**不含** B 的任何内容。
6. **第一次批量判定不带历史**：首轮 `judge(drafts)` 的 `former_messages` 是空。
7. **改道链路的判定提示词含本批其它 4 条**：否则查重看得见同批草稿却指不了 `nearest_id`。
8. **缓存键含历史**：`llm_guard.prompt_digest` 在 `former_messages` 不同时产出不同的摘要（否则第二次会命中第一次的缓存拿到过时答案）——这是最容易被漏掉、后果最严重的一条。
9. **上下文截断被记录**：历史超过底座的 10 条上限时，报告/日志里出现「上下文已截断，丢弃了最早 N 轮」，不静默截断。
10. **护栏旁路**：`LlmGuard` 的不计数通道被查重调用使用后，`calls` 不增长但 `uncounted_calls` 增长；旁路上的调用仍然受超时保护（塞一个慢的假调用，断言抛 `LlmCallTimeout`）。
11. **多轮真的接住了**（端到端）：假后端检查第 2 轮收到的 `former_messages` 里含有第 1 轮的 assistant 内容（证明历史不是空传）。

### 变异自证

每个新断言都要有对应的变异能变红：
- 把批量大小从 8 改成 20 → 批量上限测试变红
- 把重试次数改成 0 → 重试测试变红
- 把余弦换成标签 Jaccard → 语义检索测试变红
- 把 5 次重写改成 1 次 → 重写次数测试变红
- 把「失败提案传给判定方」去掉 → 上下文信息传递测试变红
- 把引述里的标题换回裸 `nearest_id` → 标题解析测试变红
- 把 `known_ids` 里的同批 id 去掉 → nearest_id 指向同批的测试变红
- 把「本轮 5 条全给」改回「按标签重合度筛」→ 全量呈现测试变红
- 把 `former_messages` 透传去掉 → 上下文测试变红
- 把 `prompt_digest` 里的历史去掉 → 缓存键测试变红
- 把旁路改成计数 → 护栏旁路测试变红

### 验收标准

1. `test/scenarios/gf_quant` 全绿。
2. 回填脚本跑完，92 条全部有向量，第二次跑幂等。
3. 用库里的真实 92 条跑一次检索对比，新法把十组同机制对全部排进前二（当前实测已达成，需在实现后复测确认未回归）。
4. 一次真实运行的判重环节，`EmbeddingUnavailable` 不发生；报告里有 embedding 调用次数与机制族占比。
5. 代码、提交、日志、报告里搜不到 key 的任何片段。
6. 同批互撞的 3 组历史案例，在新代码下重放时 `nearest_id` 指向同批的那条草稿，而不是被替换成库内第一近邻。
7. 一次真实的 5 次重写链路跑通后，从 sidecar 里能看到该槽位的完整对话轮次（每一轮的提问与回答），而不是只有最后一条结果。

## 未决与风险

- **向量维度与模型绑定**：表里存了 model 与 dimensions。换模型或换维度时，旧向量全部作废。`text_hash` 之外还要按 model 比对，不匹配即重算。回填脚本要支持 `--force` 重算。
- **库文件备份**：回填要写 `intuitions.sqlite`。动手前先复制一份到 `intuitions.sqlite.before_embedding_<日期>`（沿用现有的 `.before_real72_20261023` 惯例）。
- **批量断连的根因未查**：8 条一批是绕过症状。更小的批量（比如 4）是否更稳，需要在实现时用真实端点压测确认。响应体大小随维度走，1024 维 × 8 条 ≈ 330 KB。
- **embedding 调用不计入 200 次护栏**：`llm_guard` 只管对话调用。embedding 批次很少（每轮几条草稿 + 补齐缺失的历史），但接口失败会直接停整轮，与对话调用失败的处理方式不同，需要在报告里分开记。
- **工作区未提交改动与本改造的重叠**：`novelty.py` 的 `ensure_novel` 是两批改动的共同落点。实现前应先把现有未提交改动提交掉，避免混乱。
- **一轮的最坏耗时**：不设总上限后，5 条全被判重时一轮要 50 次重写 + 50 次判定串行跑完，按实测单次 80–275 秒推算是数小时量级。额度不受影响（额度只算回测/因子评估/审计），但真实运行的整体时长会明显拉长。

## 实施记录

实现完成后的落地情况：实际改了哪些文件、与原计划哪里不一样、跑出来是什么读数。

### 落地的文件

新增：

- `rdagent/scenarios/gf_quant/strategy/search/embedding.py`——向量服务客户端与向量表。单批硬顶 8 条，构造时拒绝更大的值而不是静默截断；失败按指数退避重试三次；异常文本里一旦出现凭据或请求正文就整段丢弃，只留异常类型；返回前校验条数与维度；向量表按「文本指纹 + 模型 + 维度」三项判断是否过期。
- `scripts/backfill_intuition_embeddings.py`——历史记录回填。八条一批，失败逐批记账；写库前自动备份一份带日期的副本；支持 `--dry-run`、`--force`、`--batch-size`；接口不可用退出码 2，有条目失败退出码 1。
- `test/scenarios/gf_quant/test_search_embedding.py`（22 条）。
- `test/scenarios/gf_quant/test_search_context.py`（15 条）。

改动：

- `rdagent/scenarios/gf_quant/conf.py`——七个配置项：默认的键名环境变量、服务地址、模型名、维度（1024）、单批上限、超时、重试次数。
- `strategy/search/novelty.py`——旧的字符二元组相似度、按标签重合的检索打分、旧近邻挑选、三个权重常量、同批标签配对函数与近邻上的标签重合字段整组删除，改余弦检索；库内缺向量的记录现算并回填；本轮被拒的旧稿仍然进候选池。判定提示词重做：草稿块只留标题、论点、机制，近邻块去标签去结果，另加全库十二族占比块与「本批其它草稿」块。改道改成每条槽位最多五次、一问一判、逐次串行，每次失败稿即时以「已拒」入库。每个槽位一份独立对话，两个智能体各持一份平行历史。
- `strategy/search/intuition.py`——改写返回带提示词与原始答复的结果对象；两个智能体的调用都能带历史，且都走护栏的不计数通道。
- `strategy/search/llm_guard.py`——缓存键把历史一并哈希进去；新增不计数通道，超时与缓存照旧生效，调用单独计数。
- `strategy/search/agent_source.py`——本轮记录带上每个槽位的对话轮数与截断情况，并附到该槽位最后一条改写事件上；「进过改写循环的槽位数」这个字段改名，与它实际装的东西一致。
- `strategy/search/readings.py`——机制覆盖从「这棵树用了几个不同标签」改成「全库十二族各自占比」，清单外的标签单列。
- `strategy/search/report.py`——模型调用分列「搜索期 / 查重（不计数）/ 向量服务」；加机制族占比表；加每个槽位的对话轮数与截断提示。
- `strategy/search/runner.py`——向量客户端注入点；本轮读数按槽位口径；报告里的族占比与判定提示词同源。
- `.env.example`——补上 `GFAGENT_EMBEDDING_API_KEY=`（留空）与 `GF_EMBEDDING_BASE_URL=`。
- `test/scenarios/gf_quant/test_m2bii_root_chain.py`——注入确定性的向量替身，根链不再碰端点。
- `test/scenarios/gf_quant/test_m4_report.py`——护栏计数里的不计数三项一起写进假载荷。
- `test/scenarios/gf_quant/test_report_readings.py`——机制覆盖按「全库族占比」的新口径重写，本轮读数按槽位口径断言。
- `test/scenarios/gf_quant/test_viewer_agent_stream.py`——同样注入向量替身，查看器那条链不碰端点。
- `test/scenarios/gf_quant/test_search_intuition.py`——改写返回形状改了，取值跟着改。
- `test/scenarios/gf_quant/test_search_novelty.py`——旧检索的用例整组换掉，改成向量检索、五次重写、同批指代与失败向上抛的断言。

### 与本计划的偏差

1. **每轮消息数（已修）**：初版把「对方的提问」和「对方的回答」各算一条，成了每轮四条。10 条上限只装得下两轮，第 3 次重写起模型看不见前两次为什么失败，正好背离 §7b 开头要解决的问题。已改为每轮两条——自己的提问（末尾接对方那一轮的引述）与自己的回答。五次重写最多用到八条历史（第 5 次调用时前四轮已完成），十条上限用不满，不触发截断；截断检测与报告里的提示保留为兜底。
2. **改道判定的「其它草稿」（已修）**：§7b 要求列出本批**另外 4 条**。初版只排除了正在判定的重写稿，本槽原稿还在列表里，成了 5 条。已改为原稿与重写稿都排除。原稿仍随 `also` 进召回候选，排进近邻前五时照旧可以被 `nearest_id` 指向。
3. **数据漂移（未修，记录在此）**：本计划按当时 92 条的库写。落地时库已涨到 249 条，期间有真实运行持续写入。十组同机制检索对比：在计划当时的 92 条快照上全部排进前二；在今天 249 条的库上是 8/10 排进前二，落出的两组被 10-27 之后新入的近重复行挤到后面，仍在顶部区间。向量端点可复现：同一文本重算余弦 = 1.0000。
4. **改道中途断掉的记录（已修，真实运行 dedupcheck1 暴露）**：一个槽位前几次重写都成功了、后面某次没产出可用草稿时，journal 里只剩最后一个 `dropped=True`，没有一行说明断在第几次、为什么断；那条原因只写在「一次都没成功过」的槽位上。已改为：任何一次重写没产出草稿都在 journal 写一条 `rewrite_no_draft` 事件，带上已完成的轮数、断在第几次、以及解析器或校验的原句。顺带把「重复了本槽位更早的某一稿」从「只与紧邻上一次比」改成与整个槽位已产出的所有 id 比——真实运行里第 5 次重写原样返回了第 1 次的内容，旧写法不会拒绝它。

### 实测结果

- `test/scenarios/gf_quant` 全量：2018 passed, 0 failed（`-n 6 -q`，23 分 49 秒）。
- 回填（独立核查执行）：218 条走了一遍，其中新算 3 条、跳过 215 条；第二遍全跳过，幂等。
- 向量表无过期向量：文本指纹、模型、维度三项都对得上。
- 代码、日志、报告里搜不到 key 的任何片段。
- 变异自检：把关键实现逐个改坏后，对应断言逐条变红；还原后源文件 sha256 与改前逐字节一致。
