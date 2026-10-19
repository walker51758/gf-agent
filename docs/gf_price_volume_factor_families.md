# 价量族因子提案的表达式与提案自述

数据范围 `round_2223_expanded` 三批共 210 条提案里的 105 条价量提案，评估窗口 2022-01-04 至 2023-12-29（484 个交易日），门槛口径为在役 8 道，即十道门槛中停用 `annual_rank_ic_years` 与 `turnover`，`observations` 用窗口上界 483、`annual_min_matching_sign_years` 用 2。每节的假设文字取自提案契约自身的 `hypothesis` 字段，逐条原文照录，未作翻译、改写或删减；105 条全部非空，其中 103 条英文、1 条中文、1 条中英混排。

## 一、非流动性·成交额分母（Amihud 型）

结构是把当日收益的绝对值除以当日成交额，再取 20 日时间均值。比值的量纲是每单位成交额对应的价格变动幅度，取值随成交活跃度上升而下降。组 B 把分子换成日内相对振幅 `(adjhigh - adjlow) / adjclose`，分母不变。

**组 A｜收益绝对值/成交额的时间均值**

主体表达式 `ts_mean(abs(pct_change(adjclose, 1)) / (amount + 1), 20)`。变体共 5 种写法、18 条提案：外层加一层截面秩 `cs_rank(...)`；分母改用 `amount` 原值；分母改用 `amount / 1e8 + 1` 做量纲缩放；`pct_change` 与 `amount` 各滞后一个交易日（`delay(adjclose, 1)`、`delay(amount, 1)`）。

`ts_mean(abs(pct_change(adjclose, 1)) / (amount + 1), 20)`
- 序 15 `Amihud_Illiquidity`：Stocks with higher price impact per unit of trading volume (less liquid) tend to have higher expected returns.
- 序 42 `Amihud_Illiquidity_20`：Higher illiquidity (price impact per unit amount) predicts higher expected returns.
- 序 90 `PV_Amihud_20`：Illiquidity (absolute return per unit amount) is priced cross-sectionally in China A-shares; stocks with persistently high Amihud illiquidity earn a premium, and the effect is causal because it uses only past returns and past traded amount.
- 序 102 `AmihudIlliquidity20`：The average absolute return per unit of amount (Amihud illiquidity) over 20 days is positively associated with future returns because less liquid stocks command a liquidity premium.
- 序 113 `illiq_amount_20`：Stocks with high absolute price impact per unit traded amount are illiquid and earn a premium; averaging absolute daily return per unit amount over 20 days yields a causal illiquidity proxy.
- 序 138 `Illiquidity_Proxy_20D`：Stocks with higher average absolute return per unit of trading amount (Amihud illiquidity) earn higher subsequent returns due to liquidity risk premium.
- 序 163 `amihud_illiq_20d_v2`：Absolute return per unit of trading amount proxies for price impact and illiquidity. Stocks with higher illiquidity over the past 20 days earn higher subsequent returns due to the illiquidity premium, while highly liquid stocks underperform.

`cs_rank(ts_mean(abs(pct_change(adjclose, 1)) / (amount + 1), 20))`
- 序 21 `amihud_illiquidity_rank_20d`：Illiquidity, measured as the average absolute daily return per unit of traded amount over the past month, commands a cross-sectional risk premium; ranking this price-impact proxy captures the illiquidity premium in A-shares.
- 序 37 `amihud_illiquidity_pressure`：Stocks whose price moves are large relative to traded amount are illiquid and build up a liquidity-risk premium; a rolling average of absolute return per unit amount, cross-sectionally ranked, proxies this illiquidity pressure and predicts higher expected returns.
- 序 55 `amihud_illiquidity_20d`：Amihud非流动性越高，单位成交额引起的价格波动越大，对应流动性溢价与横截面收益差异。
- 序 97 `amihud_illiq_rank`：Amihud-style illiquidity (absolute return per unit of traded amount) captures price impact and is a persistent cross-sectional premium in A-shares; stocks requiring more price movement per unit of amount command higher expected returns. Cross-sectional ranking of the 20-day mean illiquidity gives the factor.
- 序 159 `Illiquidity_Premium`：Stocks with higher average absolute return per unit of trading amount (Amihud illiquidity) earn a premium; rank positively.
- 序 180 `amihud_illiquidity_rank`：Stocks with high recent price impact per unit of traded amount (Amihud illiquidity) command a liquidity premium; cross-sectional rank extracts this premium.
- 序 186 `range_volume_illiquidity_20d`：When a given traded amount moves the close by a large absolute return, the stock is illiquid and carries a persistent illiquidity premium. Averaging the absolute daily return per unit of amount over 20 days, then cross-sectionally ranking it, yields a slow-moving, causal price-impact measure that is distinct from raw volatility because it is normalised by actual traded value.

`cs_rank(ts_mean(abs(pct_change(adjclose, 1)) / amount, 20))`
- 序 26 `amihud_illiquidity_20`：Amihud illiquidity, the absolute daily return per unit of traded amount, measures price impact; stocks with persistently high illiquidity carry a premium, so the cross-sectional rank should be positively related to future returns.
- 序 31 `amihud_illiquidity`：Stocks with higher price impact per unit traded amount (Amihud illiquidity) earn a persistent cross-sectional premium.

`cs_rank(ts_mean(abs(pct_change(delay(adjclose, 1), 1)) / (delay(amount, 1) + 1), 20))`
- 序 127 `amihud_illiq_20d`：Average absolute return per unit of lagged trading amount over 20 days measures illiquidity; higher illiquidity predicts higher returns due to liquidity premium.

`cs_rank(ts_mean(abs(pct_change(adjclose, 1)) / (amount / 1e8 + 1), 20))`
- 序 210 `amihud_illiquidity_amount_20d`：Amihud illiquidity (absolute return per unit of traded amount) is priced in China A-shares; less liquid stocks earn higher expected returns.


**组 B｜日内区间/成交额的时间均值**

主体表达式 `cs_rank(-1 * ts_mean((adjhigh - adjlow) / adjclose / (amount + 1), 20))`，1 条提案。

`cs_rank(-1 * ts_mean((adjhigh - adjlow) / adjclose / (amount + 1), 20))`
- 序 150 `range_per_amount_rank_20d`：A wide high-low range achieved on relatively low trading amount indicates thin, easily-dislocated pricing (distribution/illiquidity); its 20-day average, cross-sectionally ranked and negated, captures the illiquidity premium reversal without relying on the failed amihud-style panel.


该类在本批 105 条价量提案中的表现：提案 19 条，去重后表达式 6 个，在役 8 道门槛全过 19 条，无失败门槛。

## 二、非流动性·换手率分母

结构与第一类同源，分母换成换手率：当日收益绝对值除以换手率，再取时间均值。换手率是成交额相对流通股本的比例，不同流通盘规模之间的成交活跃度差异在这个比值里被归一。

**组 A｜收益绝对值/换手率的时间均值**

主体表达式 `ts_mean(abs(pct_change(adjclose, 1)) / turnover, 20)`。变体共 3 种写法、3 条提案：分母加极小常数（`turnover + 0.000001`、`turnover + 0.001`）；外层再套 `ts_zscore(..., 60)`。

`ts_mean(abs(pct_change(adjclose, 1)) / (turnover + 0.000001), 20)`
- 序 8 `amihud_illiq_20`：Average absolute return per unit turnover proxies Amihud illiquidity; higher illiquidity predicts weaker forward returns in A-shares because the premium is compensated by higher transaction costs and overreaction reversal.

`ts_mean(abs(pct_change(adjclose, 1)) / turnover, 20)`
- 序 107 `illiquidity_20`：Higher illiquidity (price impact per unit turnover) predicts higher future returns due to illiquidity premium.

`ts_zscore(ts_mean(abs(pct_change(adjclose, 1)) / (turnover + 0.001), 20), 60)`
- 序 153 `amihud_turnover_illiq_z60`：A rolling Amihud-style illiquidity measure (absolute daily return per unit of turnover) captures price impact; shocks of this measure relative to its own 60-day history proxy time-varying liquidity risk and predict cross-sectional return differences (illiquidity premium).


该类在本批 105 条价量提案中的表现：提案 3 条，去重后表达式 3 个，在役 8 道门槛全过 0 条；失败门槛集中在方向调整 Sharpe（3/3），其次为 `abs_rank_icir`（2/3）。

## 三、换手率

结构只用换手率自身的时序形态，不带价格腿。本批出现四种形态：水平（均值或 z 分数）、相对水平（短窗均值与长窗均值之比）、离散度（滚动标准差与变异系数），以及对数变换后的同类量。

**组 A｜换手率水平与冲击**

主体表达式 `-1 * ts_zscore(turnover, 20)`。共 13 种写法、13 条提案：窗口取 10 或 60；前缀取负号写成 `-` 或 `-1 *` 两种等价形式；外层套 `cs_zscore(...)` 或 `cs_rank(...)`；对 `log(turnover + 1)` 先做对数压缩再取 z 分数；对 5 日或 20 日均值取截面秩后取负；对 5 日均值做 60 日 z 分数。其中一条为正号 `ts_zscore(turnover, 20)`。

`-cs_rank(ts_mean(turnover, 20))`
- 序 3 `turnover_rank_20`：Cross-sectional rank of 20-day average turnover captures liquidity/speculation; high turnover predicts lower future returns (liquidity premium).

`-1 * ts_zscore(turnover, 10)`
- 序 20 `turnover_zscore_reversal_10d`：Turnover that is abnormally high relative to its own recent distribution signals crowded retail speculation and attention-driven overpricing; the negative of the 10-day turnover z-score should predict lower forward returns.

`-ts_mean(turnover, 5)`
- 序 43 `Turnover_Reversal_5`：Short-term high turnover indicates overreaction and predicts negative future returns.

`cs_rank(ts_zscore(log(turnover + 1), 20))`
- 序 54 `turnover_shock_reversal_20d`：异常换手率冲击反映短期过度交易，随后存在反转；对对数换手率做20日时序标准化后再横截面排序。

`ts_zscore(turnover, 20)`
- 序 65 `Turnover_Zscore_20`：Abnormally high turnover relative to recent history indicates attention and potential reversal.

`-ts_zscore(ts_mean(turnover, 5), 60)`
- 序 80 `turnover_z_rev_60`：Short-term turnover spikes above a stock's own 60-day turnover distribution indicate transient attention and mean-revert; high normalized turnover predicts lower forward returns, complementing the Amihud illiquidity exposure.

`cs_rank(-ts_mean(turnover, 20))`
- 序 85 `turnover_reversal_20d`：High recent average turnover indicates speculative overvaluation and predicts lower future returns.

`-1 * ts_zscore(ts_mean(turnover, 5), 60)`
- 序 92 `PV_Turnover_Shock`：Short-horizon turnover spikes relative to the stock's own 60-day turnover distribution proxy attention-driven overreaction; the rolling z-score of 5-day mean turnover is causal and negatively predicts subsequent returns.

`-1 * ts_zscore(log(turnover + 1), 20)`
- 序 96 `turnover_zscore_reversal`：A sharp short-term spike in turnover relative to its own 20-day norm proxies for retail attention-driven overreaction in China A-shares; such spikes are followed by negative drift. Hence the negated rolling z-score of log turnover is expected to positively predict forward returns.

`-ts_zscore(turnover, 20)`
- 序 122 `turnover_zscore_reversal_20`：Short-term extreme turnover reflects over-attention and crowded trading; a high 20-day turnover z-score predicts negative next-period returns, so the factor is negated.

`-cs_zscore(ts_zscore(turnover, 20))`
- 序 167 `Turnover_Shock_20`：Abnormal turnover relative to its own 20-day baseline proxies attention-driven overreaction. Extreme positive turnover shocks tend to be followed by short-horizon reversal as the attention effect decays, so the negated cross-sectional z-score of the turnover z-score should earn positive next-period returns.

`-1 * ts_zscore(turnover, 20)`
- 序 172 `turnover_zscore_reversal_20d`：Extreme short-term turnover relative to its 20-day history signals speculative overheating, predicting negative future returns.

`-ts_zscore(turnover, 60)`
- 序 203 `turnover_zscore_reversal_60`：Turnover measured against a stock's own 60-day history isolates abnormal attention. Extreme positive turnover z-scores mark overreaction episodes that revert over the following weeks, so the negative z-score is used as a causal reversal signal independent of the cross-sectional level of liquidity.


**组 B｜换手率相对水平（短窗/长窗之比）**

主体表达式 `ts_mean(turnover, 5) / ts_mean(turnover, 20)`。共 5 种写法、5 条提案：长窗换成 60 日；比值减一后取负；外层加 `cs_rank(...)`；整体取负。分子分母同源，市值与流通盘的影响在比值里被约掉。

`ts_mean(turnover, 5) / ts_mean(turnover, 20)`
- 序 74 `Turnover_Surge_5_20`：Short-term turnover relative to its one-month baseline captures informed/attention-driven participation; a rising ratio predicts near-term outperformance before liquidity normalises.

`cs_rank(-ts_mean(turnover, 5) / (ts_mean(turnover, 60) + 1))`
- 序 133 `turnover_reversal_5_60`：Short-term turnover spikes relative to a stock's own baseline reflect overattention and predict short-term reversal; low recent turnover relative to its 60-day average is favoured.

`-cs_rank(ts_mean(turnover, 5) / (ts_mean(turnover, 20) + 1e-12))`
- 序 143 `turnover_shock_5d_20d`：Short-term turnover spikes relative to a longer baseline signal speculative excess, predicting negative future returns. Causal: 5-day mean turnover divided by 20-day mean turnover.

`cs_rank(-ts_mean(turnover, 5) / (ts_mean(turnover, 20) + 1))`
- 序 181 `turnover_acceleration_reversal`：Turnover expansion relative to its own recent baseline signals attention-driven overreaction and predicts negative short-term returns.

`-1 * (ts_mean(turnover, 5) / (ts_mean(turnover, 20) + 0.0001) - 1)`
- 序 199 `turnover_accel_5_20`：Attention-driven liquidity shocks are transient: when the 5-day average turnover rises far above its 20-day baseline, retail crowding pushes prices above fair value and subsequent returns are lower, so the acceleration ratio is a negative predictor of future returns.


**组 C｜换手率离散度**

主体表达式 `ts_std(turnover, 20) / ts_mean(turnover, 20)`。共 4 种写法、4 条提案：分母加 `1e-6`；写成 `ts_std * inverse(ts_mean)` 的倒数形式再取截面秩；对 `log(turnover + 1)` 取 20 日标准差并整体取负。

`cs_rank(-ts_std(turnover, 20) * inverse(ts_mean(turnover, 20)))`
- 序 47 `TurnoverDispersion`：Unstable turnover (high dispersion relative to its mean) signals speculative churn and a weak holder base; such stocks underperform, so the negative of turnover dispersion is a positive cross-sectional predictor.

`ts_std(turnover, 20) / (ts_mean(turnover, 20) + 1e-6)`
- 序 140 `Turnover_Volatility_20D`：High volatility of turnover relative to its mean signals unstable investor attention and overreaction, predicting lower future returns.

`-ts_std(log(turnover + 1), 20)`
- 序 148 `turnover_vol_20`：Elevated volatility of turnover signals speculative churn and lottery-like trading, which historically underperforms in the A-share cross-section; therefore the factor takes the negative of the 20-day rolling standard deviation of log turnover.

`ts_std(turnover, 20) / ts_mean(turnover, 20)`
- 序 176 `turnover_cv_20`：The 20-day coefficient of variation of turnover measures instability of trading activity. Erratic, spiky turnover signals fragile retail attention (chasing/high churn) that empirically precedes negative short-horizon returns, while stable turnover reflects steady accumulation. Computed entirely from lagged turnover, it is causal and orthogonal to the existing illiquidity level factor.


该类在本批 105 条价量提案中的表现：提案 22 条，去重后表达式 22 个，在役 8 道门槛全过 0 条；失败门槛集中在方向调整 Sharpe（22/22）与 `abs_rank_icir`（20/22），其次为 `abs_rank_ic`（19/22）与符号一致（9/22）。

## 四、换手率×价格

结构由两条腿组合而成，一条价格腿（日收益、区间收益、价格位置或价格变动方向），一条换手率腿（水平、z 分数或相对水平），组合方式为相乘、加权或相减。

**组 A｜换手率条件化的价格反转**

主体表达式 `-1 * pct_change(adjclose, 5) * ts_rank(turnover, 20)`。共 8 种写法、8 条提案：价格腿换成 5 日累计收益的截面秩、日收益的 5 日均值、或日收益的 20 日均值；换手率腿换成 `cs_zscore(ts_mean(turnover, 20))`、`cs_rank(ts_mean(turnover, 5))`、`cs_rank(turnover / ts_mean(turnover, 20))`、`ts_zscore(turnover, 20)`；外层加 `cs_rank(...)`。

`-1 * cs_zscore(pct_change(adjclose, 5)) * cs_zscore(ts_mean(turnover, 20))`
- 序 30 `turnover_reversal`：Short-term price reversal is stronger for stocks with elevated recent turnover; recent winners with high turnover subsequently underperform.

`-1 * cs_rank(ts_sum(pct_change(adjclose, 1), 5)) * cs_rank(ts_mean(turnover, 5))`
- 序 36 `volume_confirmed_short_reversal`：Short-horizon price reversal is stronger when it occurs on high turnover, because elevated volume signals an inventory-driven overreaction that mean-reverts as liquidity providers unwind; scaling reversal by turnover rank isolates this effect cross-sectionally.

`-1 * ts_mean(pct_change(adjclose, 1), 5) * ts_rank(turnover, 20)`
- 序 106 `turnover_reversal_5_20`：High recent returns combined with high turnover predict reversal; short-term reversal is stronger when turnover is high.

`-1 * pct_change(adjclose, 5) * ts_rank(turnover, 20)`
- 序 112 `turnover_weighted_reversal_5_20`：Short-horizon reversal is stronger for high-turnover overreaction and weaker for low-turnover drift; weighting the 5-day return by the 20-day turnover rank isolates liquidity-driven overreaction in China A-shares.

`-1 * pct_change(adjclose, 5) * cs_rank(turnover / ts_mean(turnover, 20))`
- 序 152 `turnover_amplified_reversal_5_20`：Short-term reversal is stronger and more informative when driven by abnormally high turnover (speculative demand); scaling the 5-day return by the stock's turnover rank amplifies the reversal signal for crowded high-turnover moves and dampens it for quiet, low-turnover drifts.

`cs_rank(ts_mean(turnover, 5) / ts_mean(turnover, 20) * sign(delta(adjclose, 5)))`
- 序 158 `Turnover_Momentum`：Increasing turnover relative to its recent average, combined with positive price momentum, indicates sustained buying pressure.

`-1 * ts_zscore(pct_change(adjclose, 5), 20) * cs_rank(ts_zscore(turnover, 20))`
- 序 185 `volume_confirmed_reversal_10d`：A 5-day price move that occurs on unusually high turnover is more likely to be an exhaustion move than the same move on low turnover. Scaling the negated short-horizon return by a cross-sectional rank of turnover z-score produces a reversal signal that is amplified precisely when the price-volume evidence is strongest, and attenuated in quiet markets.

`cs_rank(-1 * pct_change(adjclose, 5) * ts_zscore(turnover, 20))`
- 序 190 `PV_TurnoverReversal_5_20`：Short-term price reversal is stronger for stocks with abnormally high turnover, consistent with overreaction and attention-driven buying; turnover-adjusted reversal should be cross-sectionally informative.


**组 B｜成交量加权的价格动量**

主体表达式 `ts_sum(pct_change(adjclose, 1) * turnover, 20) / ts_sum(turnover, 20)`。共 3 种写法、3 条提案：价格与换手率各滞后一个交易日；写成 20 日均收益与 20 日均换手率相乘后取截面秩。加权方向与组 A 相反，这一组是换手率高的交易日权重更大。

`ts_sum(pct_change(adjclose, 1) * turnover, 20) / ts_sum(turnover, 20)`
- 序 101 `TurnoverWeightedMomentum20`：Volume-weighted returns over the past 20 days capture informed trading activity; stocks with high turnover-weighted momentum continue to outperform due to persistent buying pressure.

`cs_rank(ts_mean(pct_change(delay(adjclose, 1), 1) * delay(turnover, 1), 20))`
- 序 128 `turnover_weighted_momentum_20d`：Turnover-weighted average lagged return over 20 days captures conviction behind price moves; high values indicate strong buying pressure and continuation.

`cs_rank(ts_mean(pct_change(adjclose, 1), 20) * ts_mean(turnover, 20))`
- 序 209 `turnover_adj_momentum_20d`：Momentum is stronger when accompanied by high turnover; turnover-adjusted momentum predicts future returns better than raw momentum.


**组 C｜换手率与价格的标准化价差**

主体表达式 `ts_zscore(turnover, 20) - ts_zscore(pct_change(adjclose, 1), 20)`，共 2 条提案，另一条写法把价格腿换成 20 日价格位置的 z 分数。两条腿各自去量纲后相减。

`ts_zscore(turnover, 20) - ts_zscore(pct_change(adjclose, 1), 20)`
- 序 25 `turnover_price_divergence_20`：When 20-day turnover z-score runs ahead of the 1-day-return z-score, trading activity is not confirmed by price gains, signalling distribution/liquidity-driven churn; such stocks should underperform over the next weeks (negative sign implied by the subtraction).

`ts_zscore(ts_rank(adjclose, 20), 20) - ts_zscore(turnover, 20)`
- 序 118 `turnover_price_position_zscore_20d`：When a stock's price is high relative to its own 20-day range but turnover is low, it indicates quiet accumulation; when price is low with high turnover, it signals panic selling. The z-scored difference of price rank minus turnover z-score captures this divergence.


**组 D｜换手率与价格位置、方向的乘性交互**

共 2 条提案，价格腿退化为位置或方向符号，换手率腿充当门控。

`-1 * ts_zscore(turnover, 20) * ts_rank(adjclose, 20)`
- 序 14 `Turnover_Reversal`：Stocks with abnormally high turnover relative to their recent history tend to experience short-term price reversals due to overreaction.

`-1 * ts_zscore(turnover, 20) * sign(delta(adjclose, 5))`
- 序 60 `turnover_shock_price_reversal`：A turnover z-score spike relative to its own 20-day norm, combined with the sign of the recent 5-day price change, identifies crowded speculative demand (high abnormal turnover after a run-up) that subsequently reverses. Negating the product gives a positive value for high-turnover losers, i.e. the expected reversal direction.


**组 E｜日内价格位置加权的换手率**

1 条提案，权重是收盘价在 20 日区间中的相对位置。

`ts_sum(turnover * (adjclose - ts_min(adjlow, 20)) / (ts_max(adjhigh, 20) - ts_min(adjlow, 20) + 0.0001), 20) / (ts_sum(turnover, 20) + 0.0001)`
- 序 200 `volume_weighted_close_position_20`：Turnover-weighted position of the close inside its 20-day high-low channel measures whether demand absorbs supply at the top of the range; heavy-volume closes near the high signal genuine accumulation, while high positions built on thin volume indicate exhaustion.


该类在本批 105 条价量提案中的表现：提案 16 条，去重后表达式 16 个，在役 8 道门槛全过 0 条；失败门槛集中在 `abs_rank_icir`（16/16）、方向调整 Sharpe（15/16）与回撤（15/16），方向调整年化 13/16、`abs_rank_ic` 12/16。

## 五、价量相关

结构是两条序列的滚动相关系数，价格腿取日收益或价格水平，成交量腿取日成交量、其对数或截面秩，窗口取 10、20 或 60 日。相关系数去掉了量纲与水平，取值落在 [−1, 1]。

**组 A｜收益与成交量的滚动相关**

主体表达式 `ts_corr(pct_change(adjclose, 1), pct_change(volume, 1), 20)`，共 14 种写法、22 条提案。变体分四类：整体取负得到反转方向（`-1 *`、`-` 两种等价写法）；外层加 `cs_rank(...)` 或 `cs_zscore(...)`；窗口取 10；成交量腿换成原始 `volume`、`log(volume)` 或 `signed_log(volume)`，价格腿换成日内区间 `(adjhigh - adjlow) / adjclose`，以及两腿互换次序。

`ts_corr(pct_change(adjclose, 1), pct_change(volume, 1), 20)`
- 序 7 `pv_corr_20`：A negative 20-day correlation between daily returns and daily volume changes signals price moves on weak volume (fragile rallies / exhausted selloffs); cross-sectionally lower values should mean-revert and outperform in the next horizon.
- 序 44 `Price_Volume_Corr_20`：Negative correlation between price and volume signals distribution and predicts lower future returns.
- 序 73 `Volume_Price_Corr_20D`：A negative rolling correlation between daily returns and daily volume changes signals accumulation under selling pressure (volume up as price falls), predicting positive forward returns; strongly positive correlation reflects speculative chasing and subsequent reversal.
- 序 105 `vpc_20`：Positive correlation between daily returns and volume changes indicates stronger trend; negative correlation suggests weakening trend.
- 序 117 `pv_trend_consistency_20d`：Stocks where daily returns and volume changes are positively correlated over the past 20 days reflect informed accumulation and continued momentum, while negative correlation signals distribution or exhaustion. The factor uses only lagged, point-in-time data and is causal.
- 序 137 `volume_price_corr_20`：A positive rolling correlation between daily returns and daily volume changes indicates informed accumulation; stocks with higher correlation tend to continue outperforming over the next week.
- 序 151 `pv_corr_ret_vol_20`：The 20-day rolling correlation between daily price returns and daily volume changes proxies informed flow: positive co-movement (volume expanding on up days, contracting on down days) indicates trending accumulation and predicts continuation, while low/negative co-movement flags noisy or distributional trading.

`-1 * ts_corr(pct_change(adjclose, 1), pct_change(volume, 1), 20)`
- 序 19 `pv_corr_reversal_20d`：Short-horizon return-volume co-movement reflects crowding: when price increases are accompanied by rising volume, the move is more likely to be a demand shock that subsequently reverses. Taking the negative of a 20-day rolling correlation between daily returns and daily volume changes bounds the position into a contrarian, low-turnover price-volume signal that is point-in-time and causal.
- 序 111 `pv_corr_divergence_20`：When daily price changes and volume changes are negatively correlated over the past month, price moves lack volume confirmation and are prone to reversal; short high-divergence names and go long low-divergence names.

`cs_rank(-ts_corr(pct_change(adjclose, 1), pct_change(volume, 1), 20))`
- 序 46 `VolPriceCorrReversal`：Short-term correlation between returns and volume changes captures crowding: stocks whose price moves are strongly confirmed by volume changes are more overbought and prone to reversal in China A-shares; the cross-sectional rank of the negative correlation should be positively related to forward returns.
- 序 52 `vol_price_corr_rev_20`：Negative rolling correlation between daily returns and volume changes indicates accumulation (volume rising on down days); positive correlation indicates crowded momentum that subsequently reverses.

`-1 * cs_zscore(ts_corr(pct_change(adjclose, 1), pct_change(volume, 1), 10))`
- 序 32 `volume_price_corr_reversal`：A negative rolling correlation between daily returns and volume changes signals weak conviction and predicts subsequent reversal.

`-ts_corr((adjhigh - adjlow) / adjclose, volume, 20)`
- 序 81 `range_volume_climax_20`：A wide high-low daily range accompanied by heavy volume marks a climax of disagreement; the correlation between intraday range and volume over 20 days is negatively related to future returns.

`cs_rank(-ts_corr(pct_change(adjclose, 1), volume, 20))`
- 序 86 `volume_price_corr_20d`：Stocks whose volume is negatively correlated with daily returns (high volume on down days) are undervalued and outperform.

`-ts_corr(pct_change(adjclose, 1), log(volume), 20)`
- 序 100 `VolumePriceCorrReversal20`：A negative 20-day correlation between daily returns and log volume indicates rallies lacking volume confirmation, which tend to reverse; thus short-term future returns are higher for stocks with more negative correlation.

`-ts_corr(pct_change(volume, 1), pct_change(adjclose, 1), 20)`
- 序 123 `volume_price_divergence_20`：When volume changes and returns are negatively correlated over 20 days, price moves lack volume confirmation and tend to reverse; the negated rolling correlation captures this divergence.

`cs_zscore(-ts_corr(pct_change(adjclose, 1), pct_change(volume, 1), 20))`
- 序 142 `price_volume_corr_rev_20d`：Negative rolling correlation between price changes and volume changes indicates divergence; low/negative correlation predicts reversal or lower future returns. Causal: rolling 20-day correlation of past daily changes.

`-ts_corr(pct_change(adjclose, 1), pct_change(volume, 1), 20)`
- 序 147 `pv_corr_rev_20`：In China A-shares, high short-term co-movement between daily price changes and volume changes reflects trend-chasing speculation; low (negative) correlation between pct_change(adjclose) and pct_change(volume) over 20 days predicts subsequent reversal outperformance, so the factor is defined as the negative of the rolling correlation.

`-cs_rank(ts_corr(pct_change(adjclose, 1), signed_log(volume), 10))`
- 序 157 `PV_Corr_Reversal`：Short-term negative correlation between price changes and volume indicates selling exhaustion; low or negative correlation predicts reversal.

`ts_corr(pct_change(volume, 1), pct_change(adjclose, 1), 20)`
- 序 189 `PV_VolReturnCorr_20`：Rolling correlation between daily volume changes and returns proxies informed trading intensity; more negative correlation reflects selling pressure absorbed by smart money and predicts subsequent price recovery.

`-1 * cs_rank(ts_corr(pct_change(volume, 1), pct_change(adjclose, 1), 20))`
- 序 196 `volume_return_corr_20d`：Stocks whose volume changes co-move with price changes are in crowded momentum phases prone to reversal, so the negative cross-sectional rank of the 20-day volume-return correlation should have a positive forward return spread.

`cs_rank(ts_corr(pct_change(adjclose, 1), pct_change(volume, 1), 20))`
- 序 208 `pv_corr_vol_ret_20d`：Stocks whose volume changes are negatively correlated with price changes (price rises on declining volume) tend to have weaker conviction and underperform; cross-sectional rank of the rolling correlation captures volume-price confirmation.


**组 B｜价格水平与成交量的滚动相关**

主体表达式 `ts_corr(adjclose, volume, 20)`，共 6 种写法、7 条提案：取负、外层加 `cs_rank(...)`、两腿先取 10 日时序秩再求相关、以及 60 日与 10 日两个窗口的相关之差。价格腿取价格水平。

`-1 * ts_corr(adjclose, volume, 20)`
- 序 59 `pv_corr_reversal_20`：When price moves are not confirmed by volume, the 20-day price-volume correlation turns low or negative, indicating the move is driven by transient order flow rather than persistent accumulation. Such names should revert more strongly at short horizons, so the factor is the negated rolling correlation (short/low correlation implies a high factor value and expected positive return).
- 序 139 `Volume_Price_Corr_Reversal_20D`：Negative rolling correlation between price and volume indicates lack of confirmation; such stocks tend to revert upward, so the negative correlation is a positive predictor.

`-1 * cs_rank(ts_corr(adjclose, volume, 20))`
- 序 38 `price_volume_decorrelation`：A negative rolling correlation between price and volume indicates price moves unsupported by participation (distribution or absorption), which tends to reverse; cross-sectionally ranking the negative 20-day price-volume correlation yields a causal divergence signal.

`ts_corr(adjclose, volume, 20)`
- 序 64 `PV_Corr_20`：Short-term negative price-volume correlation indicates distribution and predicts negative returns; positive indicates accumulation.

`-ts_corr(adjclose, volume, 20)`
- 序 79 `pv_corr_20_neg`：In China A-shares, stocks whose 20-day price and volume move together tend to be crowded/speculative and subsequently underperform; a low (or negative) price-volume correlation predicts positive future returns.

`-1 * ts_corr(ts_rank(adjclose, 10), ts_rank(volume, 10), 20)`
- 序 91 `PV_VolumePriceCorr_Rev`：A negative 20-day correlation between ranked price and ranked volume indicates distribution/absorption of supply by rising volume on down days; such stocks tend to mean-revert, so the negated correlation is a causal reversal signal.

`ts_corr(adjclose, volume, 60) - ts_corr(adjclose, volume, 10)`
- 序 173 `pv_corr_divergence_10_60`：When short-term price-volume correlation exceeds long-term correlation, momentum is exhausted and reversal is likely; the spread predicts returns.


该类在本批 105 条价量提案中的表现：提案 29 条，去重后表达式 20 个，在役 8 道门槛全过 0 条；失败门槛集中在 `abs_rank_icir`（29/29）与方向调整 Sharpe（28/29），方向调整年化 12/29、回撤 9/29。

## 六、成交量与资金流

结构由两类求和构成：一类把成交量或成交额乘以价格变动的符号后累积，得到带方向的净成交压力；另一类用成交量或日内价格位置给价格序列加权。

**组 A｜带符号的成交量与成交额累积**

主体表达式 `ts_sum(sign(delta(adjclose, 1)) * volume, 20) / (ts_sum(volume, 20) + 1)`，共 5 种写法、5 条提案：外层加 `cs_rank(...)` 或 `cs_zscore(...)`；成交量的变化率带符号后累积（`sign(pct_change(adjclose, 1)) * pct_change(volume, 1)`）；把成交量换成成交额并整体取负。

`ts_sum(sign(delta(adjclose, 1)) * volume, 20) / (ts_sum(volume, 20) + 1)`
- 序 1 `vpt_20`：Cumulative signed volume flow over 20 days, normalized by total volume, captures buying/selling pressure; positive values predict upward price continuation.

`ts_sum(sign(pct_change(adjclose, 1)) * pct_change(volume, 1), 10)`
- 序 9 `volume_confirmed_move_10`：The signed cumulative volume change aligned with the sign of daily returns measures conviction behind price moves; strongly confirmed moves tend to over-extend and reverse, so lower (weak-confirmation) readings are preferred.

`cs_rank(ts_sum(sign(delta(adjclose, 1)) * volume, 20) / (ts_sum(volume, 20) + 1))`
- 序 132 `signed_volume_pressure_20`：Cumulative signed volume over the past month proxies for persistent buying pressure; stocks with stronger net signed-volume relative to total volume tend to continue outperforming.

`cs_zscore(ts_sum(sign(delta(adjclose, 1)) * volume, 20) / (ts_sum(volume, 20) + 1))`
- 序 168 `OBV_Pressure_20`：Volume-weighted signed return direction over 20 days (an On-Balance-Volume style accumulator) measures net buying pressure. Persistent accumulation (high values) reflects informed positioning that predicts continuation of upward price drift; distribution (low values) predicts further weakness.

`-cs_rank(ts_sum(sign(delta(adjclose, 1)) * amount, 20) / ts_sum(amount, 20))`
- 序 204 `signed_money_flow_20`：Net signed money flow (amount signed by the direction of the daily price change, normalised by total amount) captures whether turnover is being absorbed by buyers on up-days or sellers on down-days. Persistent one-sided inflow over 20 days indicates crowding and predicts short-horizon reversal, hence the cross-sectional rank is negated.


**组 B｜成交量加权的价格反转与动量**

主体表达式 `-1 * ts_mean(pct_change(adjclose, 1) * ts_zscore(volume, 20), 10)`，共 6 种写法、6 条提案：窗口取 5 并外层取秩；成交量腿换成原始成交量的累积比（`ts_sum(pct_change * volume) / ts_sum(volume)`）；成交量腿换成 `1 - ts_rank(volume, 20)`；成交额相对水平 `ts_mean(amount, 5) / ts_mean(amount, 20)` 作条件；以及 5 日与 20 日均价之比再乘量能 z 分数。

`(ts_mean(adjclose, 5) / ts_mean(adjclose, 20) - 1) * ts_zscore(volume, 20)`
- 序 13 `VW_Momentum`：Stocks with strong recent price momentum confirmed by high trading volume tend to continue their upward trend in the short term.

`-1 * pct_change(adjclose, 5) * (1 - ts_rank(volume, 20))`
- 序 27 `volume_shrink_reversal_5_20`：Short-term losers whose volume is also contracting have exhausted weak-hand selling; the 5-day reversal signal is strengthened when recent volume ranks low within its own 20-day history.

`cs_rank(-ts_sum(pct_change(adjclose, 1) * ts_zscore(volume, 20), 5))`
- 序 48 `VolumeWeightedReversal`：Cumulative returns weighted by abnormal volume capture volume-driven overreaction; recent high-volume price gains reverse, so the negative volume-weighted return over 5 days is a positive cross-sectional signal.

`-ts_zscore(ts_sum(pct_change(adjclose, 1) * volume, 5) / (ts_sum(volume, 5) + 1), 20)`
- 序 69 `vw_reversal_5`：The volume-weighted cumulative short-term return captures overbought/oversold pressure from heavy-volume moves; extreme positive values indicate crowding and mean-revert, so the negative z-score of this volume-weighted return is predictive of forward returns.

`-1 * ts_sum(pct_change(adjclose, 1), 5) * (ts_mean(amount, 5) / ts_mean(amount, 20))`
- 序 75 `Amount_Conditioned_Reversal_5D`：Short-term price moves accompanied by an amount surge above the recent baseline reflect liquidity-driven overreaction; scaling the negative 5-day return by this amount ratio isolates reversal candidates.

`-1 * ts_mean(pct_change(adjclose, 1) * ts_zscore(volume, 20), 10)`
- 序 194 `volume_price_reversal_10d`：Large single-day price moves accompanied by abnormal volume reflect overreaction and subsequently reverse; averaging signed, volume-shocked returns over 10 days with a negative sign captures this reversal premium.


**组 C｜日内区间与成交量的交互**

1 条提案，波动腿与量能腿相乘。

`-1 * ts_mean((adjhigh - adjlow) / adjclose, 10) * ts_zscore(volume, 10)`
- 序 191 `PV_VolConfRange_10`：High intraday range accompanied by elevated volume signals speculative attention and volume-confirmed volatility; such stocks tend to underperform in the near term.


**组 D｜日内位置加权的成交量（资金流强度）**

1 条提案，权重是收盘价在当日区间中的相对位置。

`ts_sum((2 * adjclose - adjhigh - adjlow) / (adjhigh - adjlow + 0.0001) * volume, 20) / (ts_sum(volume, 20) + 1)`
- 序 195 `money_flow_intensity_20d`：Where the close sits within the daily high-low range, weighted by volume, proxies net buying pressure; a 20-day volume-normalised average of this intraday intensity is positively related to future returns.


该类在本批 105 条价量提案中的表现：提案 13 条，去重后表达式 13 个，在役 8 道门槛全过 0 条；失败门槛为 `abs_rank_icir` 与方向调整 Sharpe 各 13/13，回撤 11/13，方向调整年化与 `abs_rank_ic` 各 7/13。

## 七、VWAP 偏离

结构是收盘价相对成交额加权均价的偏离。VWAP 用成交额除以成交量得到。组 A 的分母用 10 日成交量累积，组 B 的分母是当日成交额与成交量之比再跨日平均。

**组 A｜收盘价相对区间成交额加权均价的偏离**

1 条提案，分母用 10 日成交量累积。

`(adjclose - ts_sum(adjclose * volume, 10) / (ts_sum(volume, 10) + 1)) / adjclose`
- 序 2 `vwap_dev_10`：Deviation of current price from 10-day volume-weighted average price (VWAP) indicates short-term overbought/oversold; negative deviation predicts mean reversion upward.


**组 B｜收盘价相对当日 VWAP 的偏离**

2 条提案，同一量的 5 日与 20 日窗口变体，分母 `amount / volume` 即当日 VWAP。

`cs_rank(ts_mean((adjclose * (volume + 1) / (amount + 1)) - 1, 5))`
- 序 53 `vwap_dev_5`：Persistent closing price above the daily volume-weighted average price (VWAP) signals latent buying pressure and positive short-term momentum.

`ts_mean(adjclose / (amount / (volume + 1)) - 1, 20)`
- 序 164 `vwap_deviation_20d`：The average deviation of close price from volume-weighted average price (VWAP) reflects persistent buying or selling pressure. A positive deviation indicates that prices trade above VWAP, often followed by reversal, whereas a negative deviation predicts a rebound.


该类在本批 105 条价量提案中的表现：提案 3 条，去重后表达式 3 个，在役 8 道门槛全过 0 条；失败门槛为 `abs_rank_icir`、方向调整年化、方向调整 Sharpe、回撤各 3/3。

## 附：七类的分布与集中度

| 类 | 提案 | 去重后表达式 | 同表达式重复提案 | 在役门槛全过 | 表达式组数 |
| --- | --- | --- | --- | --- | --- |
| 非流动性·成交额分母 | 19 | 6 | 13 | 19 | 2 |
| 非流动性·换手率分母 | 3 | 3 | 0 | 0 | 1 |
| 换手率 | 22 | 22 | 0 | 0 | 3 |
| 换手率×价格 | 16 | 16 | 0 | 0 | 5 |
| 价量相关 | 29 | 20 | 9 | 0 | 2 |
| 成交量与资金流 | 13 | 13 | 0 | 0 | 4 |
| VWAP 偏离 | 3 | 3 | 0 | 0 | 2 |
| 合计 | 105 | 83 | 22 | 19 | 19 |

105 条价量提案里含成交额的 23 条、含成交量的 43 条、含换手率的 41 条，不含这三者任何一项的为 0 条。过门的 19 条全部落在非流动性·成交额分母这一类，其中 13 条是同表达式重复；按截面百分位秩面板去重后，这 19 条对应 4 个不同面板。
