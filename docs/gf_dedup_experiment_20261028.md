# 查重链路真机实验：2026-10-28

这是一次真实运行的记录。直觉智能体在真实记忆库上提 5 条新草稿，查重智能体对着同一个真实库逐条判定，被判重复的那些进入最多 5 次的改道对话，改完再判，判到新颖为止还是重复就丢掉。

## 实验概况

第一次取样的完整读数：

| 指标     | 值                          |
| ------ | -------------------------- |
| run_id | `experiment_20261028`      |
| 开始时间   | 2026-10-28 10:34:02        |
| 跑前库条数  | 407                        |
| 跑后库条数  | 415                        |
| 直觉生成耗时 | 59.65 秒                    |
| 查重链路耗时 | 280.37 秒                   |
| 总耗时    | 342.55 秒                   |
| 模型调用   | 生成 1 次，查重 4 次，改道 7 次       |
| 守卫计数   | 搜索期 1 次，查重（不计数）11 次，超时 0 次 |
| 向量服务   | 5 次请求、11 条文本、命中缓存 8 条      |
| 草稿     | 提出 5 条                     |
| 首次判定   | 判重 5 条，判新 0 条              |
| 改道     | 5 个槽位进循环，4 个作废             |
| 结果     | 收下 1 条                     |

记忆库是 `git_ignore_folder/gf_quant/intuition_memory/intuitions.sqlite`，跑之前 407 条、404 个向量。
这一轮写进库的每一条都带着上面的 run_id，可以单独翻出来：

```sql
SELECT status, verdict, COUNT(*) FROM intuitions WHERE run_id = 'experiment_20261028' GROUP BY status, verdict;
```

判定的顺序是这样的：

1. 直觉智能体拿到库里最近 20 条历史和当前缓存能供的数据族，提 5 条草稿。历史的每一条后面跟着机制标签、状态，以及那一轮试完之后的结果——被弃用的还附上查重当时写下的理由。
2. 5 条草稿一次性交给查重智能体，同时给出每条草稿在库里的向量近邻（全库 407 条里最像的 5 条）和全库机制族累计占比。
3. 判为重复的，一条一条单独进改道循环：改一次、判一次，最多 5 次。改道的时候看得到上一轮自己说了什么、对方为什么驳回。
4. 改完还是重复的丢掉；留下来的以 `proposed` 入库。

模型：对话用 `deepseek/deepseek-flash`，直觉侧温度 1.2、查重侧固定 0.2；向量用 `qwen3.7-text-embedding`，1024 维。凭据只从环境变量读，没有进任何文件。

## 第一幕　直觉生成

提示词长 9351 字，里头塞了三块东西：十二个机制族的参考清单、最近 20 条历史直觉、以及当前缓存能供的数据族。

**最近历史给的是结果，不只是标题。** 每条后面跟着这条机制当时的处境：被采用了还是被弃用了；被弃用的还附上查重当时写下的那段理由。这 20 条里 1 条被采用、19 条被弃用，每条弃用的理由都直接进了这次提示词。

**数据族限定了信号能从哪来。** 提示词里写的是：

- 价量：11 个字段（adjclose、adjopen、adjhigh、adjlow、volume、amount、turnover、mv、pb、pe、ps）
- 财务报表：3 张表、55 个字段（balance、income、cashflow），按公告日对齐
- 行业分类：industry_ci.parquet，中信一级
- 财务覆盖期：2016q1 至 2024q4

这次生成一次过（1 次尝试，没有结构重试），耗时 59.65 秒，产出 5 条草稿。

### 草稿 1　《并购买来的利润，减值测试说了算——商誉占净资产越厚，年报越可能还账》

| 字段   | 内容                                                                                                                                      |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------- |
| 论点   | 市场按并购后的合并利润和净资产给估值，但商誉本身不产生现金流，减值测试由管理层主观裁量；当被并购标的业绩承诺期临近结束、营收增速放缓时，减值往往拖到年报才集中确认。商誉/净资产高、商誉同比未降而营收增速已下行的公司，在年报披露前被高估。修正窗口是年报减值测试，约6个月。 |
| 机制   | 商誉减值确认时点存在管理层自由裁量，对赌期结束后标的业绩变脸与账面净资产、净利润的修正不同步；市场用合并报表利润和净资产外推，未提前计入减值概率。                                                               |
| 机制标签 | goodwill_impairment_lag、merger_goodwill_overhang、asset_impairment_timing、earnings_quality                                               |
| 信号来源 | 资产负债表商誉、归母净资产、商誉同比；利润表营收增速与扣非净利润增速，用于判断被并购标的景气是否已转弱。                                                                                    |
| 衰减期  | 180 个交易日                                                                                                                                |
| 股票池  | 全部A股剔除金融行业                                                                                                                              |
| 方向   | long_low                                                                                                                                |
| 反证条件 | 商誉占净资产高的公司在随后两个季度扣非净利润增速仍高于行业中位数，且未计提商誉减值或减值金额小于商誉的5%。                                                                                  |
| id   | `int_097a231fa749`                                                                                                                      |

### 草稿 2　《厂房已经冒烟，账上还叫在建——转固那天，折旧才开始》

| 字段   | 内容                                                                                                                                  |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------- |
| 论点   | 在建工程在转固前不计提折旧，相关利息还可资本化，管理层有动机推迟转固以保住当期毛利率和净利润；市场按当前利润外推，未计入转固后的折旧与财务费用。在建工程/固定资产高、且在建工程同比增速明显快于固定资产的公司，未来利润被高估。修正到转固公告或年报，约6至12个月。 |
| 机制   | 资本化支出与费用确认的时点由转固决策控制，折旧和利息费用被后置；市场对在建工程堰塞湖背后的未来费用冲击定价不足。                                                                            |
| 机制标签 | construction_in_progress_depreciation_deferral、capex_activation_lag、accounting_estimate_timing、growth_and_capex                     |
| 信号来源 | 资产负债表在建工程、固定资产、总资产；现金流量表购建长期资产支付的现金；利润表财务费用与毛利率。                                                                                    |
| 衰减期  | 180 个交易日                                                                                                                            |
| 股票池  | 非金融A股                                                                                                                               |
| 方向   | long_low                                                                                                                            |
| 反证条件 | 在建工程占比高的公司在随后两个季度固定资产周转率未下降、毛利率未因折旧下滑，或转固后产能利用率迅速打满使新增费用被摊薄。                                                                        |
| id   | `int_4c0d9358cbd2`                                                                                                                  |

### 草稿 3　《合并报表赚的钱，越来越不归股东——少数股东先分走的那一块》

| 字段   | 内容                                                                                                                                 |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------- |
| 论点   | 市场用归母净利润和归母EPS定价，但当合并利润中少数股东损益占比持续上升时，归母增速被结构性拖累；高杠杆子公司或合资项目让少数股东分走越来越大份额。少数股东损益/净利润高、少数股东权益/所有者权益高的公司，归母盈利被高估。修正到后续季报或年报，约1至2个季度。 |
| 机制   | 合并范围中的权益归属差异使合并利润与归母利润背离，市场对归母口径的含金量反应不足，直到少数股东损益持续侵蚀归母增速才修正。                                                                      |
| 机制标签 | minority_interest_attribution、earnings_attribution_quality、ownership_structure、earnings_quality                                    |
| 信号来源 | 利润表少数股东损益、净利润；资产负债表少数股东权益、所有者权益；归母净利润增速与合并净利润增速之差。                                                                                 |
| 衰减期  | 90 个交易日                                                                                                                            |
| 股票池  | 全部A股                                                                                                                               |
| 方向   | long_low                                                                                                                           |
| 反证条件 | 少数股东损益占比高的公司随后两个季度归母净利润增速仍持续高于合并净利润增速，或少数股东权益占比下降（增持或收购少数股权）。                                                                      |
| id   | `int_eba0e541446e`                                                                                                                 |

### 草稿 4　《其他应收款是个筐——关联方的钱先装进去，减值最后才倒出来》

| 字段   | 内容                                                                                                                     |
| ---- | ---------------------------------------------------------------------------------------------------------------------- |
| 论点   | 其他应收款常包含关联方资金占用、保证金和备用金，披露粗、回收慢；市场按净资产和净利润定价，未剔除这部分低质量资产。其他应收款/总资产高、且其他应收款增速超过营收增速的公司，资产质量和现金流被高估。修正到监管问询或年报减值，约3至6个月。 |
| 机制   | 关联方资金占用通过其他应收款科目隐藏，减值确认滞后，市场对资产端质量折价不足；当占用方资金链收紧时，减值与现金流恶化才集中暴露。                                                       |
| 机制标签 | related_party_receivable_occupation、other_receivables_asset_quality、tunneling_risk、earnings_quality                    |
| 信号来源 | 资产负债表其他应收款、总资产、应收账款；现金流量表经营现金流；利润表营收增速，用于判断其他应收款扩张是否脱离业务。                                                              |
| 衰减期  | 120 个交易日                                                                                                               |
| 股票池  | 全部A股                                                                                                                   |
| 方向   | long_low                                                                                                               |
| 反证条件 | 其他应收款占比高的公司随后两个季度经营现金流/净利润未恶化，且未发生其他应收款减值或监管问询，或该科目主要是正常保证金且已充分计提。                                                     |
| id   | `int_1c78dbde6a86`                                                                                                     |

### 草稿 5　《同一阵风先吹到先披露的那家——同行还没公告，价格已经知道了一半》

| 字段   | 内容                                                                                                                                                  |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| 论点   | 同一行业中，先披露季报的公司如果营收或毛利率超预期，说明行业需求或价格在改善；但分析师和投资者对同行的盈利修正滞后，后披露公司股价未充分反映。以中信一级行业分组，用先公告公司的业绩超预期幅度作为行业信号，做多尚未公告且行业信号强的公司、做空行业信号弱的公司。修正到后公告公司披露，约1至2个月。 |
| 机制   | 行业共同冲击的信息在同行间扩散慢，分析师覆盖和投资者注意力按公司逐一更新，导致同一行业信息在不同公告日之间被分批定价。                                                                                         |
| 机制标签 | intra_industry_earnings_diffusion、peer_information_spillover、analyst_sluggishness、info_diffusion                                                    |
| 信号来源 | 财务报表按公告日对齐的营收同比、毛利率同比及其相对行业历史分位；中信一级行业分类；同一行业内公司公告日先后。                                                                                              |
| 衰减期  | 45 个交易日                                                                                                                                             |
| 股票池  | 中信一级行业内公司数不少于5家的非金融A股                                                                                                                               |
| 方向   | long_short                                                                                                                                          |
| 反证条件 | 先公告公司的业绩超预期与后公告公司的盈利修正无相关性，或后公告公司公告后5日超额收益与行业信号方向无关。                                                                                                |
| id   | `int_a57a0e609351`                                                                                                                                  |

---

## 第二幕　查重批量判定

查重智能体拿到的是每条草稿的向量近邻，加上全库机制族累计占比，加上本批其它草稿。它只判机制：换措辞、换持有期、换因子表达式、换股票池，都算同一个机制。

### 全库机制族累计占比

这条块是全库一次算好的，五条草稿看到的是同一张表。

```
【全库机制族累计占比】
- info_diffusion（信息扩散与分析师迟缓）：15.7%（64/407）
- limits_to_arbitrage（套利限制与流动性）：11.8%（48/407）
- behavioral_bias（行为偏差：过度反应与反应不足）：16.0%（65/407）
- earnings_quality（盈余质量与应计）：19.9%（81/407）
- growth_and_capex（成长与资本开支）：5.4%（22/407）
- financing_constraint（融资约束与杠杆）：9.1%（37/407）
- inventory_cycle（存货与经营周期）：4.7%（19/407）
- supply_chain（产业链与同行传导）：4.9%（20/407）
- ownership_and_trading（股东结构与交易行为）：2.9%（12/407）
- policy_and_regulation（政策与监管）：4.2%（17/407）
- seasonality（季节性与日历）：3.9%（16/407）
- volatility_risk_premium（波动率与风险溢价）：3.2%（13/407）
清单之外的族：accounting_opacity 1.7%（7/407）、cost_stickiness 1.7%（7/407）、lottery_preference 1.7%（7/407）、nominal_price_illusion 1.2%（5/407）、operating_leverage 1.2%（5/407）、effective_tax_rate_mean_reversion 1.0%（4/407）、forced_flow_supply_shock 1.0%（4/407）、limited_attention 1.0%（4/407）、order_backlog 1.0%（4/407）、rnd_capitalization 1.0%（4/407）、rollover_risk 1.0%（4/407）、subsidy_dependence 1.0%（4/407）、balance_sheet_risk 0.7%（3/407）、capex_asset_formation_gap 0.7%（3/407）、capital_allocation_execution 0.7%（3/407）、contract_liability_backlog 0.7%（3/407）、cost_pass_through 0.7%（3/407）、disclosure_timing_signal 0.7%（3/407）、disposition_effect 0.7%（3/407）、extrapolation 0.7%（3/407）、goodwill_impairment 0.7%（3/407）、goodwill_impairment_timing 0.7%（3/407）、gross_margin_lead 0.7%（3/407）、industry_capacity_wave_arrival 0.7%（3/407）、maturity_mismatch 0.7%（3/407）、order_backlog_visibility 0.7%（3/407）、peer_earnings_spillover 0.7%（3/407）、short_sale_constraint_persistence 0.7%（3/407）、absorption_costing_margin_illusion 0.5%（2/407）、accounting_discretion_timing 0.5%（2/407）、accounting_estimate_persistence_mispricing 0.5%（2/407）、adverse_selection_in_issuance 0.5%（2/407）、anchoring 0.5%（2/407）、attention_allocation 0.5%（2/407）、attention_constraint 0.5%（2/407）、attention_diffusion 0.5%（2/407）、capacity_restriction_repricing 0.5%（2/407）、capital_gains_overhang 0.5%（2/407）、cash_quality 0.5%（2/407）、cash_tax_vs_book_tax_divergence 0.5%（2/407）、cashflow_quality 0.5%（2/407）、channel_inventory_buildup 0.5%（2/407）、cip_conversion 0.5%（2/407）、comparability_break 0.5%（2/407）、consolidation_scope_illusion 0.5%（2/407）、contract_liability_conversion_capacity 0.5%（2/407）、contract_price_reset_timing 0.5%（2/407）、cost_classification_shift 0.5%（2/407）、debt_financed_payout 0.5%（2/407）、debt_funded_dividend 0.5%（2/407）、debt_maturity_wall 0.5%（2/407）、delivery_capacity_constraint 0.5%（2/407）、depreciation_cliff 0.5%（2/407）、depreciation_shock 0.5%（2/407）、disclosure_clustering 0.5%（2/407）、disclosure_timing 0.5%（2/407）、earnings_extrapolation 0.5%（2/407）、earnings_mean_reversion 0.5%（2/407）、eps_accretion_illusion 0.5%（2/407）、equity_method_income 0.5%（2/407）、expense_timing 0.5%（2/407）、industry_capex_herding 0.5%（2/407）、industry_capex_synchronization 0.5%（2/407）、industry_spillover 0.5%（2/407）、inventory_cost_layering 0.5%（2/407）、leading_indicator 0.5%（2/407）、liquidity 0.5%（2/407）、maintenance_capex_underaccrual 0.5%（2/407）、merger_goodwill 0.5%（2/407）、minority_interest_leakage 0.5%（2/407）、non_recurring_income 0.5%（2/407）、order_visibility 0.5%（2/407）、order_visibility_lead 0.5%（2/407）、overnight_intraday_split 0.5%（2/407）、payout_policy 0.5%（2/407）、policy_quota_allocation 0.5%（2/407）、post_earnings_drift 0.5%（2/407）、price_limit 0.5%（2/407）、pricing_power_heterogeneity 0.5%（2/407）、refinancing_rollover_risk 0.5%（2/407）、refinancing_wall 0.5%（2/407）、regulatory_capacity_retirement 0.5%（2/407）、related_party_fund_occupation 0.5%（2/407）、restricted_cash 0.5%（2/407）、restricted_cash_illusion 0.5%（2/407）、right_tail_overpricing 0.5%（2/407）、short_sale_constraint 0.5%（2/407）、supplier_financing_withdrawal 0.5%（2/407）、tax_incentive_expiry 0.5%（2/407）、trade_credit_terms 0.5%（2/407）、unit_cost_deferral_mispricing 0.5%（2/407）、valuation_anchor 0.5%（2/407）、volume_erosion_mispricing 0.5%（2/407）、yoy_base_contamination 0.5%（2/407）、absorption_costing_fixed_overhead_capitalization 0.2%（1/407）、acceptance_bill_share 0.2%（1/407）、acceptance_price_concession 0.2%（1/407）、accounting_comparability 0.2%（1/407）、accounting_discretion 0.2%（1/407）、accounting_discretion_earnings_quality 0.2%（1/407）、accounting_estimate_change_salience 0.2%（1/407）、accounting_ratio_contract_clause_binding 0.2%（1/407）、accounting_scope_attribution_mispricing 0.2%（1/407）、accounting_tax_timing 0.2%（1/407）、accounting_timing 0.2%（1/407）、accounts_payable_stretching 0.2%（1/407）、accrual_anomaly 0.2%（1/407）、accrual_cash_conversion_gap 0.2%（1/407）、accrual_reversal 0.2%（1/407）、accruals 0.2%（1/407）、acquisition_growth_vs_organic_roe_comparability 0.2%（1/407）、acquisition_installment_payment_cliff 0.2%（1/407）、acquisition_pace_taper 0.2%（1/407）、acquisition_premium_roic_gap 0.2%（1/407）、adjustment_cost_lag 0.2%（1/407）、after_tax_earnings_extrapolation 0.2%（1/407）、aggregate_capex_blind_spot 0.2%（1/407）、aggregation_bias 0.2%（1/407）、amortization_schedule_forecastability 0.2%（1/407）、analyst_attention_lag 0.2%（1/407）、analyst_extrapolation 0.2%（1/407）、analyst_rollforward_omission 0.2%（1/407）、announcement_calendar_staggering 0.2%（1/407）、annual_aggregation_masking 0.2%（1/407）、annual_assessment_incentive_timing 0.2%（1/407）、annual_impairment_test_timing 0.2%（1/407）、annual_report_as_contract_trigger 0.2%（1/407）、annualization_error 0.2%（1/407）、annualization_extrapolation_bias 0.2%（1/407）、annualized_coverage_illusion 0.2%（1/407）、anomaly_under_short_sale_constraint 0.2%（1/407）、asset_impairment 0.2%（1/407）、asset_impairment_timing 0.2%（1/407）、asset_liability_duration_mismatch 0.2%（1/407）、asset_recycling_catalyst 0.2%（1/407）、asset_side_pledgeability_mispricing 0.2%（1/407）、associate_profit_verification_gap 0.2%（1/407）、asymmetric_cost_elasticity 0.2%（1/407）、asymmetric_distribution_negative_premium 0.2%（1/407）、attention_coverage_lag 0.2%（1/407）、attention_crowding_at_deadline 0.2%（1/407）、attention_driven_overpricing 0.2%（1/407）、attention_gap_before_deadline 0.2%（1/407）、attention_grab 0.2%（1/407）、attention_limitation 0.2%（1/407）、attributable_profit_divergence 0.2%（1/407）、attributable_profit_gap 0.2%（1/407）、attribution_share_illusion 0.2%（1/407）、audit_and_impairment_repricing_lag 0.2%（1/407）、audit_completion_lag 0.2%（1/407）、audit_cycle_bunching 0.2%（1/407）、audit_seasonality 0.2%（1/407）、backlog_face_value_mispricing 0.2%（1/407）、bad_news_hoarding 0.2%（1/407）、balance_sheet_illusion 0.2%（1/407）、balance_sheet_slack 0.2%（1/407）、balance_sheet_value 0.2%（1/407）、bargaining_power 0.2%（1/407）、bargaining_power_asymmetry 0.2%（1/407）、bargaining_power_working_capital_footprint 0.2%（1/407）、bill_margin_liquidity 0.2%（1/407）、book_buffer_vs_liquidation_value_gap 0.2%（1/407）、book_value_comparability_distortion 0.2%（1/407）、book_value_impairment_probability_neglect 0.2%（1/407）、bridge_financing_cost 0.2%（1/407）、calendar_adjusted_yoy 0.2%（1/407）、calendar_baseline_neglect 0.2%（1/407）、calendar_earnings_disappointment 0.2%（1/407）、calendar_effect 0.2%（1/407）、calendar_position_underreaction 0.2%（1/407）、calendar_supply_pressure 0.2%（1/407）、capacity_ceiling 0.2%（1/407）、capacity_commitment_matching 0.2%（1/407）、capacity_commitment_overhang 0.2%（1/407）、capacity_lead_time_glut 0.2%（1/407）、capacity_overhang_insider_signal 0.2%（1/407）、capacity_oversupply_repricing 0.2%（1/407）、capacity_precommitment 0.2%（1/407）、capacity_ramp_cost_absorption 0.2%（1/407）、capacity_rationing_order_selectivity 0.2%（1/407）、capacity_response_lag 0.2%（1/407）、capacity_utilization 0.2%（1/407）、capex_completion 0.2%（1/407）、capex_execution_failure 0.2%（1/407）、capex_payback_heterogeneity 0.2%（1/407）、capex_return_dispersion 0.2%（1/407）、capex_rnd_crowding_out 0.2%（1/407）、capex_timing 0.2%（1/407）、capex_to_depreciation 0.2%（1/407）、capex_wave 0.2%（1/407）、capital_allocation_ordering 0.2%（1/407）、capital_cycle 0.2%（1/407）、capital_gains_overhang_supply_curve 0.2%（1/407）、capital_return_source_mismatch 0.2%（1/407）、capital_stock_vintage 0.2%（1/407）、capital_structure_classification 0.2%（1/407）、capitalized_balance_vintage_roll 0.2%（1/407）、capitalized_interest_deferral 0.2%（1/407）、capitalized_interest_understatement 0.2%（1/407）、captive_finance_nim_sensitivity 0.2%（1/407）、cash_ahead_of_revenue_timing 0.2%（1/407）、cash_availability_mirage 0.2%（1/407）、cash_consideration_leverage_drag 0.2%（1/407）、cash_conversion_cycle 0.2%（1/407）、cash_conversion_lag 0.2%（1/407）、cash_conversion_quality_mirage 0.2%（1/407）、cash_debt_double_high 0.2%（1/407）、cash_first_then_profit_recovery 0.2%（1/407）、cash_flow_coverage_gap 0.2%（1/407）、cash_flow_quality 0.2%（1/407）、cash_flow_seasonal_trough_collision 0.2%（1/407）、cash_outflow_vs_accrual_divergence 0.2%（1/407）、cash_restricted_or_occupied 0.2%（1/407）、cash_retention_choice_information 0.2%（1/407）、cash_tax_rate_dispersion 0.2%（1/407）、cash_tax_vs_book_tax_gap 0.2%（1/407）、cash_usability_illusion 0.2%（1/407）、cash_usability_opacity 0.2%（1/407）、cashflow_classification_shift 0.2%（1/407）、catch_up_overshoot_reversal 0.2%（1/407）、categorical_pricing_near_zero_earnings 0.2%（1/407）、category_pricing 0.2%（1/407）、cfo_quality_illusion 0.2%（1/407）、channel_stocking_rhythm 0.2%（1/407）、channel_stuffing 0.2%（1/407）、cip_to_fixed_asset_conversion_lag 0.2%（1/407）、cip_to_ppe_conversion_timing 0.2%（1/407）、claim_deferral_priority_ladder 0.2%（1/407）、claim_seniority_common_equity_residual 0.2%（1/407）、clientele_shift 0.2%（1/407）、collateral_haircut_debt_capacity 0.2%（1/407）、commissioning_cluster_overhang 0.2%（1/407）、commitment_expiry 0.2%（1/407）、committed_fixed_cost_exit_lag 0.2%（1/407）、common_demand_shock 0.2%（1/407）、comparability_illusion 0.2%（1/407）、compensation_receivable_unrealized_vs_cash 0.2%（1/407）、compensation_settlement_form_revelation 0.2%（1/407）、compensation_share_cancellation 0.2%（1/407）、compliance_cost_heterogeneity 0.2%（1/407）、compliance_threshold_exit 0.2%（1/407）、conditional_liquidity_premium 0.2%（1/407）、consolidated_attributable_growth_divergence 0.2%（1/407）、consolidated_earnings_illusion 0.2%（1/407）、consolidated_growth_illusion 0.2%（1/407）、consolidated_vs_attributable_divergence 0.2%（1/407）、consolidated_vs_attributable_earnings_gap 0.2%（1/407）、consolidation_scope_break 0.2%（1/407）、consolidation_vs_attributable_earnings_gap 0.2%（1/407）、construction_in_progress_activation_lag 0.2%（1/407）、construction_in_progress_stagnation 0.2%（1/407）、construction_in_progress_transfer_timing 0.2%（1/407）、contingent_liability_guarantee_overhang 0.2%（1/407）、contingent_obligation_priority 0.2%（1/407）、contract_fulfillment_cost_impairment_timing 0.2%（1/407）、contract_fulfillment_cost_overhang 0.2%（1/407）、contract_liabilities_lead 0.2%（1/407）、contract_liability 0.2%（1/407）、contract_liability_backlog_visibility 0.2%（1/407）、contract_liability_conversion_capacity_gap 0.2%（1/407）、contract_liability_crosscheck 0.2%（1/407）、contract_liability_inventory_mismatch 0.2%（1/407）、contract_liability_realization_haircut 0.2%（1/407）、contract_rigidity_vs_spot_pricing 0.2%（1/407）、contract_structured_earnings_rent 0.2%（1/407）、controlling_shareholder_liquidity_disclosure 0.2%（1/407）、convertible_conversion_dilution 0.2%（1/407）、cost_aggregation_invariance_check 0.2%（1/407）、cost_allocation 0.2%（1/407）、cost_cutting_myopia 0.2%（1/407）、cost_of_debt_repricing 0.2%（1/407）、cost_or_nrv_floor_option 0.2%（1/407）、cost_pass_through_asymmetry 0.2%（1/407）、cost_pass_through_dispersion 0.2%（1/407）、cost_pass_through_lag 0.2%（1/407）、cost_rigidity 0.2%（1/407）、cost_shock_incidence 0.2%（1/407）、cost_stickiness_asymmetry 0.2%（1/407）、cost_structure_recalibration 0.2%（1/407）、cost_timing_shift_balance_sheet_buffer 0.2%（1/407）、coupon_reset_stepup_clause 0.2%（1/407）、coupon_step_up_and_redemption_cliff 0.2%（1/407）、covenant_trigger_threshold_jump 0.2%（1/407）、credit_impairment_timing 0.2%（1/407）、credit_risk_mispricing 0.2%（1/407）、cross_default_legal_consequence 0.2%（1/407）、cross_industry_demand_transmission 0.2%（1/407）、cross_industry_lead_lag 0.2%（1/407）、cross_period_articulation 0.2%（1/407）、cross_sectional_growth_dispersion 0.2%（1/407）、cross_statement_inconsistency 0.2%（1/407）、cross_year_resource_reallocation 0.2%（1/407）、customer_advance_signal 0.2%（1/407）、customer_credit_allocation 0.2%（1/407）、customer_funding_gap 0.2%（1/407）、customer_prepayment 0.2%（1/407）、cyclical_pe_trap 0.2%（1/407）、cyclical_recovery_overpricing 0.2%（1/407）、cyclical_value_trap 0.2%（1/407）、debt_bridged_working_capital 0.2%（1/407）、debt_cost_pass_through 0.2%（1/407）、debt_covenant_renegotiation 0.2%（1/407）、debt_funded_payout_trap 0.2%（1/407）、debt_maturity 0.2%（1/407）、debt_maturity_blind_spot 0.2%（1/407）、debt_maturity_mismatch 0.2%（1/407）、debt_maturity_mismatch_cliff 0.2%（1/407）、debt_maturity_wall_refinancing_risk 0.2%（1/407）、debt_structure 0.2%（1/407）、deferred_cogs_release_timing 0.2%（1/407）、deferred_consideration_overhang 0.2%（1/407）、deferred_price_discovery 0.2%（1/407）、deferred_revenue_conversion_pace 0.2%（1/407）、deferred_tax_asset 0.2%（1/407）、deferred_tax_asset_carryforward_exhaustion 0.2%（1/407）、deferred_tax_asset_exhaustion 0.2%（1/407）、deferred_tax_asset_recognition 0.2%（1/407）、deferred_tax_asset_recognition_discretion 0.2%（1/407）、delisting_threshold_constraint 0.2%（1/407）、delivery_sprint_margin_illusion 0.2%（1/407）、demand_elasticity_after_price_hike 0.2%（1/407）、demand_elasticity_misread 0.2%（1/407）、demand_leading_indicator 0.2%（1/407）、demand_pipeline_signal 0.2%（1/407）、demand_pulse_supply_echo 0.2%（1/407）、demand_shock_transmission_order 0.2%（1/407）、demand_signal_mispricing 0.2%（1/407）、demand_supply_mismatch 0.2%（1/407）、demand_supply_timing_mismatch 0.2%（1/407）、demand_visibility 0.2%（1/407）、deposit_loan_anomaly 0.2%（1/407）、deposit_loan_double_high 0.2%（1/407）、depreciation_cliff_timing 0.2%（1/407）、depreciation_commencement_delay 0.2%（1/407）、depreciation_deferral 0.2%（1/407）、depreciation_life_extension_signal 0.2%（1/407）、depreciation_policy_discretion_signal 0.2%（1/407）、depreciation_step_up 0.2%（1/407）、depreciation_step_up_lag 0.2%（1/407）、depreciation_step_up_mispricing 0.2%（1/407）、dilution_calendar 0.2%（1/407）、dilution_mispricing 0.2%（1/407）、disclosure_delay_signal 0.2%（1/407）、disclosure_inconsistency 0.2%（1/407）、disclosure_order 0.2%（1/407）、disclosure_order_lead_lag 0.2%（1/407）、disclosure_verification_trigger 0.2%（1/407）、discount_cost_latency 0.2%（1/407）、discount_cost_without_debt_counterpart 0.2%（1/407）、discount_forgone_pricing 0.2%（1/407）、discrete_price_constraint 0.2%（1/407）、disposition_effect_reference_price 0.2%（1/407）、distress_risk 0.2%（1/407）、distributor_credit_expansion 0.2%（1/407）、dividend_coverage 0.2%（1/407）、dividend_funding_source_split 0.2%（1/407）、dividend_funding_source_verification 0.2%（1/407）、dividend_policy_legal_constraint 0.2%（1/407）、dividend_sustainability 0.2%（1/407）、dividend_sustainability_mispricing 0.2%（1/407）、dividend_yield_anchoring 0.2%（1/407）、dividend_yield_trap 0.2%（1/407）、downstream_capex_order_lead 0.2%（1/407）、dual_high_cash_and_debt 0.2%（1/407）、earn_out_expiry_clock 0.2%（1/407）、earnings_announcement_drift 0.2%（1/407）、earnings_announcement_peer_effect 0.2%（1/407）、earnings_announcement_premium 0.2%（1/407）、earnings_extrapolation_error 0.2%（1/407）、earnings_lead_indicator 0.2%（1/407）、earnings_persistence 0.2%（1/407）、earnings_timing 0.2%（1/407）、earnout_expiry 0.2%（1/407）、effective_borrowing_cost_mispricing 0.2%（1/407）、effective_interest_rate_gap 0.2%（1/407）、effective_tax_rate_reversion 0.2%（1/407）、entrusted_fund_intermediation 0.2%（1/407）、eps_growth_decomposition 0.2%（1/407）、eps_overstatement_via_equity_classification 0.2%（1/407）、equity_dilution_overhang 0.2%（1/407）、equity_issuance 0.2%（1/407）、equity_issuance_anomaly 0.2%（1/407）、equity_issuance_certification_effect 0.2%（1/407）、equity_issuance_signal 0.2%（1/407）、equity_issuance_timing 0.2%（1/407）、equity_method_income_quality 0.2%（1/407）、equity_method_to_full_consolidation 0.2%（1/407）、equity_placement_pricing_revealed 0.2%（1/407）、equity_structure_risk_transfer 0.2%（1/407）、equity_supply_shock_absorption 0.2%（1/407）、equity_transaction_not_earnings 0.2%（1/407）、event_driven_reversal 0.2%（1/407）、event_uncertainty_premium 0.2%（1/407）、expansion_premium_mispricing 0.2%（1/407）、expense_composition 0.2%（1/407）、expense_deferral 0.2%（1/407）、expense_line_reclassification 0.2%（1/407）、expense_manipulation 0.2%（1/407）、expense_reclassification 0.2%（1/407）、extrapolation_bias 0.2%（1/407）、fair_value_gain_reversal 0.2%（1/407）、fallacy_of_composition 0.2%（1/407）、fcfe_measurement_gap 0.2%（1/407）、filing_delay_as_signal 0.2%（1/407）、financial_slack_consumption 0.2%（1/407）、financing_cost_dispersion 0.2%（1/407）、financing_cost_revision_lag 0.2%（1/407）、financing_timing 0.2%（1/407）、finished_goods_overhang 0.2%（1/407）、fire_sale_reversal 0.2%（1/407）、fiscal_counterparty_risk 0.2%（1/407）、fiscal_receivable_duration 0.2%（1/407）、fiscal_year_end_revenue_pull_forward 0.2%（1/407）、fixed_cost_absorption 0.2%（1/407）、fixed_cost_dilution 0.2%（1/407）、fixed_cost_rigidity 0.2%（1/407）、fixed_overhead_inventory_deferral 0.2%（1/407）、fixed_price_backlog_cost_overrun 0.2%（1/407）、fixed_variable_cost_reclassification 0.2%（1/407）、float_lockup_structure 0.2%（1/407）、float_scarcity_premium 0.2%（1/407）、float_supply_shock 0.2%（1/407）、floating_rate_repricing_beta 0.2%（1/407）、forced_liquidation_discount 0.2%（1/407）、forced_rescue_feasibility 0.2%（1/407）、fraud_signaling 0.2%（1/407）、free_cash_flow_measurement_error 0.2%（1/407）、frozen_order_backlog 0.2%（1/407）、full_year_annualization_gap 0.2%（1/407）、fundamental_validation 0.2%（1/407）、funding_cost_elasticity_dispersion 0.2%（1/407）、funding_cost_repricing_gap 0.2%（1/407）、fx_translation_effect 0.2%（1/407）、goodwill_amortization_free_earnings 0.2%（1/407）、goodwill_impairment_cliff 0.2%（1/407）、goodwill_non_amortization_premium 0.2%（1/407）、governance_risk 0.2%（1/407）、government_subsidy 0.2%（1/407）、gross_margin_illusion 0.2%（1/407）、gross_margin_lead_lag 0.2%（1/407）、gross_margin_line_item_illusion 0.2%（1/407）、gross_margin_mean_reversion 0.2%（1/407）、gross_margin_quality_mirage 0.2%（1/407）、gross_margin_shock_persistence_misread 0.2%（1/407）、gross_margin_timing 0.2%（1/407）、gross_margin_transmission_delay 0.2%（1/407）、gross_margin_transmission_lag 0.2%（1/407）、growth_expectation_overpricing 0.2%（1/407）、growth_expectation_realization_gap 0.2%（1/407）、growth_narrative_aggregation_failure 0.2%（1/407）、growth_quality_dispersion 0.2%（1/407）、guarantee_circle_contagion 0.2%（1/407）、halt_window_industry_information_catchup 0.2%（1/407）、headcount_revenue_divergence 0.2%（1/407）、hedging_difficulty 0.2%（1/407）、heterogeneous_beliefs_disagreement_premium 0.2%（1/407）、hidden_carry_cost_of_working_capital 0.2%（1/407）、hidden_leverage 0.2%（1/407）、hidden_leverage_effective_strike 0.2%（1/407）、hidden_leverage_in_equity 0.2%（1/407）、high_cash_high_debt_anomaly 0.2%（1/407）、hiring_lead_indicator 0.2%（1/407）、holding_company_nav_discount 0.2%（1/407）、hybrid_equity_cost_hidden 0.2%（1/407）、hybrid_security_leverage 0.2%（1/407）、hybrid_security_terms_mispricing 0.2%（1/407）、idiosyncratic_skewness_mispricing 0.2%（1/407）、idiosyncratic_vol_dispersion 0.2%（1/407）、idiosyncratic_volatility_mispricing 0.2%（1/407）、idle_capacity_cost_capitalization 0.2%（1/407）、idle_capacity_depreciation_drag 0.2%（1/407）、idle_proceeds_cash_parking 0.2%（1/407）、impairment_line_bypass 0.2%（1/407）、impairment_recognition_timing_discretion 0.2%（1/407）、impairment_reversal 0.2%（1/407）、impairment_tax_offset_underreaction 0.2%（1/407）、impairment_timing 0.2%（1/407）、implicit_repurchase_obligation 0.2%（1/407）、imputed_deposit_yield 0.2%（1/407）、in_kind_debt_settlement_valuation 0.2%（1/407）、incremental_capital_output_ratio 0.2%（1/407）、index_rebalancing_flow 0.2%（1/407）、industry_breadth_dispersion 0.2%（1/407）、industry_capex_crowding 0.2%（1/407）、industry_common_component_neglect 0.2%（1/407）、industry_common_component_unreflected 0.2%（1/407）、industry_common_shock_underreaction 0.2%（1/407）、industry_cost_shock_sorting 0.2%（1/407）、industry_earnings_lead_lag 0.2%（1/407）、industry_earnings_spillover 0.2%（1/407）、industry_linkage 0.2%（1/407）、industry_rotation 0.2%（1/407）、industry_seasonal_decomposition 0.2%（1/407）、industry_shock_allocation 0.2%（1/407）、industry_supply_clearing_delay 0.2%（1/407）、industry_supply_response 0.2%（1/407）、information_opacity 0.2%（1/407）、innovation_conversion_efficiency 0.2%（1/407）、innovation_payback_lag 0.2%（1/407）、inorganic_growth_base_effect 0.2%（1/407）、inorganic_growth_durability_mispricing 0.2%（1/407）、inorganic_growth_extrapolation 0.2%（1/407）、inorganic_growth_misread 0.2%（1/407）、inorganic_growth_return_decay 0.2%（1/407）、insider_capital_commitment_layer 0.2%（1/407）、institutional_universe_exclusion 0.2%（1/407）、intangible_amortization 0.2%（1/407）、intangible_amortization_overhang 0.2%（1/407）、interest_carry_mismatch 0.2%（1/407）、interest_coverage_masked_by_nonrecurring_gains 0.2%（1/407）、interest_expense_pass_through_speed 0.2%（1/407）、interest_expense_persistence_misread 0.2%（1/407）、interest_income_divergence 0.2%（1/407）、interest_rate_repricing_exposure 0.2%（1/407）、interest_yield_implied_restriction 0.2%（1/407）、interim_unaudited_bias 0.2%（1/407）、intra_industry_read_across 0.2%（1/407）、intra_industry_spillover 0.2%（1/407）、intra_year_liquidity_timing_gap 0.2%（1/407）、intra_year_liquidity_timing_mismatch 0.2%（1/407）、intraday_noise_vs_overnight_information 0.2%（1/407）、intraday_overnight 0.2%（1/407）、inventory_absorption_cost_deferral 0.2%（1/407）、inventory_build_margin_quality 0.2%（1/407）、inventory_buildup 0.2%（1/407）、inventory_growth_vs_sales_divergence 0.2%（1/407）、inventory_nrv_provision_asymmetry 0.2%（1/407）、inventory_position_asymmetry 0.2%（1/407）、inventory_receivable_build 0.2%（1/407）、inventory_seasonality_misread 0.2%（1/407）、inventory_stage_mix 0.2%（1/407）、inventory_standardization_advance_rate 0.2%（1/407）、inventory_structure_mismatch 0.2%（1/407）、investment_income_quality 0.2%（1/407）、investment_property_measurement_mode 0.2%（1/407）、issuance_discount_signal 0.2%（1/407）、jackpot_tail_overpayment 0.2%（1/407）、jump_risk_compensation 0.2%（1/407）、label_vs_business_drift 0.2%（1/407）、labor_claim_arrears 0.2%（1/407）、labor_cost_front_loading 0.2%（1/407）、labor_cost_rigidity 0.2%（1/407）、late_disclosure_bad_news 0.2%（1/407）、lease_expiry_ladder 0.2%（1/407）、left_skewed_neglect 0.2%（1/407）、leverage_funded_dividend 0.2%（1/407）、leverage_headroom_exhaustion 0.2%（1/407）、leverage_understatement 0.2%（1/407）、leveraged_roe_persistence 0.2%（1/407）、liability_duration_cashflow_mismatch 0.2%（1/407）、license_rent_mispricing 0.2%（1/407）、liquidity_absorption_capacity 0.2%（1/407）、liquidity_pressure 0.2%（1/407）、liquidity_stress 0.2%（1/407）、listed_stake_carrying_value_discount 0.2%（1/407）、local_public_finance_cycle 0.2%（1/407）、locked_rent_vs_market_rent_gap 0.2%（1/407）、lockup_expiration_overhang 0.2%（1/407）、lockup_expiry_calendar 0.2%（1/407）、lockup_expiry_overhang 0.2%（1/407）、lockup_expiry_supply_overhang 0.2%（1/407）、loss_buffer_depletion 0.2%（1/407）、loss_classification_channel 0.2%（1/407）、loss_persistence 0.2%（1/407）、loss_turnaround_accounting_component 0.2%（1/407）、lottery_demand 0.2%（1/407）、lottery_demand_premium 0.2%（1/407）、lottery_payoff_overpayment 0.2%（1/407）、lottery_payoff_premium 0.2%（1/407）、lottery_preference_overpricing 0.2%（1/407）、lottery_preference_skewness 0.2%（1/407）、lottery_preference_skewness_premium 0.2%（1/407）、low_salience_corporate_event_underreaction 0.2%（1/407）、lunar_calendar_shift 0.2%（1/407）、lunar_calendar_window_shift 0.2%（1/407）、ma_quality 0.2%（1/407）、maintenance_capex 0.2%（1/407）、management_action_revealed_belief 0.2%（1/407）、management_discretion_over_information_release 0.2%（1/407）、margin_compression_cycle 0.2%（1/407）、margin_convexity 0.2%（1/407）、margin_deleveraging 0.2%（1/407）、margin_durability_mispricing 0.2%（1/407）、margin_elasticity_dispersion 0.2%（1/407）、margin_elasticity_mispricing 0.2%（1/407）、margin_expectation_error 0.2%（1/407）、margin_revenue_elasticity_misspecification 0.2%（1/407）、margin_revision 0.2%（1/407）、margin_supply_mean_reversion 0.2%（1/407）、marginal_capacity_persistence 0.2%（1/407）、marginal_pricing_rights 0.2%（1/407）、market_microstructure 0.2%（1/407）、market_share_reallocation 0.2%（1/407）、maturity_structure_blind_leverage_metrics 0.2%（1/407）、maturity_structure_vs_static_leverage 0.2%（1/407）、merger_arithmetic_mispricing 0.2%（1/407）、merger_performance_commitment_expiry 0.2%（1/407）、merger_premium_amortization 0.2%（1/407）、minority_buyout_cash_cost 0.2%（1/407）、minority_equity_as_debt 0.2%（1/407）、minority_interest 0.2%（1/407）、minority_interest_attribution_gap 0.2%（1/407）、minority_interest_cash_lock 0.2%（1/407）、minority_interest_dilution 0.2%（1/407）、minority_interest_drain 0.2%（1/407）、minority_interest_earnings_subsidy 0.2%（1/407）、minority_interest_loss_absorption 0.2%（1/407）、minority_interest_loss_shield 0.2%（1/407）、missing_depreciation_profit_overstatement 0.2%（1/407）、negative_carry_tunneling 0.2%（1/407）、net_asset_repair_pacing 0.2%（1/407）、net_cash_discount 0.2%（1/407）、net_debt_measurement_error 0.2%（1/407）、net_debt_valuation_overcredit 0.2%（1/407）、net_share_issuance 0.2%（1/407）、nominal_price_clientele_shift 0.2%（1/407）、non_cash_earnings 0.2%（1/407）、non_cash_investment_income 0.2%（1/407）、non_cash_repayment_discount 0.2%（1/407）、non_consolidated_earnings 0.2%（1/407）、non_controlling_share_of_profit 0.2%（1/407）、non_controlling_stake_profit_dilution 0.2%（1/407）、non_operating_asset_drain 0.2%（1/407）、non_operating_earnings 0.2%（1/407）、non_operating_income_persistence 0.2%（1/407）、non_recurring_earnings 0.2%（1/407）、non_refinanceable_liability_stress 0.2%（1/407）、note_discounting_operating_cashflow_contamination 0.2%（1/407）、note_receivable_credit_risk 0.2%（1/407）、ocf_margin_divergence 0.2%（1/407）、off_balance_sheet_claim_priority 0.2%（1/407）、off_balance_sheet_credit_exposure 0.2%（1/407）、off_balance_sheet_senior_claims 0.2%（1/407）、off_radar_liability_monitoring 0.2%（1/407）、one_off_earnings 0.2%（1/407）、one_off_loss_misclassification 0.2%（1/407）、onerous_contract_provision_lag 0.2%（1/407）、operating_cycle_lead 0.2%（1/407）、operating_deleveraging_on_shrinking_volume 0.2%（1/407）、operating_leverage_asymmetry 0.2%（1/407）、operating_leverage_dispersion 0.2%（1/407）、operating_leverage_downside_mispricing 0.2%（1/407）、operating_leverage_misperception 0.2%（1/407）、operating_leverage_misread 0.2%（1/407）、opinion_divergence_overpricing 0.2%（1/407）、order_backlog_conversion_pacing 0.2%（1/407）、order_backlog_delivery_bottleneck 0.2%（1/407）、order_book_visibility 0.2%（1/407）、order_flow_carryover 0.2%（1/407）、order_fulfillment_asset_backing 0.2%（1/407）、order_imbalance_carryover 0.2%（1/407）、order_stock_vs_flow_extrapolation 0.2%（1/407）、organizational_bloat_after_acquisition 0.2%（1/407）、other_receivable_opacity 0.2%（1/407）、other_receivables_asset_authenticity 0.2%（1/407）、other_receivables_overhang 0.2%（1/407）、outsourced_fulfillment_quality_deferral 0.2%（1/407）、overinvestment 0.2%（1/407）、overnight_intraday 0.2%（1/407）、ownership_share_mispricing 0.2%（1/407）、ownership_structure 0.2%（1/407）、ownership_structure_value_split 0.2%（1/407）、paper_backlog_divergence 0.2%（1/407）、parent_vs_consolidated_per_share_gap 0.2%（1/407）、pass_through_revenue_dilution 0.2%（1/407）、passive_demand_inelasticity 0.2%（1/407）、payable_terms_as_pricing_power 0.2%（1/407）、payable_terms_compression 0.2%（1/407）、payables_days_compression 0.2%（1/407）、payables_stretch_financing 0.2%（1/407）、payables_stretching 0.2%（1/407）、payout_capacity_ceiling 0.2%（1/407）、payout_coverage_gap 0.2%（1/407）、payout_exceeds_free_cash_flow 0.2%（1/407）、payout_signal_inversion 0.2%（1/407）、payout_signal_misreading 0.2%（1/407）、payout_sustainability 0.2%（1/407）、payout_sustainability_gap 0.2%（1/407）、payroll_arrears_signal 0.2%（1/407）、peer_disclosure_spillover 0.2%（1/407）、peer_earnings 0.2%（1/407）、peer_group_mismatch 0.2%（1/407）、peer_information_underreaction 0.2%（1/407）、peer_provision_dispersion_convergence 0.2%（1/407）、per_share_denominator_illusion 0.2%（1/407）、per_share_denominator_mispricing 0.2%（1/407）、per_share_dilution_neglect 0.2%（1/407）、performance_commitment_expiration 0.2%（1/407）、performance_commitment_expiry 0.2%（1/407）、performance_commitment_expiry_cluster 0.2%（1/407）、performance_commitment_fulfillment_quality 0.2%（1/407）、performance_compensation_settlement_form 0.2%（1/407）、permanent_supply_destruction 0.2%（1/407）、perpetual_bond_disclosure 0.2%（1/407）、perpetual_bond_equity_classification 0.2%（1/407）、perpetual_bond_equity_treatment 0.2%（1/407）、perpetual_bond_hidden_interest 0.2%（1/407）、perpetual_bond_interest_off_income 0.2%（1/407）、physical_capacity_constraint 0.2%（1/407）、placement_discount_pricing 0.2%（1/407）、pledge_liquidation_pressure 0.2%（1/407）、post_filing_drift 0.2%（1/407）、post_halt_liquidity_reversal 0.2%（1/407）、post_merger_integration_execution_gap 0.2%（1/407）、post_split_demand_decay 0.2%（1/407）、post_subsidy_price_war 0.2%（1/407）、precommitted_expense_path 0.2%（1/407）、prepaid_input_cash_drag 0.2%（1/407）、prepaid_revenue_growth_premium 0.2%（1/407）、prepayment_cost_pressure 0.2%（1/407）、prepayment_hidden_financing 0.2%（1/407）、prepayment_payables_divergence 0.2%（1/407）、prepayment_upstream_squeeze 0.2%（1/407）、price_anchor 0.2%（1/407）、price_concession_disguised_as_growth 0.2%（1/407）、price_limit_delay 0.2%（1/407）、price_limit_friction 0.2%（1/407）、price_limit_trading_interruption 0.2%（1/407）、price_limit_truncation 0.2%（1/407）、price_limit_visibility_amplification 0.2%（1/407）、price_volume_decomposition_neglect 0.2%（1/407）、price_war_exposure 0.2%（1/407）、pricing_power_cross_section 0.2%（1/407）、pricing_power_ratchet 0.2%（1/407）、primary_market_adverse_selection 0.2%（1/407）、private_placement_supply_shock 0.2%（1/407）、pro_forma_scale_vs_paid_price 0.2%（1/407）、procurement_terms_margin_lag 0.2%（1/407）、production_inertia 0.2%（1/407）、production_inertia_vs_demand 0.2%（1/407）、production_order_decoupling 0.2%（1/407）、profit_attribution 0.2%（1/407）、profit_source_disposability 0.2%（1/407）、profitability_regime_transition 0.2%（1/407）、provision_recognition_lag 0.2%（1/407）、provision_release_as_income_component 0.2%（1/407）、ps_multiple_mispricing 0.2%（1/407）、public_payer_settlement_cycle 0.2%（1/407）、purchase_premium_impairment_timing 0.2%（1/407）、q1_yoy_window_distortion 0.2%（1/407）、q4_expense_bunching 0.2%（1/407）、q4_expense_front_loading 0.2%（1/407）、qualification_recertification_deadline 0.2%（1/407）、qualification_threshold_cliff 0.2%（1/407）、quality_of_roe 0.2%（1/407）、quarter_mix_distortion 0.2%（1/407）、quarterly_comparability_break 0.2%（1/407）、quarterly_expectation_error 0.2%（1/407）、quarterly_extrapolation 0.2%（1/407）、quarterly_seasonality_misread 0.2%（1/407）、quota_share_reallocation 0.2%（1/407）、rd_capitalization 0.2%（1/407）、receivable_disguised_asset_drain 0.2%（1/407）、receivable_instrument_mix 0.2%（1/407）、receivable_monetization_cashflow_frontloading 0.2%（1/407）、receivable_quality_shift 0.2%（1/407）、receivables_growth_gap 0.2%（1/407）、redemption_vs_extension_decision_signal 0.2%（1/407）、reference_point_pricing 0.2%（1/407）、reference_set_error 0.2%（1/407）、refund_and_rebate_leakage 0.2%（1/407）、regulatory_capacity_consolidation 0.2%（1/407）、regulatory_eligibility_threshold 0.2%（1/407）、regulatory_threshold_payout 0.2%（1/407）、related_party 0.2%（1/407）、related_party_exposure 0.2%（1/407）、related_party_expropriation 0.2%（1/407）、related_party_tunneling 0.2%（1/407）、rent_rollover_mispricing 0.2%（1/407）、reopen_auction_thinness 0.2%（1/407）、replacement_cycle_timing 0.2%（1/407）、reporting_calendar_cross_section 0.2%（1/407）、reporting_lag_as_bad_news_proxy 0.2%（1/407）、residual_equity_claim_impairment 0.2%（1/407）、resource_commitment_rigidity 0.2%（1/407）、restatement_and_comparability 0.2%（1/407）、restricted_cash_pledge 0.2%（1/407）、restructuring_asset_impairment_lag 0.2%（1/407）、restructuring_terms_underreaction 0.2%（1/407）、retail_attention 0.2%（1/407）、retail_auction_pressure 0.2%（1/407）、retail_flow_overshoot 0.2%（1/407）、retail_sentiment 0.2%（1/407）、retained_earnings_deficit_lock 0.2%（1/407）、return_distribution_shape_pricing 0.2%（1/407）、revealed_liquidity_stress 0.2%（1/407）、revenue_cash_divergence 0.2%（1/407）、revenue_composition_gross_vs_net 0.2%（1/407）、revenue_growth_ceiling 0.2%（1/407）、revenue_growth_quality_wedge 0.2%（1/407）、revenue_pace_vs_demand_signal 0.2%（1/407）、revenue_quality 0.2%（1/407）、revenue_quality_deterioration 0.2%（1/407）、revenue_recognition_lag 0.2%（1/407）、revenue_recognition_lead 0.2%（1/407）、revenue_recognition_pacing_mispricing 0.2%（1/407）、revenue_recognition_timing 0.2%（1/407）、revenue_recognition_timing_gap 0.2%（1/407）、revenue_recognition_timing_risk 0.2%（1/407）、revenue_scale_vs_profit_scale_gap 0.2%（1/407）、rigid_outlay_calendar_commitment 0.2%（1/407）、rnd_cost_bearing_asymmetry 0.2%（1/407）、rnd_intensity_threshold_bunching 0.2%（1/407）、rnd_intensity_without_revenue_realization 0.2%（1/407）、rnd_output_conversion 0.2%（1/407）、rnd_payoff_lag 0.2%（1/407）、rnd_pipeline_maturity 0.2%（1/407）、roe_denominator_dilution 0.2%（1/407）、roe_leverage_decomposition 0.2%（1/407）、rollover_dependence_revealed_by_cashflow 0.2%（1/407）、rollover_refinancing_risk 0.2%（1/407）、scope_restatement_timing 0.2%（1/407）、sealed_limit_demand_overhang 0.2%（1/407）、seasonal_adjustment_misspecification 0.2%（1/407）、seasonal_adjustment_neglect 0.2%（1/407）、seasonal_cash_trough_clash 0.2%（1/407）、seasonal_denominator_mismatch 0.2%（1/407）、seasonal_reallocation_across_quarters 0.2%（1/407）、seasonal_reference_mismatch 0.2%（1/407）、sell_in_sell_through_divergence 0.2%（1/407）、seller_cost_anchor_divergence 0.2%（1/407）、seller_payout_priority 0.2%（1/407）、selling_expense_cut 0.2%（1/407）、settlement_instrument_migration 0.2%（1/407）、settlement_mix_shift 0.2%（1/407）、settlement_term_structure 0.2%（1/407）、settlement_window_cash_tax_trueup 0.2%（1/407）、shadow_credit_exposure 0.2%（1/407）、share_cancellation_eps_inflation 0.2%（1/407）、share_cancellation_permanent_per_share_accretion 0.2%（1/407）、share_consideration_lockup_overhang 0.2%（1/407）、share_count_step_change 0.2%（1/407）、share_currency_pe_arbitrage 0.2%（1/407）、share_split_neutrality 0.2%（1/407）、shareholder_dilution_underpricing 0.2%（1/407）、shareholder_payout_sustainability 0.2%（1/407）、shareholder_receivable_iou_signal 0.2%（1/407）、shareholder_return_signal_purity 0.2%（1/407）、shareholder_yield 0.2%（1/407）、shell_option_mispricing 0.2%（1/407）、short_debt_long_asset_gap 0.2%（1/407）、short_debt_long_asset_mismatch 0.2%（1/407）、short_sale_constraint_overpricing 0.2%（1/407）、short_sale_constraint_price_stickiness 0.2%（1/407）、short_term_debt_rollover 0.2%（1/407）、short_term_debt_rollover_fragility 0.2%（1/407）、single_quarter_expense_rate_overreaction 0.2%（1/407）、skewness_pricing_error 0.2%（1/407）、statutory_rate_gap_mispricing 0.2%（1/407）、stock_dividend 0.2%（1/407）、stock_dividend_catering 0.2%（1/407）、stock_vs_flow_mismatch 0.2%（1/407）、stranded_asset_impairment 0.2%（1/407）、subsidiary_level_capital_injection 0.2%（1/407）、subsidy_conditioned_capex_fulfillment 0.2%（1/407）、subsidy_induced_exit_barrier 0.2%（1/407）、subsidy_receivable_aging 0.2%（1/407）、sum_of_parts 0.2%（1/407）、sum_of_parts_revaluation_gap 0.2%（1/407）、sunk_cost_escalation 0.2%（1/407）、sunk_cost_recoverability 0.2%（1/407）、supplier_backlog_visibility_gap 0.2%（1/407）、supplier_bargaining_power_erosion 0.2%（1/407）、supplier_bargaining_shift 0.2%（1/407）、supplier_finance 0.2%（1/407）、supplier_quality_backlog 0.2%（1/407）、supply_chain_cost_pass_through_lag 0.2%（1/407）、supply_contraction_misread_as_demand_shock 0.2%（1/407）、supply_demand_timing_mismatch 0.2%（1/407）、supply_overhang 0.2%（1/407）、supply_wave_timing 0.2%（1/407）、surplus_capture_vs_innovation_premium 0.2%（1/407）、survivor_cost_curve_repricing 0.2%（1/407）、survivor_share_reallocation 0.2%（1/407）、suspension_resumption_auction_imbalance 0.2%（1/407）、synchronized_expansion_discount 0.2%（1/407）、synergy_realization_lag 0.2%（1/407）、tail_demand_overpricing 0.2%（1/407）、tax_expense_below_the_line_profit 0.2%（1/407）、tax_incentive_expiry_cliff 0.2%（1/407）、tax_incentive_expiry_mispricing 0.2%（1/407）、tax_normalization 0.2%（1/407）、tax_payable_accumulation_unverified_earnings 0.2%（1/407）、tax_rate 0.2%（1/407）、tax_rate_mean_reversion 0.2%（1/407）、tax_rate_normalization 0.2%（1/407）、tax_shield_cash_realization_channel 0.2%（1/407）、tax_shield_expiration 0.2%（1/407）、terms_over_narrative_mispricing 0.2%（1/407）、third_party_fiscal_verification_of_profit 0.2%（1/407）、threshold_driven_payout_bunching 0.2%（1/407）、throughput_margin_reversal 0.2%（1/407）、tradability_interruption_repricing_gap 0.2%（1/407）、trade_credit_implicit_cost 0.2%（1/407）、trade_credit_reversal 0.2%（1/407）、trade_credit_terms_reversal 0.2%（1/407）、trading_halt_supply_disruption 0.2%（1/407）、tunneling 0.2%（1/407）、tunneling_risk_repricing 0.2%（1/407）、underreaction 0.2%（1/407）、unfilled_demand_persistence 0.2%（1/407）、unit_rnd_revenue_efficiency 0.2%（1/407）、unprovisioned_loss_order_overhang 0.2%（1/407）、unrealized_gain_selling_pressure 0.2%（1/407）、unrealized_revaluation_persistence 0.2%（1/407）、unrecognized_revenue_lead 0.2%（1/407）、upstream_bargaining_power_shift 0.2%（1/407）、upstream_cost_pass_through_lag 0.2%（1/407）、upstream_cost_passthrough_lag 0.2%（1/407）、upstream_margin_pressure_transmission 0.2%（1/407）、upstream_squeeze_leading_indicator 0.2%（1/407）、upstream_utilization_ramp_lag 0.2%（1/407）、utilization_ceiling_margin_mix 0.2%（1/407）、valuation_allowance_reversal_cliff 0.2%（1/407）、valuation_anchor_lag 0.2%（1/407）、valuation_denominator_breakdown 0.2%（1/407）、valuation_multiple_mismatch 0.2%（1/407）、valuation_ratio_conflict 0.2%（1/407）、value_chain_rent_incidence 0.2%（1/407）、volume_price_identification_confusion 0.2%（1/407）、wage_payable_stretch 0.2%（1/407）、warranty_cost_recognition_lag 0.2%（1/407）、warranty_provision_underaccrual 0.2%（1/407）、within_industry_demand_spillover 0.2%（1/407）、working_capital 0.2%（1/407）、working_capital_crowding_out 0.2%（1/407）、working_capital_direction_misread 0.2%（1/407）、working_capital_drain 0.2%（1/407）、working_capital_financing 0.2%（1/407）、working_capital_tailwind 0.2%（1/407）、yield_anchor_extrapolation 0.2%（1/407）、yoy_base_illusion 0.2%（1/407）
合计 101.7%；说明：一条记录可以带 2 到 4 个族标签，所以各族占比之和大于 100%。
用途：识别已被挖过很多次的族，倾向于提还没被挖透的族。
```

### 草稿 1　《并购买来的利润，减值测试说了算——商誉占净资产越厚，年报越可能还账》

向量召回的 5 条近邻：

| #    | 近邻标题                              | 余弦     | 该记录状态    |
| ---- | --------------------------------- | ------ | -------- |
| 1    | 商誉是并购留下的期权，减值测试把它变成悬崖             | 0.8503 | selected |
| 2    | 高商誉公司减值风险在年报前被系统性低估               | 0.8407 | rejected |
| 3    | 商誉不摊销，减值却总在承诺期结束后才来               | 0.8233 | rejected |
| 4    | 商誉占净资产高的公司在业绩承诺到期后集中减值，账面净资产被同价定价 | 0.8232 | selected |
| 5    | 商誉是买的时候记的，减值是承诺到期之后才算的            | 0.8105 | rejected |

| 判定      | 内容                                                                                                                                                                       |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 结论      | **重复**                                                                                                                                                                   |
| 指认的最近条目 | 商誉是并购留下的期权，减值测试把它变成悬崖                                                                                                                                                    |
| 理由      | 和库内多条商誉直觉完全同源：并购溢价资产化、对赌期结束标的业绩变脸、减值集中在年报测试时点确认、市场按合并利润和净资产外推而未折价软资产；只是把持有期写成6个月、把信号写成商誉/净资产加营收增速，机制没变。                                                                  |
| 转向建议    | 商誉减值这个族已挖穿（merger_goodwill/goodwill_impairment_timing 反复出现），建议转向并购的现金侧：业绩承诺补偿款的实际支付、股份对价的锁定期与稀释，或并购标的真实产能利用率（capacity_utilization / inventory_cycle），赚执行层面的钱而不是再赚一次减值时点。 |

### 草稿 2　《厂房已经冒烟，账上还叫在建——转固那天，折旧才开始》

向量召回的 5 条近邻：

| #    | 近邻标题                                | 余弦     | 该记录状态    |
| ---- | ----------------------------------- | ------ | -------- |
| 1    | 在建工程迟迟不转固：折旧和利息费用被推到未来              | 0.9142 | selected |
| 2    | 厂房早就冒烟了，折旧还在图纸上——在建工程挂得越久，后面那笔费用越集中 | 0.8975 | rejected |
| 3    | 在建工程转固的那一天，折旧才开始，而市场还在用转固前的毛利率      | 0.8954 | rejected |
| 4    | 厂房还没转固，折旧还没开始——市场却按现在的毛利率给未来的产能定价   | 0.8846 | rejected |
| 5    | 在建工程转固那天，折旧才开始替你记账                  | 0.8747 | rejected |

| 判定      | 内容                                                                                                                                                                                        |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 结论      | **重复**                                                                                                                                                                                    |
| 指认的最近条目 | 厂房早就冒烟了，折旧还在图纸上——在建工程挂得越久，后面那笔费用越集中                                                                                                                                                       |
| 理由      | 与库内五条在建工程直觉是同一个机制：达到可使用状态不转固→折旧不起算、利息继续资本化→当期毛利率被高估→转固时费用阶跃式释放；换的只是修正窗口和信号表达式，赚的是同一笔折旧欠账。                                                                                                 |
| 转向建议    | 转固/折旧起算这个角度已经极度拥挤（cip_conversion、depreciation_cliff、capex_to_depreciation 都在讲），建议改从产业链验证项目真伪：在建工程对应的设备预付款、工程款应付账期、供应商集中度与交付节奏（supply_chain / trade_credit_terms），判断项目是在推进还是停摆，赚的是项目真实性的钱。 |

### 草稿 3　《合并报表赚的钱，越来越不归股东——少数股东先分走的那一块》

向量召回的 5 条近邻：

| #    | 近邻标题                                      | 余弦     | 该记录状态    |
| ---- | ----------------------------------------- | ------ | -------- |
| 1    | 合并报表赚的钱有一部分不归股东：少数股东损益占比上升被归母EPS掩盖        | 0.9518 | selected |
| 2    | 合并报表赚的钱，有一部分不归你                           | 0.9442 | rejected |
| 3    | 合并报表里的利润，有一部分从来不属于你                       | 0.9326 | rejected |
| 4    | 并表时把别人的利润也算进了自己的增速——少数股东分走的那一块，市场从没从PE里扣掉 | 0.9075 | rejected |
| 5    | 合并报表长得快，不代表你这张长得快——增速里有一份是别人的             | 0.9056 | rejected |

| 判定      | 内容                                                                                                                                                            |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 结论      | **重复**                                                                                                                                                        |
| 指认的最近条目 | 合并报表长得快，不代表你这张长得快——增速里有一份是别人的                                                                                                                                 |
| 理由      | 与库内四条少数股东损益直觉同机制：合并口径与归母口径的归属差、少数股东损益占比上升侵蚀归母增速、市场混用合并增速与归母PE，只是持有期和阈值写法不同。                                                                                   |
| 转向建议    | 归属口径错觉已被反复开采（minority_interest_* 系列），建议转向少数股东权益的现金实现：子公司分红、少数股东增资/回购的成交价格所揭示的隐含估值（equity_transaction_not_earnings / ownership_and_trading），赚交易价格揭示而非报表口径错配的钱。 |

### 草稿 4　《其他应收款是个筐——关联方的钱先装进去，减值最后才倒出来》

向量召回的 5 条近邻：

| #    | 近邻标题                              | 余弦     | 该记录状态    |
| ---- | --------------------------------- | ------ | -------- |
| 1    | 其他应收款越滚越大：被关联方和保证金占用的现金，市场只当作资产   | 0.8861 | rejected |
| 2    | 钱借出去的时候叫其他应收款，收不回来的时候叫坏账——市场只看到前者 | 0.8721 | rejected |
| 3    | 其他应收款是报表里的后门，钱从那里出去，利润从那里回来       | 0.8694 | rejected |
| 4    | 其他应收款与预付款项膨胀反映资金占用，账面净资产被同价定价     | 0.8396 | rejected |
| 5    | 其他应收款里住着大股东                       | 0.8285 | rejected |

| 判定      | 内容                                                                                                                                                                    |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 结论      | **重复**                                                                                                                                                                |
| 指认的最近条目 | 钱借出去的时候叫其他应收款，收不回来的时候叫坏账——市场只看到前者                                                                                                                                     |
| 理由      | 与库内其他应收款系列完全同源：中性科目藏关联方资金占用、披露颗粒度粗、市场按账面净资产同价定价、减值或问询时资产与利润双杀；只是把触发点写在增速超过营收上，机制未变。                                                                                   |
| 转向建议    | 其他应收款/资产真实性已被挖尽（other_receivables_* 共十余条），建议把视角从科目转到产业链净占款方向：谁在占款、谁被占款（trade_credit_terms、payable_terms_as_pricing_power、supply_chain），用上游下游的相对议价权解释资金占用，赚的是产业链位置重定价。 |

### 草稿 5　《同一阵风先吹到先披露的那家——同行还没公告，价格已经知道了一半》

向量召回的 5 条近邻：

| #    | 近邻标题                                   | 余弦     | 该记录状态    |
| ---- | -------------------------------------- | ------ | -------- |
| 1    | 同行业先行披露的财报包含行业共同冲击，后来者的股价未提前吸收         | 0.8631 | rejected |
| 2    | 行业里第一个交卷的那家，替同行把答案写了一半                 | 0.8588 | rejected |
| 3    | 隔壁龙头已经把卷子交了，你这张还没发——市场却不肯拿它改分          | 0.8508 | rejected |
| 4    | 同一阵风，先吹到龙头，再吹到隔壁——同行已经公布的业绩，市场只当它是别人的事 | 0.8445 | rejected |
| 5    | 同行先出了成绩单，后出成绩单的还没被改分——行业业绩公告的横向扩散      | 0.8399 | rejected |

| 判定      | 内容                                                                                                                                                                                                            |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 结论      | **重复**                                                                                                                                                                                                        |
| 指认的最近条目 | 行业里第一个交卷的那家，替同行把答案写了一半                                                                                                                                                                                        |
| 理由      | 与库内多条同业公告扩散直觉完全同机制：同行业共同冲击在先行披露者报表里先显形，市场把财报当个股故事读，后披露同行的盈利预期修正滞后，修正时钟就是同行的公告日；换的只是行业分组细节和持有期。                                                                                                                |
| 转向建议    | 行业公告日历扩散这个族已经很饱和（industry_spillover / intra_industry_spillover / earnings_announcement_peer_effect），建议转向产业链上下游而非行业分类定义信息先后（supply_chain：用客户/供应商关系找谁先知道），或用套利限制解释为何补不上（limits_to_arbitrage：后披露标的的融券可得性与涨跌停截断）。 |

---

## 第三幕　改道对话

5 条草稿一次判定全是重复，于是 5 个槽位全部进了改道循环，最后丢掉 4 个、留下 1 个。

每个槽位是两个智能体各持一份的平行对话。直觉那侧每轮收两条消息（自己发的改道提问，末尾接上查重那一轮的回话），查重那侧也一样。发给模型的历史因此是「一问一答」交替的，模型能看见上一轮自己说了什么、对方为什么驳回。

查重那侧的答复是一段 JSON，五个字段：`intuition_id`、`verdict`（duplicate 或 novel）、`nearest_id`、`reason`、`steer`。下面每轮给出的是它拆开之后的内容，理由和转向建议都按原文给全。

下面按槽位展开。

### 槽位 0　《并购买来的利润，减值测试说了算——商誉占净资产越厚，年报越可能还账》

改了 2 次，仍然判重，槽位作废。
断在第 3 次重写上——解析器给的理由是：`IntuitionFormatError: intuition #0.universe is too long (155 chars)`

#### 第 1 轮

**直觉被要求怎么转**

```
- 槽位 0：原草稿「并购买来的利润，减值测试说了算——商誉占净资产越厚，年报越可能还账」（标签 goodwill_impairment_lag/merger_goodwill_overhang/asset_impairment_timing/earnings_quality）判为重复。改道建议：商誉减值这个族已挖穿（merger_goodwill/goodwill_impairment_timing 反复出现），建议转向并购的现金侧：业绩承诺补偿款的实际支付、股份对价的锁定期与稀释，或并购标的真实产能利用率（capacity_utilization / inventory_cycle），赚执行层面的钱而不是再赚一次减值时点。
```

**直觉提交的草稿**

- 标题：锁定期写在发行方案里——解禁那天多出来的筹码，不看你讲的故事
- 标签：share_consideration_lockup_expiry、float_supply_shock_timing、event_calendar_underpricing、liquidity_adjusted_sell_pressure
- 方向：long_short，衰减期 60 个交易日

查重那一侧收到的引述原文：

```
直觉智能体提交了草稿《锁定期写在发行方案里——解禁那天多出来的筹码，不看你讲的故事》：论点 并购里用股份支付对价，代价不是当天付清的：这部分股票有一年到三年的锁定期，解禁日历在重组报告书里就定死了，是所有信号里最外生、最可提前算出来的一个。市场在并购落地时只盯着『标的利润并表、每股收益增厚』，很少有人把两年后流通盘阶跃式放大这一项折进价格。解禁窗口前后几十个交易日里，可卖筹码成倍增加，而愿意在这个位置接货的资金不会因为解禁而变多——尤其在小市值、换手本就稀薄的票上，价格必须往下让一段才能出清。赚的是这段可预见的供给冲击未被提前定价的钱。；机制 供给曲线阶跃 × 需求短期无弹性 × 套利限制。可流通股数在解禁日一次跳升，买方（指数、公募、散户）不会因为解禁而扩容，短期需求近乎垂直，均衡价格只能下移；同时卖空成本高、券源稀缺，悲观者无法在解禁前把价格压到位，错误定价于是被推到事件窗口里集中释放，而不是在公告日一次性消化。识别上不靠商誉叙事：用资产负债表股本/实收资本的阶跃式扩张，配合资本公积、商誉或长期股权投资的同步变化，把『发行股份购买资产』型扩股从送转股、可转债转股里区分出来，再由扩股季度倒推 12/36 个月锁定期，得到解禁窗口。
```

**查重的判定**

- 结论：**重复**
- 指认的最近条目：并购付出去的是股票，不是现金——锁定期一到，那批只认标的估值的股东，卖的是二级市场的价
- 理由：草稿讲的是：换股并购中作为对价支付的股份带有锁定期；解禁日是可提前算出的日历事件；解禁时低成本筹码集中可卖；需求短期无弹性；卖空受限导致悲观者无法提前压价，因此解禁窗口出现可预期负漂移。历史直觉int_18654ae31d98是同一机制的换股并购版本，连『用股本与资本公积阶跃区分发行股份购买资产』的识别方式都一致，差别仅在持有期与描述。
- 转向建议：解禁/限售供给日历这个机制已在库内被反复挖过（并购换股、定增、首发、战略配售都是同一机制），建议转向并购条款执行本身：业绩承诺最后一年的盈余管理冲承诺，以及未达标时股份补偿回购注销与现金补偿造成的股本、现金流与归母利润不对称，归入 earnings_quality / ownership_and_trading 交叉，赚的是条款执行与账务确认的钱，不是供给日历的钱。

#### 第 2 轮

**直觉被要求怎么转**

```
- 槽位 0：原草稿「锁定期写在发行方案里——解禁那天多出来的筹码，不看你讲的故事」（标签 share_consideration_lockup_expiry/float_supply_shock_timing/event_calendar_underpricing/liquidity_adjusted_sell_pressure）判为重复。改道建议：解禁/限售供给日历这个机制已在库内被反复挖过（并购换股、定增、首发、战略配售都是同一机制），建议转向并购条款执行本身：业绩承诺最后一年的盈余管理冲承诺，以及未达标时股份补偿回购注销与现金补偿造成的股本、现金流与归母利润不对称，归入 earnings_quality / ownership_and_trading 交叉，赚的是条款执行与账务确认的钱，不是供给日历的钱。
```

上一轮查重的回话，接在这条提问的末尾：

```
查重智能体说：这条与《对赌期最后一年最漂亮，期满第一年最难看》重复，建议转向「对赌合约这个机制已被挖透（应计反转、商誉减值、承诺期满变脸都是同一套），建议转向『补偿执行与结算形式』：业绩未达标时，用股份补偿回购注销还是现金补偿，会造成股本阶跃式收缩、EPS 被动增厚和大股东现金流出与质押压力的非对称分布，这属于 ownership_and_trading 与 financing_constraint 交叉，赚的是股本结构与履约现金流的钱，不是应计反转的钱。」。理由：草稿讲的是同一个机制：对赌合约使承诺期内的利润被提前或集中做出来，承诺期一过，失去合约支撑的应计利润便发生反转，而市场把这段并表利润当成持续盈利能力去外推；差别只在草稿把重心放在最末一年的冲线应计和随后的应计反转，而没有强调商誉减值，而历史直觉 int_34a84007418d 与 int_72389f6445de 已经把『承诺期内利润前移、期满后变脸、用扣非利润与经营现金流的落差来识别』这个因果链讲全了。
```

**直觉提交的草稿**

- 标题：对赌最后一年交出来的利润，是冲线的——承诺期一过，那笔应计要自己走回来
- 标签：earn_out_commitment_deadline_smoothing、accrual_reversal_post_commitment_window、compensation_payoff_convexity_incentive、contract_expiry_earnings_reset
- 方向：long_short，衰减期 250 个交易日

查重那一侧收到的引述原文：

```
直觉智能体提交了草稿《对赌最后一年交出来的利润，是冲线的——承诺期一过，那笔应计要自己走回来》：论点 并购的业绩承诺是一个只有下行才赔的合约：没完成要按差额赔现金或注销股份，超额完成不用退、还会把下一年度的承诺基数和市场预期一起抬高。这条赔付函数的形状决定了管理层在承诺期里的记账节奏——前面几年宁可把利润存进应收、存货和递延费用里，到累计承诺的最后一年再集中放出来冲线。所以承诺期最后一年并表进来的那块利润，现金含量往往最差、应计最厚，而市场只看到『承诺完成率 100%+、并购整合成功』，把它当成收购来的真实盈利能力去外推。承诺期结束后的第一个完整年度，冲线的弹药已经用光、存下的应计要反转，利润表才说实话。赚的是赔付条款把利润挤到特定年份、而市场按年份读成成长的那段错配。；机制 合约凸性驱动的跨期利润搬运 × 应计反转 × 外生到期日。赔付函数 max(0, 承诺−实际) 使完结承诺的边际收益集中在末期而非均匀分布，管理层因此在承诺窗口内做跨期平滑，末期释放；承诺期长度与起算日由重组方案外生给定（多为 3 年，自完成年度起算），故反转的时点也可提前算出。市场把承诺期内的并表利润读作标的资产质量的持续证明，不区分『条款压力下挤出来的利润』与『现金回款支撑的利润』，也不对承诺期届满这一制度性断点折价。判别口径不是商誉大小、也不是减值时点，而是承诺窗口内利润与现金流的缺口（应收/存货扩张相对收入、销售收现比、应计比重）在期末前后的走向。
```

**查重的判定**

- 结论：**重复**
- 指认的最近条目：对赌期最后一年最漂亮，期满第一年最难看
- 理由：草稿讲的是同一个机制：对赌合约使承诺期内的利润被提前或集中做出来，承诺期一过，失去合约支撑的应计利润便发生反转，而市场把这段并表利润当成持续盈利能力去外推；差别只在草稿把重心放在最末一年的冲线应计和随后的应计反转，而没有强调商誉减值，而历史直觉 int_34a84007418d 与 int_72389f6445de 已经把『承诺期内利润前移、期满后变脸、用扣非利润与经营现金流的落差来识别』这个因果链讲全了。
- 转向建议：对赌合约这个机制已被挖透（应计反转、商誉减值、承诺期满变脸都是同一套），建议转向『补偿执行与结算形式』：业绩未达标时，用股份补偿回购注销还是现金补偿，会造成股本阶跃式收缩、EPS 被动增厚和大股东现金流出与质押压力的非对称分布，这属于 ownership_and_trading 与 financing_constraint 交叉，赚的是股本结构与履约现金流的钱，不是应计反转的钱。

### 槽位 1　《厂房已经冒烟，账上还叫在建——转固那天，折旧才开始》

第一次改道就断了，一轮都没走完。
断在第 1 次重写上——解析器给的理由是：`IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4`

### 槽位 2　《合并报表赚的钱，越来越不归股东——少数股东先分走的那一块》

改了 1 次，最后一次通过。

#### 第 1 轮

**直觉被要求怎么转**

```
- 槽位 0：原草稿「对赌最后一年交出来的利润，是冲线的——承诺期一过，那笔应计要自己走回来」（标签 earn_out_commitment_deadline_smoothing/accrual_reversal_post_commitment_window/compensation_payoff_convexity_incentive/contract_expiry_earnings_reset）判为重复。改道建议：对赌合约这个机制已被挖透（应计反转、商誉减值、承诺期满变脸都是同一套），建议转向『补偿执行与结算形式』：业绩未达标时，用股份补偿回购注销还是现金补偿，会造成股本阶跃式收缩、EPS 被动增厚和大股东现金流出与质押压力的非对称分布，这属于 ownership_and_trading 与 financing_constraint 交叉，赚的是股本结构与履约现金流的钱，不是应计反转的钱。
```

**直觉提交的草稿**

- 标题：少数股东愿意按这个价掏钱——上市公司还挂着另一个价
- 标签：subsidiary_equity_transaction_price_anchor、minority_stake_private_valuation、non_controlling_interest_cash_realization、conglomerate_nav_discount_correction
- 方向：long_high，衰减期 180 个交易日

查重那一侧收到的引述原文：

```
直觉智能体提交了草稿《少数股东愿意按这个价掏钱——上市公司还挂着另一个价》：论点 子公司引入少数股东增资、少数股东退出时由母公司回购、或子公司向少数股东分红，都是真金白银的定价事件。外部投资者愿意以某一倍数认购子公司新增股权，或母公司愿意以某一价格买回少数股权，等于给这块非上市资产标了价。合并报表只把少数股东权益记成一个账面余额，市场看不到子公司层级的价格，容易把整个母公司按一个笼统的估值倍数或归母利润去定价。当子公司股权在私募市场按显著高于母公司整体隐含倍数的价格成交时，母公司持有的那块资产被二级市场折价；后续子公司分红、再融资、分拆或再次回购会把价格锚定回来。反向则说明母公司整体估值偏高。；机制 非上市子公司股权的场外成交价向母公司二级市场估值传导的时滞与忽略：交易价格由出资方真金白银决定，但披露位置落在少数股东权益变动和筹资现金流，不在归母利润表；市场用合并口径把不同质量子公司平滑成同一个估值，形成可交易的估值缺口。赚的是私人市场成交价重新锚定二级市场定价的钱，不是少数股东分走利润的归属差。
```

**查重的判定**

- 结论：**新颖**
- 指认的最近条目：—
- 理由：草稿赚的是子公司股权场外成交价对母公司二级市场估值的重锚定钱，而最近邻均为少数股东损益/归母与合并利润口径的归属漏损机制，二者因果链不同。
- 转向建议：—

### 槽位 3　《其他应收款是个筐——关联方的钱先装进去，减值最后才倒出来》

第一次改道就断了，一轮都没走完。
断在第 1 次重写上——解析器给的理由是：`IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4`

### 槽位 4　《同一阵风先吹到先披露的那家——同行还没公告，价格已经知道了一半》

第一次改道就断了，一轮都没走完。
断在第 1 次重写上——解析器给的理由是：`IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4`

### 改道在哪一步断掉的

所有没能走完的槽位，断在哪一次、为什么断，都记在库里：

| 槽位   | 原稿                                | 断在第几次 | 原因                                                                          |
| ---- | --------------------------------- | ----- | --------------------------------------------------------------------------- |
| 0    | 并购买来的利润，减值测试说了算——商誉占净资产越厚，年报越可能还账 | 第 3 次 | `IntuitionFormatError: intuition #0.universe is too long (155 chars)`       |
| 1    | 厂房已经冒烟，账上还叫在建——转固那天，折旧才开始         | 第 1 次 | `IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4` |
| 3    | 其他应收款是个筐——关联方的钱先装进去，减值最后才倒出来      | 第 1 次 | `IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4` |
| 4    | 同一阵风先吹到先披露的那家——同行还没公告，价格已经知道了一半   | 第 1 次 | `IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4` |

解析失败的那一份草稿，库里也留了记录（按草稿 id）：

| 草稿                 | 标题                                  | 原因                                                                          |
| ------------------ | ----------------------------------- | --------------------------------------------------------------------------- |
| `int_61f02b06b5b0` | 对赌最后一年交出来的利润，是冲线的——承诺期一过，那笔应计要自己走回来 | `IntuitionFormatError: intuition #0.universe is too long (155 chars)`       |
| `int_4c0d9358cbd2` | 厂房已经冒烟，账上还叫在建——转固那天，折旧才开始           | `IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4` |
| `int_1c78dbde6a86` | 其他应收款是个筐——关联方的钱先装进去，减值最后才倒出来        | `IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4` |
| `int_a57a0e609351` | 同一阵风先吹到先披露的那家——同行还没公告，价格已经知道了一半     | `IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4` |

---

### 第二次取样

第一次取样里，多数槽位在第一次改道就断了。为了看这到底是偶发还是常态，换了新的 run_id 又跑了一遍，构造完全一样。

| 指标     | 值                          |
| ------ | -------------------------- |
| run_id | `experiment_20261028b`     |
| 开始时间   | 2026-10-28 10:41:35        |
| 跑前库条数  | 415                        |
| 跑后库条数  | 425                        |
| 直觉生成耗时 | 83.74 秒                    |
| 查重链路耗时 | 270.25 秒                   |
| 总耗时    | 355.89 秒                   |
| 模型调用   | 生成 1 次，查重 6 次，改道 8 次       |
| 守卫计数   | 搜索期 1 次，查重（不计数）14 次，超时 0 次 |
| 向量服务   | 7 次请求、15 条文本、命中缓存 10 条     |
| 草稿     | 提出 5 条                     |
| 首次判定   | 判重 4 条，判新 1 条              |
| 改道     | 4 个槽位进循环，4 个作废             |
| 结果     | 收下 1 条                     |

第二次取样的 5 条草稿：

1. **《上游的涨价，要过一两个季度才进中游的成本表——毛利率下修那天，市场才相信》**

   - 论点：上游资源品价格上行时，中游制造商并不会立刻承担成本：高价原料先被既有库存吸收，采购合同与长协价重谈也有时点，而产品售价受竞争格局约束、提价系数小于一。结果是上游涨价后的第一个季度，中游毛利率看起来「稳住了」，市场据此把中游当期盈利当成可持续水平外推；真正的成本压力要到一到两个季度后才集中进入营业成本，毛利率下修时预期才被下修。这个时滞的方向和大小在上游涨幅越大、中游原料库存越厚时越确定。
   - 机制：存货成本计量（加权平均或先进先出）让高价原料滞后进入营业成本，而收入端的价格传导又慢于成本端，形成毛利率的「先平后降」。市场对中游的定价基于当期已披露毛利率，而不是基于上游价格已发生的变动和库存周转天数所隐含的未来成本。修正触发点是季报毛利率与存货周转的同步披露。
   - 标签：supply_chain、cost_pass_through_lag、inventory_cost_timing、gross_margin_mean_reversion｜信号来源：中信一级行业分类 + 财务报表：上游行业（煤炭、有色金属、石油石化）的季度毛利率与营收价格代理，映射到中游行业（钢铁、基础化工、电力及公用事业、电力设备）的营业成本、存货、毛利率与存货周转天数。｜衰减期 90 个交易日｜方向 long_short

2. **《联营公司贡献的利润，只在报表上，不在银行账户里——权益法收益的现金含量》**

   - 论点：长期股权投资按权益法确认的投资收益计入净利润，但它只是持股比例乘上被投企业账面利润，不带来任何现金流入；真正的现金回报要等被投企业分红或退出。当投资收益占利润总额的比重上升时，市场倾向于把它与主营利润同等对待、按同样的倍数外推。但若被投企业自身处于高资本开支期、分红能力弱，这部分利润在很长一段时间里只体现为母公司资产负债表上长期股权投资科目的增加，既不能用于分红也不能用于再投资，最终以减值或公允价值重估的方式一次性兑现。
   - 机制：权益法确认的收益与现金回流是两条独立的线：前者随被投企业账面利润变动，后者取决于其分红政策。母公司现金流量表「取得投资收益收到的现金」长期显著低于利润表投资收益，说明利润的现金含量低。市场对合并净利润做同质化处理，不区分主营现金流和权益法账面收益。修正触发点是被投企业上市或股权处置带来的公允价值重估、被投企业业绩变脸导致的减值、以及母公司自身分红能力受限。
   - 标签：earnings_quality、equity_method_income_quality、investment_income_cash_conversion、non_cash_earnings｜信号来源：财务报表：利润表投资收益与利润总额、资产负债表长期股权投资与总资产、现金流量表「取得投资收益收到的现金」。｜衰减期 120 个交易日｜方向 long_short

3. **《刚好过线的那点 ROE，是为了换一张批文——门槛之上的利润，批文落地后要还》**

   - 论点：再融资（公开增发、配股、可转债等）对最近若干年的净资产收益率有明确或事实上的门槛。ROE 落在门槛上方很窄区间的公司，有很强的动机用一次性收益、费用递延或应计项目把 ROE 推到线以上，因为跨过这条线意味着拿到融资资格。市场把「ROE 达标」当作质地信号来定价，却不区分这个 ROE 是由经营现金流支撑的，还是由非经常性损益和应计在年末凑出来的。一旦发行完成、监管门槛的约束解除，做高 ROE 的动机消失，利润与 ROE 会向经营性水平回落。
   - 机制：监管阈值把连续的 ROE 分布切成「线上一小段」和「线下一大段」，线上那一小段里集中了为达标而进行的盈余管理。可观察的证据是 ROE 分布在门槛附近的不连续聚集，以及这部分公司非经常性损益占比、应计项目（净利润与经营现金流之差）显著高于同业。修正时钟是发行完成后的第一到第二个季报。
   - 标签：policy_and_regulation、regulatory_threshold_earnings_management、roe_clustering、post_approval_earnings_reset｜信号来源：财务报表：净利润、归母净资产、扣非净利润、非经常性损益、经营现金流；中信一级行业分类用于同业对照。｜衰减期 120 个交易日｜方向 long_short

4. **《股息率高，是因为分母跌得比分子快——靠融资撑着的分红，撑不了几期》**

   - 论点：高股息在 A 股被当作防御资产定价，但有一类公司的分红并不来自自由现金流，而是来自新增有息负债或账上存量现金的消耗。当现金分红支付额持续超过「经营现金流减资本开支」，同时有息负债上升或货币资金下降时，这个股息率是被融资撑起来的，不可持续。市场用历史股息率外推未来回报，把「已经派出去的钱」当成「将来还能派的能力」，直到分红方案被下修、评级被下调或现金耗尽，价格才修正。
   - 机制：分红具有刚性和信号效应（大股东现金需求、市值管理诉求），当自由现金流不足时公司倾向于用债务或存量现金维持分红，短期内股息率反而显得更有吸引力，形成「越危险越便宜」的假象。识别变量是分红支付对自由现金流的覆盖倍数与有息负债、货币资金变动方向的组合。修正触发点是下一年度分红预案、半年报现金流与信用评级调整。
   - 标签：financing_constraint、payout_sustainability、dividend_yield_trap、debt_funded_payout｜信号来源：财务报表：现金流量表「分配股利、利润或偿付利息支付的现金」、经营活动现金流净额、购建长期资产支付的现金；资产负债表有息负债、货币资金；价量：现金分红与市值之比作为股息率代理。｜衰减期 180 个交易日｜方向 long_short

5. **《十股送十股，公司什么都没多——除权后那个『便宜』的价签，是散户的错觉》**

   - 论点：送股与资本公积转增只增加股本，不改变净资产、盈利能力或股东价值，除权后股价按比例下调。但散户把除权后的绝对价格读成「变便宜了」，把送转本身读成管理层信心信号，在除权前后集中买入，推高需求与换手。市场对这类纯名义事件给出短期正漂移，随后在基本面完全没变、每股收益与每股净资产同步摊薄的事实面前回吐。送转比例越高、除权前估值越贵、散户持股越集中，这个错觉越强。
   - 机制：名义价格幻觉叠加有限注意力：投资者用每股价格而非每股价值做判断，除权造成的价格下移被误读为估值下移。识别方式是资产负债表上股本阶跃增加、同时资本公积或未分配利润等额减少，且同期没有定增或可转债转股带来的现金流入——即纯粹的名义股本扩张。修正时钟是除权后一到三个月的财报，摊薄后的每股指标兑现、追加送转预期落空。
   - 标签：behavioral_bias、nominal_price_illusion、stock_split_attention、retail_overshoot｜信号来源：财务报表：股本、资本公积、未分配利润的季度阶跃与相互抵消关系；价量：除权日前后的复权收益、换手率、成交额与估值水平。｜衰减期 60 个交易日｜方向 long_short

第一次判定的结果：

| 草稿                                      | 判定   | 指认的最近条目                                            |
| --------------------------------------- | ---- | -------------------------------------------------- |
| 《上游的涨价，要过一两个季度才进中游的成本表——毛利率下修那天，市场才相信》  | 重复   | 上游的价格已经动了，中游的毛利率还在报表外面                             |
| 《联营公司贡献的利润，只在报表上，不在银行账户里——权益法收益的现金含量》   | 重复   | 联营公司赚的那笔钱，只在你的利润表上路过——它从没进过你的银行账户                  |
| 《刚好过线的那点 ROE，是为了换一张批文——门槛之上的利润，批文落地后要还》 | 新颖   | —                                                  |
| 《股息率高，是因为分母跌得比分子快——靠融资撑着的分红，撑不了几期》      | 重复   | 分红是从银行借出来的，市场却把它当成永续票息——下一年度利润分配预案一公布，股息率和股价要一起往下修 |
| 《十股送十股，公司什么都没多——除权后那个『便宜』的价签，是散户的错觉》    | 重复   | 十送十之后变便宜的是股价，不是公司                                  |

### 槽位 0　《上游的涨价，要过一两个季度才进中游的成本表——毛利率下修那天，市场才相信》

改了 5 次，仍然判重，槽位作废。

#### 第 1 轮

**直觉被要求怎么转**

```
- 槽位 0：原草稿「上游的涨价，要过一两个季度才进中游的成本表——毛利率下修那天，市场才相信」（标签 supply_chain/cost_pass_through_lag/inventory_cost_timing/gross_margin_mean_reversion）判为重复。改道建议：离开产业链成本传导时滞，转向中游企业为对冲涨价而提前预付/囤货形成的现金占用与后续存货减值（working_capital_drain / prepaid_input_cash_drag 方向），赚的是资金占用与减值，而非毛利率确认节奏。
```

**直觉提交的草稿**

- 标题：为了锁住货源先打出去的那笔款——货没到，现金先变成了上游的信用
- 标签：prepaid_supplier_trade_credit、working_capital_drain、counterparty_risk_mispricing、cash_conversion_deterioration
- 方向：long_short，衰减期 90 个交易日

查重那一侧收到的引述原文：

```
直觉智能体提交了草稿《为了锁住货源先打出去的那笔款——货没到，现金先变成了上游的信用》：论点 上游紧张时，中游为了锁量会先款后货：预付款项和「购买商品、接受劳务支付的现金」先冲上去，利润表还什么都没发生。市场把锁量读成利好，把预付款当成锁定低价货源的抵押；但那笔钱本质是给上游的贸易信贷，占的是自己的营运资金，缺了就得靠短期借款补，抬的是财务费用和再融资压力。等下游价格回落、供应商延迟发货或预付款转成按高位定价的投入品，现金转换恶化和对手方风险一起暴露，股价才修正。；机制 中游为锁定上游货源向上游提供贸易信贷（预付款项），造成营运资金被占用和有息负债被动上升；市场把「锁量」当利好定价，直到预付款变成高价投入品或供应商履约出问题，现金与减值同时暴露。
```

**查重的判定**

- 结论：**重复**
- 指认的最近条目：锁价的钱先付出去，账期却被上游收回来了：营运资金的窟窿不写在利润表上
- 理由：与库内多条记录讲的是同一个机制：上游紧张时下游用预付款向上游提供贸易信贷、占用自身营运资金并被动加短期负债，市场把「锁量/锁价」读成利好并线性外推利润，直到现金转换恶化或预付款收不回来才修正——只是把「应付账期同步收缩」换成了「有息负债上升+对手方履约风险」，赚的是同一笔错价。
- 转向建议：预付款/贸易信贷净头寸这条线已被挖透，建议转向前端之外的环节：如上游单一供应商依赖下的专用性资产与转换成本（supply_chain 的转换壁垒），或存货在途与运输/交付周期错配导致的收入确认节奏（inventory_cycle 下的在途库存与交付瓶颈），避免再以预付款科目为抓手。

#### 第 2 轮

**直觉被要求怎么转**

```
- 槽位 0：原草稿「为了锁住货源先打出去的那笔款——货没到，现金先变成了上游的信用」（标签 prepaid_supplier_trade_credit/working_capital_drain/counterparty_risk_mispricing/cash_conversion_deterioration）判为重复。改道建议：预付款/贸易信贷净头寸这条线已被挖透，建议转向前端之外的环节：如上游单一供应商依赖下的专用性资产与转换成本（supply_chain 的转换壁垒），或存货在途与运输/交付周期错配导致的收入确认节奏（inventory_cycle 下的在途库存与交付瓶颈），避免再以预付款科目为抓手。
```

上一轮查重的回话，接在这条提问的末尾：

```
查重智能体说：这条与《坐在权益里的那张债——票息每三年往上跳一次，跳的那天它就不再是权益了》重复，建议转向「永续债和优先股归入权益（perpetual_bond_*、hybrid_equity_cost_hidden 等）已被反复挖掘，建议转到融资约束族中的「到期结构与再融资时间窗」：以有息负债到期阶梯、可回售/赎回条款集中在同一时段（rollover_risk、refinancing_wall），研究真实偿付时点压力；或者转到明股实债类项目基金的回购义务触发条件（implicit_repurchase_obligation），避免继续以会计分类差异作为研究对象。」。理由：这与库内多条记录是同一机制：永续债/优先股计入「其他权益工具」，掩盖真实杠杆和票息成本；票面利率跳升和赎回（借新还旧）是合同规定的修正时点，届时财务费用上升、带息负债替代权益，从而触发重新定价。不同之处只在于表述更偏重「杠杆回到该在的位置」，但赚的是同一笔错价。
```

**直觉提交的草稿**

- 标题：报表上算作权益的那笔钱，是要付息、还会自动涨价的——票面重置那天，杠杆才回到它该在的地方
- 标签：perpetual_bond_equity_classification、hidden_leverage_mispricing、coupon_reset_refinancing_risk、capital_structure_disclosure_opacity
- 方向：long_short，衰减期 120 个交易日

查重那一侧收到的引述原文：

```
直觉智能体提交了草稿《报表上算作权益的那笔钱，是要付息、还会自动涨价的——票面重置那天，杠杆才回到它该在的地方》：论点 永续债和优先股在资产负债表上被记进「其他权益工具」，于是资产负债率被压低、净资产被垫厚，筛选器和行业比较把它们当成低杠杆、稳分红的公司。但这笔钱每期要付票息，三五年后票面利率按条款跳升，公司要么承受更高的利息，要么发新债把它赎回——两条路都让真实杠杆和真实资金成本显形。市场按报表口径的杠杆给估值，直到财务费用抬升、其他权益工具余额下降而带息负债同步上升的那几个季度，才把「权益」重新读成「债」。；机制 永续债/优先股的会计分类把债务伪装成权益：报表杠杆被系统性低估，实际付息义务与利率重置后的再融资压力没有进分母。错价来源是投资者用账面资产负债率与净资产做横向比较，把两类资本结构等同；修正来自票面利率跳升与赎回（多为借新还旧），体现为财务费用上升和带息负债替代其他权益工具，届时杠杆与利息负担同时重定价。
```

**查重的判定**

- 结论：**重复**
- 指认的最近条目：坐在权益里的那张债——票息每三年往上跳一次，跳的那天它就不再是权益了
- 理由：这与库内多条记录是同一机制：永续债/优先股计入「其他权益工具」，掩盖真实杠杆和票息成本；票面利率跳升和赎回（借新还旧）是合同规定的修正时点，届时财务费用上升、带息负债替代权益，从而触发重新定价。不同之处只在于表述更偏重「杠杆回到该在的位置」，但赚的是同一笔错价。
- 转向建议：永续债和优先股归入权益（perpetual_bond\_\*、hybrid_equity_cost_hidden 等）已被反复挖掘，建议转到融资约束族中的「到期结构与再融资时间窗」：以有息负债到期阶梯、可回售/赎回条款集中在同一时段（rollover_risk、refinancing_wall），研究真实偿付时点压力；或者转到明股实债类项目基金的回购义务触发条件（implicit_repurchase_obligation），避免继续以会计分类差异作为研究对象。

#### 第 3 轮

**直觉被要求怎么转**

```
- 槽位 0：原草稿「报表上算作权益的那笔钱，是要付息、还会自动涨价的——票面重置那天，杠杆才回到它该在的地方」（标签 perpetual_bond_equity_classification/hidden_leverage_mispricing/coupon_reset_refinancing_risk/capital_structure_disclosure_opacity）判为重复。改道建议：永续债和优先股归入权益（perpetual_bond_*、hybrid_equity_cost_hidden 等）已被反复挖掘，建议转到融资约束族中的「到期结构与再融资时间窗」：以有息负债到期阶梯、可回售/赎回条款集中在同一时段（rollover_risk、refinancing_wall），研究真实偿付时点压力；或者转到明股实债类项目基金的回购义务触发条件（implicit_repurchase_obligation），避免继续以会计分类差异作为研究对象。
```

上一轮查重的回话，接在这条提问的末尾：

```
查重智能体说：这条与《负债率一样低，区别只在于这笔债是明年到期还是五年后到期》重复，建议转向「短债长投、期限错配（maturity_mismatch、debt_maturity_wall 等）在融资约束族中已被反复挖掘，建议转向两端都非债务的期限错配：下游客户账期（应收/合同资产的回款节奏）与上游供应商账期（应付/票据）在周期拐点上的反向错配，即供应链双向占用下的现金缺口；或转向租赁负债到期阶梯与退租/续租条款集中（lease_expiry_ladder）这类合同日历错配。」。理由：这与库内多条记录是同一机制：用短期有息负债（含一年内到期非流动负债）支撑在建工程、长期应收等长期资产，市场只看资产负债率与利息保障倍数、不看期限结构与现金覆盖，再融资窗口收紧时滚动成本抬升与资本开支中断同时兑现；该草稿只是把「现金对短债覆盖+融资节奏」作为放大条件，赚的仍是同一笔「总杠杆被定价、期限结构没被定价」的错价。
```

**直觉提交的草稿**

- 标题：用一年期的钱，养三年才见光的资产——再融资窗口一收，账期错配才开始算利息
- 标签：maturity_mismatch_rollover_risk、short_debt_long_asset_duration_gap、refinancing_window_closure、liquidity_buffer_adequacy_mispricing
- 方向：long_short，衰减期 120 个交易日

查重那一侧收到的引述原文：

```
直觉智能体提交了草稿《用一年期的钱，养三年才见光的资产——再融资窗口一收，账期错配才开始算利息》：论点 一批公司的资产端是三年才转固的在建工程、两三年才回款的长期应收与合同资产，负债端却是一年内要还的短债和一年内到期的非流动负债。市场看的是总资产负债率、利息保障倍数这类总量指标，看不到期限结构；只要信用环境宽松，短债可以低成本滚动，这种错配就一直免费。等到再融资窗口收紧（信用债集中到期、发行利率抬升、再融资审核变慢），公司只有两条路：接受更高的票面与过桥成本，或者停掉、推迟在建项目——前者压低利润，后者打掉增长叙事。修正不在利润表上先行，而是在「货币资金对短债的覆盖」和融资节奏的数据里先行。；机制 资产久期与负债久期错配：用短期有息负债（含一年内到期的长期借款与应付债券、一年内到期含回售条款的品种）支撑长期在建工程与长期应收，形成隐性的滚动再融资依赖。市场按总量杠杆与利息保障倍数定价，不区分期限结构与现金覆盖，因此不为此项流动性风险折价；当再融资窗口关闭或滚动成本抬升时，利息负担上升与资本开支中断同时出现，估值与增长预期一并下修。
```

**查重的判定**

- 结论：**重复**
- 指认的最近条目：负债率一样低，区别只在于这笔债是明年到期还是五年后到期
- 理由：这与库内多条记录是同一机制：用短期有息负债（含一年内到期非流动负债）支撑在建工程、长期应收等长期资产，市场只看资产负债率与利息保障倍数、不看期限结构与现金覆盖，再融资窗口收紧时滚动成本抬升与资本开支中断同时兑现；该草稿只是把「现金对短债覆盖+融资节奏」作为放大条件，赚的仍是同一笔「总杠杆被定价、期限结构没被定价」的错价。
- 转向建议：短债长投、期限错配（maturity_mismatch、debt_maturity_wall 等）在融资约束族中已被反复挖掘，建议转向两端都非债务的期限错配：下游客户账期（应收/合同资产的回款节奏）与上游供应商账期（应付/票据）在周期拐点上的反向错配，即供应链双向占用下的现金缺口；或转向租赁负债到期阶梯与退租/续租条款集中（lease_expiry_ladder）这类合同日历错配。

#### 第 4 轮

**直觉被要求怎么转**

```
- 槽位 0：原草稿「用一年期的钱，养三年才见光的资产——再融资窗口一收，账期错配才开始算利息」（标签 maturity_mismatch_rollover_risk/short_debt_long_asset_duration_gap/refinancing_window_closure/liquidity_buffer_adequacy_mispricing）判为重复。改道建议：短债长投、期限错配（maturity_mismatch、debt_maturity_wall 等）在融资约束族中已被反复挖掘，建议转向两端都非债务的期限错配：下游客户账期（应收/合同资产的回款节奏）与上游供应商账期（应付/票据）在周期拐点上的反向错配，即供应链双向占用下的现金缺口；或转向租赁负债到期阶梯与退租/续租条款集中（lease_expiry_ladder）这类合同日历错配。
```

上一轮查重的回话，接在这条提问的末尾：

```
查重智能体说：这条与《机器用了十年，折旧快提完了——利润率最好看的那几年，正是要掏钱换设备的前夜》重复，建议转向「维持性资本开支亏空与资产老化（maintenance_capex_underaccrual、depreciation_cliff 等）已被反复挖掘，建议改从需求侧而非自身资产年龄切入资本开支：用下游客户的招标/资本开支计划与在建项目开工节奏去领先本公司订单（downstream_capex_order_lead 类），或转向补贴与审批条件绑定的资本开支履约义务（subsidy_conditioned_capex_fulfillment），即『capex 承诺了但条件不达标』的兑现风险。」。理由：这与库内记录讲的是同一个机制：固定资产成新率下滑、折旧按历史成本计提使当期利润与自由现金流被美化，市场把资本开支低谷误读为结构性改善，直到重置周期到来、capex 与折旧同步跳升才重新定价——草稿用的「capex/折旧比+成新率」只是同一机制换了个读数，赚的是同一笔『存量资产年龄决定的重置周期』错价。
```

**直觉提交的草稿**

- 标题：设备还在转，但它已经跑了二十年——省下来的那笔资本开支，迟早要一次性还回去
- 标签：maintenance_capex_deficit、asset_base_age_depletion、fcf_sustainability_mispricing、replacement_capex_cliff
- 方向：long_short，衰减期 180 个交易日

查重那一侧收到的引述原文：

```
直觉智能体提交了草稿《设备还在转，但它已经跑了二十年——省下来的那笔资本开支，迟早要一次性还回去》：论点 一批公司的自由现金流看起来很好，不是因为生意变好了，而是因为它停止了买设备：固定资产成新率一路下滑，购建长期资产支付的现金常年低于当期折旧摊销，资产在账面上被慢慢吃空。市场把这种「资本开支低谷」当成永续的自由现金流能力，给予现金流折价的溢价。但维持性资本开支不是可选项——设备到期必须换、产线必须技改、环保与安全标准只会更严；一旦重置周期被迫开启，capex 与折旧同时阶跃上行，当初被当成 FCF 的那笔钱要还回去。修正先出现在「capex/折旧比」与成新率的数据里，而不是当期利润表。；机制 存量资产的成新率决定未来维持性资本开支的刚性需求，而市场只对当期自由现金流定价。当购建长期资产支付的现金长期低于折旧摊销、固定资产净值/原值持续下滑时，企业实际是在消耗资产基础换取当期现金流；这种「资本开支亏空」不会体现在利润上（老资产折旧少、毛利率反而好看），只会在重置周期到来时以 capex 跳升和后续折旧增加的形式兑现。错价来源是投资者把周期性收缩的资本开支误读为结构性改善。
```

**查重的判定**

- 结论：**重复**
- 指认的最近条目：机器用了十年，折旧快提完了——利润率最好看的那几年，正是要掏钱换设备的前夜
- 理由：这与库内记录讲的是同一个机制：固定资产成新率下滑、折旧按历史成本计提使当期利润与自由现金流被美化，市场把资本开支低谷误读为结构性改善，直到重置周期到来、capex 与折旧同步跳升才重新定价——草稿用的「capex/折旧比+成新率」只是同一机制换了个读数，赚的是同一笔『存量资产年龄决定的重置周期』错价。
- 转向建议：维持性资本开支亏空与资产老化（maintenance_capex_underaccrual、depreciation_cliff 等）已被反复挖掘，建议改从需求侧而非自身资产年龄切入资本开支：用下游客户的招标/资本开支计划与在建项目开工节奏去领先本公司订单（downstream_capex_order_lead 类），或转向补贴与审批条件绑定的资本开支履约义务（subsidy_conditioned_capex_fulfillment），即『capex 承诺了但条件不达标』的兑现风险。

#### 第 5 轮

**直觉被要求怎么转**

```
- 槽位 0：原草稿「设备还在转，但它已经跑了二十年——省下来的那笔资本开支，迟早要一次性还回去」（标签 maintenance_capex_deficit/asset_base_age_depletion/fcf_sustainability_mispricing/replacement_capex_cliff）判为重复。改道建议：维持性资本开支亏空与资产老化（maintenance_capex_underaccrual、depreciation_cliff 等）已被反复挖掘，建议改从需求侧而非自身资产年龄切入资本开支：用下游客户的招标/资本开支计划与在建项目开工节奏去领先本公司订单（downstream_capex_order_lead 类），或转向补贴与审批条件绑定的资本开支履约义务（subsidy_conditioned_capex_fulfillment），即『capex 承诺了但条件不达标』的兑现风险。
```

上一轮查重的回话，接在这条提问的末尾：

```
查重智能体说：这条与《补贴换来的产线，退坡后还得开——产能承诺比补助科目更早变成价格战》重复，建议转向「政府补助与履约承诺（subsidy_dependence、subsidy_conditioned_capex_fulfillment 一类）已被挖掘多次，建议把「附条件义务」这个思路移到对手方在政府一侧的付款责任：政府购买服务/PPP 的付款节点与财政预算年度错配、结算与验收周期拉长导致的应收久期与现金流节奏（public_payer_settlement_cycle、local_public_finance_cycle），即承诺方向反过来——公司已履约而政府付款滞后。」。理由：这与库内记录「补贴绑定投资/产能承诺，市场只对其他收益这一行做一次性折价、不对承诺定价」是同一个机制：补助不是白给、附带着必须履行的资本开支义务，履约进度可以从 capex 和在建工程的变动读出；草稿只是把兑现路径从「退坡后产能集中投放引发价格战」换成「未达标被追回、已确认其他收益冲回、配套资产减值」，赚的是同一笔『附带条件的补助被当成无条件收入』的错价。
```

**直觉提交的草稿**

- 标题：补贴不是白给的，合同里写着要建多少产能——投资进度落后那天，递延收益要退回去
- 标签：subsidy_conditioned_capex_commitment、deferred_income_clawback_risk、grant_performance_condition_breach、policy_conditional_investment_fulfillment
- 方向：long_short，衰减期 180 个交易日

查重那一侧收到的引述原文：

```
直觉智能体提交了草稿《补贴不是白给的，合同里写着要建多少产能——投资进度落后那天，递延收益要退回去》：论点 很多项目拿到的政府补助是附条件的：必须按承诺的投资额、产能规模、开工与投产时点完成，才能按期确认并分期摊入其他收益。补助到账时记在递延收益里，报表上是一笔温和的非流动负债，利润表里则每期贡献一小块「其他收益」，市场把它当稳定的经常性利润、把递延收益当无风险的白拿钱。但条件没达成就得退回或停止拨付——那时不仅摊销中断，已确认的其他收益要冲回，配套建成的低效资产还得减值。错价的来源不是利润里补助占多少，而是「这份补助附带了一笔必须履行的资本开支承诺」，而承诺的履约进度就写在 capex 现金支出与在建工程的变动里。；机制 政府补助以履约义务为对价：企业承诺在约定期限内完成投资与产能，补助先计入递延收益再分期确认。市场按当期其他收益与账面递延收益定价，默认条件必然达成；但履约进度取决于 capex 现金支出和项目投产节奏。当补助余额相对于实际投入偏高、在建工程停滞或投资进度明显落后于承诺时，补助面临追回/停拨，同时确认收入中断、已摊金额冲回、配套资产利用率不足引发减值——利润端与资产端同时修正，而这一修正的时钟是政策考核与验收周期，不是毛利率。
```

**查重的判定**

- 结论：**重复**
- 指认的最近条目：补贴换来的产线，退坡后还得开——产能承诺比补助科目更早变成价格战
- 理由：这与库内记录「补贴绑定投资/产能承诺，市场只对其他收益这一行做一次性折价、不对承诺定价」是同一个机制：补助不是白给、附带着必须履行的资本开支义务，履约进度可以从 capex 和在建工程的变动读出；草稿只是把兑现路径从「退坡后产能集中投放引发价格战」换成「未达标被追回、已确认其他收益冲回、配套资产减值」，赚的是同一笔『附带条件的补助被当成无条件收入』的错价。
- 转向建议：政府补助与履约承诺（subsidy_dependence、subsidy_conditioned_capex_fulfillment 一类）已被挖掘多次，建议把「附条件义务」这个思路移到对手方在政府一侧的付款责任：政府购买服务/PPP 的付款节点与财政预算年度错配、结算与验收周期拉长导致的应收久期与现金流节奏（public_payer_settlement_cycle、local_public_finance_cycle），即承诺方向反过来——公司已履约而政府付款滞后。

### 槽位 1　《联营公司贡献的利润，只在报表上，不在银行账户里——权益法收益的现金含量》

第一次改道就断了，一轮都没走完。
断在第 1 次重写上——解析器给的理由是：`IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4`

### 槽位 3　《股息率高，是因为分母跌得比分子快——靠融资撑着的分红，撑不了几期》

第一次改道就断了，一轮都没走完。
断在第 1 次重写上——解析器给的理由是：`IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4`

### 槽位 4　《十股送十股，公司什么都没多——除权后那个『便宜』的价签，是散户的错觉》

第一次改道就断了，一轮都没走完。
断在第 1 次重写上——解析器给的理由是：`IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4`

所有没能走完的槽位，断在哪一次、为什么断，都记在库里：

| 槽位   | 原稿                                   | 断在第几次 | 原因                                                                          |
| ---- | ------------------------------------ | ----- | --------------------------------------------------------------------------- |
| 0    | 上游的涨价，要过一两个季度才进中游的成本表——毛利率下修那天，市场才相信 | 第 0 次 | ``                                                                          |
| 1    | 联营公司贡献的利润，只在报表上，不在银行账户里——权益法收益的现金含量  | 第 1 次 | `IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4` |
| 3    | 股息率高，是因为分母跌得比分子快——靠融资撑着的分红，撑不了几期     | 第 1 次 | `IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4` |
| 4    | 十股送十股，公司什么都没多——除权后那个『便宜』的价签，是散户的错觉   | 第 1 次 | `IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4` |

解析失败的那一份草稿，库里也留了记录（按草稿 id）：

| 草稿                 | 标题                                  | 原因                                                                          |
| ------------------ | ----------------------------------- | --------------------------------------------------------------------------- |
| `int_227322b61294` | 联营公司贡献的利润，只在报表上，不在银行账户里——权益法收益的现金含量 | `IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4` |
| `int_c64aa1faf3e9` | 股息率高，是因为分母跌得比分子快——靠融资撑着的分红，撑不了几期    | `IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4` |
| `int_4b5e88f672f5` | 十股送十股，公司什么都没多——除权后那个『便宜』的价签，是散户的错觉  | `IntuitionFormatError: intuition #0 carries 5 mechanism tags; expected 2-4` |

---

## 第四幕　结果

### 第一次取样（run_id `experiment_20261028`）

| 环节         | 数量        |
| ---------- | --------- |
| 提出来的草稿     | 5         |
| 第一次判定判重    | 5         |
| 第一次判定判新颖   | 0         |
| 进改道循环的槽位   | 5         |
| 改道后留下的     | 1         |
| 改道后仍重复、丢掉的 | 4         |
| 库条数        | 407 → 415 |

#### 收下的

- **《少数股东愿意按这个价掏钱——上市公司还挂着另一个价》**（改道后留下的） — 子公司引入少数股东增资、少数股东退出时由母公司回购、或子公司向少数股东分红，都是真金白银的定价事件。外部投资者愿意以某一倍数认购子公司新增股权，或母公司愿意以某一价格买回少数股权，等于给这块非上市资产标了价。合并报表只把少数股东权益记成一个账面余额，市场看不到子公司层级的价格，容易把整个母公司按一个笼统的估值倍数或归母利润去定价。当子公司股权在私募市场按显著高于母公司整体隐含倍数的价格成交时，母公司持有的那块资产被二级市场折价；后续子公司分红、再融资、分拆或再次回购会把价格锚定回来。反向则说明母公司整体估值偏高。

#### 丢掉的

- **《锁定期写在发行方案里——解禁那天多出来的筹码，不看你讲的故事》**（改道稿） — 草稿讲的是：换股并购中作为对价支付的股份带有锁定期；解禁日是可提前算出的日历事件；解禁时低成本筹码集中可卖；需求短期无弹性；卖空受限导致悲观者无法提前压价，因此解禁窗口出现可预期负漂移。历史直觉int_18654ae31d98是同一机制的换股并购版本，连『用股本与资本公积阶跃区分发行股份购买资产』的识别方式都一致，差别仅在持有期与描述。
- **《对赌最后一年交出来的利润，是冲线的——承诺期一过，那笔应计要自己走回来》**（改道稿） — 草稿讲的是同一个机制：对赌合约使承诺期内的利润被提前或集中做出来，承诺期一过，失去合约支撑的应计利润便发生反转，而市场把这段并表利润当成持续盈利能力去外推；差别只在草稿把重心放在最末一年的冲线应计和随后的应计反转，而没有强调商誉减值，而历史直觉 int_34a84007418d 与 int_72389f6445de 已经把『承诺期内利润前移、期满后变脸、用扣非利润与经营现金流的落差来识别』这个因果链讲全了。
- **《厂房已经冒烟，账上还叫在建——转固那天，折旧才开始》**（原稿） — 与库内五条在建工程直觉是同一个机制：达到可使用状态不转固→折旧不起算、利息继续资本化→当期毛利率被高估→转固时费用阶跃式释放；换的只是修正窗口和信号表达式，赚的是同一笔折旧欠账。
- **《其他应收款是个筐——关联方的钱先装进去，减值最后才倒出来》**（原稿） — 与库内其他应收款系列完全同源：中性科目藏关联方资金占用、披露颗粒度粗、市场按账面净资产同价定价、减值或问询时资产与利润双杀；只是把触发点写在增速超过营收上，机制未变。
- **《同一阵风先吹到先披露的那家——同行还没公告，价格已经知道了一半》**（原稿） — 与库内多条同业公告扩散直觉完全同机制：同行业共同冲击在先行披露者报表里先显形，市场把财报当个股故事读，后披露同行的盈利预期修正滞后，修正时钟就是同行的公告日；换的只是行业分组细节和持有期。

#### 库的变化

跑完之后的全库状态分布：

| 状态       | 条数   |
| -------- | ---- |
| proposed | 5    |
| rejected | 322  |
| selected | 88   |

本轮写进库的 8 条，全部带 run_id `experiment_20261028`：

| 状态       | 判定        | 标题                                  |
| -------- | --------- | ----------------------------------- |
| rejected | duplicate | 并购买来的利润，减值测试说了算——商誉占净资产越厚，年报越可能还账   |
| rejected | duplicate | 锁定期写在发行方案里——解禁那天多出来的筹码，不看你讲的故事      |
| rejected | duplicate | 对赌最后一年交出来的利润，是冲线的——承诺期一过，那笔应计要自己走回来 |
| rejected | duplicate | 厂房已经冒烟，账上还叫在建——转固那天，折旧才开始           |
| rejected | duplicate | 合并报表赚的钱，越来越不归股东——少数股东先分走的那一块        |
| rejected | duplicate | 其他应收款是个筐——关联方的钱先装进去，减值最后才倒出来        |
| rejected | duplicate | 同一阵风先吹到先披露的那家——同行还没公告，价格已经知道了一半     |
| proposed | novel     | 少数股东愿意按这个价掏钱——上市公司还挂着另一个价           |

### 第二次取样（run_id `experiment_20261028b`）

| 环节         | 数量        |
| ---------- | --------- |
| 提出来的草稿     | 5         |
| 第一次判定判重    | 4         |
| 第一次判定判新颖   | 1         |
| 进改道循环的槽位   | 4         |
| 改道后留下的     | 1         |
| 改道后仍重复、丢掉的 | 4         |
| 库条数        | 415 → 425 |

#### 收下的

- **《刚好过线的那点 ROE，是为了换一张批文——门槛之上的利润，批文落地后要还》** — 再融资（公开增发、配股、可转债等）对最近若干年的净资产收益率有明确或事实上的门槛。ROE 落在门槛上方很窄区间的公司，有很强的动机用一次性收益、费用递延或应计项目把 ROE 推到线以上，因为跨过这条线意味着拿到融资资格。市场把「ROE 达标」当作质地信号来定价，却不区分这个 ROE 是由经营现金流支撑的，还是由非经常性损益和应计在年末凑出来的。一旦发行完成、监管门槛的约束解除，做高 ROE 的动机消失，利润与 ROE 会向经营性水平回落。

#### 丢掉的

- **《为了锁住货源先打出去的那笔款——货没到，现金先变成了上游的信用》**（改道稿） — 与库内多条记录讲的是同一个机制：上游紧张时下游用预付款向上游提供贸易信贷、占用自身营运资金并被动加短期负债，市场把「锁量/锁价」读成利好并线性外推利润，直到现金转换恶化或预付款收不回来才修正——只是把「应付账期同步收缩」换成了「有息负债上升+对手方履约风险」，赚的是同一笔错价。
- **《报表上算作权益的那笔钱，是要付息、还会自动涨价的——票面重置那天，杠杆才回到它该在的地方》**（改道稿） — 这与库内多条记录是同一机制：永续债/优先股计入「其他权益工具」，掩盖真实杠杆和票息成本；票面利率跳升和赎回（借新还旧）是合同规定的修正时点，届时财务费用上升、带息负债替代权益，从而触发重新定价。不同之处只在于表述更偏重「杠杆回到该在的位置」，但赚的是同一笔错价。
- **《用一年期的钱，养三年才见光的资产——再融资窗口一收，账期错配才开始算利息》**（改道稿） — 这与库内多条记录是同一机制：用短期有息负债（含一年内到期非流动负债）支撑在建工程、长期应收等长期资产，市场只看资产负债率与利息保障倍数、不看期限结构与现金覆盖，再融资窗口收紧时滚动成本抬升与资本开支中断同时兑现；该草稿只是把「现金对短债覆盖+融资节奏」作为放大条件，赚的仍是同一笔「总杠杆被定价、期限结构没被定价」的错价。
- **《设备还在转，但它已经跑了二十年——省下来的那笔资本开支，迟早要一次性还回去》**（改道稿） — 这与库内记录讲的是同一个机制：固定资产成新率下滑、折旧按历史成本计提使当期利润与自由现金流被美化，市场把资本开支低谷误读为结构性改善，直到重置周期到来、capex 与折旧同步跳升才重新定价——草稿用的「capex/折旧比+成新率」只是同一机制换了个读数，赚的是同一笔『存量资产年龄决定的重置周期』错价。
- **《补贴不是白给的，合同里写着要建多少产能——投资进度落后那天，递延收益要退回去》**（改道稿） — 这与库内记录「补贴绑定投资/产能承诺，市场只对其他收益这一行做一次性折价、不对承诺定价」是同一个机制：补助不是白给、附带着必须履行的资本开支义务，履约进度可以从 capex 和在建工程的变动读出；草稿只是把兑现路径从「退坡后产能集中投放引发价格战」换成「未达标被追回、已确认其他收益冲回、配套资产减值」，赚的是同一笔『附带条件的补助被当成无条件收入』的错价。
- **《联营公司贡献的利润，只在报表上，不在银行账户里——权益法收益的现金含量》**（原稿） — 权益法投资收益不带来现金、市场按合并净利润同质外推、以「取得投资收益收到的现金」覆盖倍数识别——与库内多条完全同一机制。
- **《股息率高，是因为分母跌得比分子快——靠融资撑着的分红，撑不了几期》**（原稿） — 分红超过自由现金流、靠新增有息负债或消耗存量现金维持、市场按历史股息率外推——库内至少五条同机制直觉，判别变量与修正触发点完全重合。
- **《十股送十股，公司什么都没多——除权后那个『便宜』的价签，是散户的错觉》**（原稿） — 送转只改股本与名义股价、除权后「变便宜」的散户需求冲击与随后回吐——库内多条同机制，连「股本阶跃+资本公积等额减少且无现金流入」的识别口径都一致。

#### 库的变化

跑完之后的全库状态分布：

| 状态       | 条数   |
| -------- | ---- |
| proposed | 6    |
| rejected | 331  |
| selected | 88   |

本轮写进库的 10 条，全部带 run_id `experiment_20261028b`：

| 状态       | 判定        | 标题                                           |
| -------- | --------- | -------------------------------------------- |
| rejected | duplicate | 上游的涨价，要过一两个季度才进中游的成本表——毛利率下修那天，市场才相信         |
| rejected | duplicate | 为了锁住货源先打出去的那笔款——货没到，现金先变成了上游的信用              |
| rejected | duplicate | 报表上算作权益的那笔钱，是要付息、还会自动涨价的——票面重置那天，杠杆才回到它该在的地方 |
| rejected | duplicate | 用一年期的钱，养三年才见光的资产——再融资窗口一收，账期错配才开始算利息         |
| rejected | duplicate | 设备还在转，但它已经跑了二十年——省下来的那笔资本开支，迟早要一次性还回去        |
| rejected | duplicate | 联营公司贡献的利润，只在报表上，不在银行账户里——权益法收益的现金含量          |
| rejected | duplicate | 补贴不是白给的，合同里写着要建多少产能——投资进度落后那天，递延收益要退回去       |
| rejected | duplicate | 股息率高，是因为分母跌得比分子快——靠融资撑着的分红，撑不了几期             |
| rejected | duplicate | 十股送十股，公司什么都没多——除权后那个『便宜』的价签，是散户的错觉           |
| proposed | novel     | 刚好过线的那点 ROE，是为了换一张批文——门槛之上的利润，批文落地后要还        |

---

### 这一轮暴露的几件事

#### 一、改道提示词少写了一条格式要求，六个槽位死在第一次改道上

直觉智能体生成时的提示词里写着「mechanism_tags 给 2 到 4 个标签」，改道时的提示词没有这一条。模型在改道时给 4 到 5 个标签是自然的事，解析器按规则拒收，槽位当场断掉。

两次取样一共 9 个槽位进了改道循环，其中 6 个死在第一次改道，理由都是 `carries 5 mechanism tags; expected 2-4`。
另有 1 个是因为 `universe` 写得太长（上限 120 字），改道提示词同样没提这个长度。

这一条是提示词缺一句话，不是模型不行：同一批模型在生成侧一次过，因为生成侧的提示词写了这条例外。

#### 二、召回很准，余弦把重复和新颖分得很开

9 条被判重的草稿，第一近邻的余弦落在 0.85–0.95；
1 条被判新颖的草稿，第一近邻只有 0.66（这一条是两次取样里唯一一条近邻不高的）。

改造之前在库里测过的两两余弦分布是：P95 = 0.610、P99 = 0.815，同一个机制的典型值落在 0.70–0.90。这一轮看到的形状正好落在这个区间上——0.85 以上是「基本就是同一件事」，0.66 上下是「像但不重复」的灰区。所以检索这一侧不需要额外的阈值，取前 5 条交给判定去分，是站得住的。

查重指认的最近条目全部落在召回的 5 条之内。库里有好几条讲同一件事的记录时，指的未必是第 1 位，但指的那一条机制一样，判定不受影响。

#### 三、判定理由写得具体，能直接当下一轮的提示词用

每条理由都点名了库里的记录，讲清楚了哪几块构件是同一个、差的是持有期还是判别变量。转向建议也不是空话，点名了去哪个族、赚的是哪一段钱。

#### 四、改道确实在换机制，但换到的落点库里多半已经有了

第二次取样的槽位 0 走满 5 轮，每一轮都换了一个机制：

1. 为了锁住货源先打出去的那笔款——货没到，现金先变成了上游的信用
2. 报表上算作权益的那笔钱，是要付息、还会自动涨价的——票面重置那天，杠杆才回到它该在的地方
3. 用一年期的钱，养三年才见光的资产——再融资窗口一收，账期错配才开始算利息
4. 设备还在转，但它已经跑了二十年——省下来的那笔资本开支，迟早要一次性还回去
5. 补贴不是白给的，合同里写着要建多少产能——投资进度落后那天，递延收益要退回去

五轮全被判重。查重给的转向建议指向的族，库里其实也都挖过了：第 1 轮建议「转到预付款/贸易信贷以外」，改道稿偏偏写成了预付款贸易信贷；第 3 轮建议「转向两端都不是债务的期限错配」，改道稿写成了短债长投。模型确实照着 steer 走了，只是 steer 指的方向上已经有人。

这不是改道逻辑坏了，是库已经挖到四百多条，「换一个说法」能落到的地方基本都有人了。

#### 五、多轮历史确实送到了模型眼前

走满 5 轮的那个槽位，5 次改道调用带的历史分别是 0、2、4、6、8 条消息，每轮两条（自己的提问带对方的引述、自己的回答）。底座上限是 10 条，五轮正好不丢任何一轮，报告里的截断计数两次取样都是 0。

#### 六、向量服务这一侧没有成为瓶颈

两次取样一共 12 次向量请求、26 条文本，其余 18 条命中本地缓存（库里的向量早就回填过），失败 0 次，没有重试。
