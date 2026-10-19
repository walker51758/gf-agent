> root
> ├ n0001 ← branch:factor_first（分叉标记，0因子）
> │ ├ n0006 ← +amihud_illiq_20d           Q 0.0693
> │ ├ n0011 ← +amihud_illiq_20            Q 0.0693
> │ └ n0026 ← +asset_growth               Q −0.0286
> ├ n0002 ← branch:strategy_first（分叉标记）
> │ ├ n0007 ← +amihud_illiq_20            Q 0.0693
> │ ├ n0012 ← +amihud_illiq_20d           Q 0.0693
> │ └ n0027 ← +asset_growth               Q −0.0286
> ├ n0003 ← +amihud_illiq_20d             Q 0.0693
> │ ├ n0009 ← +asset_growth               Q 0.1575
> │ │ └ n0038 ← +equity_multiplier        Q 0.0432
> │ ├ n0019 ← +amihud_illiq_20            Q 0.0693
> │ ├ n0022 ← +asset_growth_anomaly       Q 0.1575
> │ ├ n0025 ← 换：illiq_20d→illiq_20      Q 0.0693
> │ ├ n0031 ← top_n:8→12                  Q 0.0581
> │ ├ n0034 ← weighting:equal→proportional Q 0.0704
> │ ├ n0035 ← weight_cap:None→0.4         Q 0.0693
> │ ├ n0036 ← standardize:None→zscore     Q 0.0693
> │ └ n0037 ← gating:加一层 amihud_illiq_20d Q 0.0693
> ├ n0004 ← top_n:8→12（0因子）
> │ ├ n0013 ← +amihud_illiq_20            Q 0.0581
> │ └ n0028 ← +amihud_illiq_20d           Q 0.0581
> ├ n0005 ← weighting:equal→proportional（0因子）
> │ ├ n0014 ← +asset_growth_anomaly       Q −0.0305
> │ └ n0029 ← +amihud_illiq_20            Q 0.0704
> ├ n0008 ← +amihud_illiq_20              Q 0.0693
> │ ├ n0016 ← +amihud_illiq_20d           Q 0.0693
> │ └ n0030 ← +asset_growth               Q 0.1575  ★BEST
> ├ n0010 ← +asset_growth                 Q −0.0286
> │ ├ n0017 ← +amihud_illiq_20            Q 0.1575
> │ ├ n0020 ← +amihud_illiq_20d           Q 0.1575
> │ ├ n0023 ← +asset_growth_anomaly       Q −0.0286
> │ └ n0032 ← 换：growth→illiq_20         Q 0.0693
> └ n0015 ← +asset_growth_anomaly         Q −0.0286
>   ├ n0018 ← +amihud_illiq_20            Q 0.1575
>   ├ n0021 ← +amihud_illiq_20d           Q 0.1575
>   ├ n0024 ← +asset_growth               Q −0.0286
>   └ n0033 ← 换：growth_anomaly→illiq_20 Q 0.0693

现象：

1. 树比较浅。最深到第三层。是否会随着轮数增加变得更深？
2. 基本面和量价因子各自集中在非流动性和资产扩张上。
3. 路径不同，但策略高度重复。asset_growth+amihud_illiq_20+top_n在多条路径上反复出现，只是次序不同。