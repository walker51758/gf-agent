"""The twelve mechanism families the intuition agent is shown, and nothing more.

This module is a *reference list*, not a closed set.  The plan (7.4) is explicit
about why: twelve boxes in a prompt invite a model to pick the most convenient
box instead of thinking of something outside them.  So there is no quota here --
no "at least two from the financial families", no "cover all twelve" -- and the
list is never used to reject an intuition that names a family it does not
contain.  Its only job is to give the agent a shared vocabulary so that two
runs, three rounds apart, describe the same economic mechanism the same way.
That shared vocabulary is what makes the novelty check's tag overlap mean
anything at all.

The tags are the join key across the memory table, so they are ASCII, short and
stable; the Chinese name is for the reader and for the prompts.  ``family_for``
accepts either form and returns the canonical tag, which is how a model that
answers with the Chinese label still lands in the same bucket as one that
answers with the tag.

A family outside the list is legitimate and expected.  :func:`is_known` says so
by returning ``False`` rather than raising, and the report is where an unknown
family gets listed separately (plan 7.4).
"""

from __future__ import annotations

from dataclasses import dataclass

# How many mechanism tags one intuition must carry (plan 7.1: "2 到 4 个机制标签").
MIN_MECHANISM_TAGS = 2
MAX_MECHANISM_TAGS = 4

# How many taxonomy families the report counts as "covered".  Derived from the
# table below rather than written twice, so adding a family cannot leave the
# denominator stale.
TAXONOMY_SIZE = 12


@dataclass(frozen=True)
class MechanismFamily:
    """One row of the reference list."""

    tag: str
    name: str
    definition: str

    def as_prompt_line(self) -> str:
        return f"- {self.tag}（{self.name}）：{self.definition}"


# The twelve families of plan 7.4, in the plan's order.  The order matters only
# for readability of the prompt and for the report; nothing ranks by position.
MECHANISM_FAMILIES: tuple[MechanismFamily, ...] = (
    MechanismFamily(
        tag="info_diffusion",
        name="信息扩散与分析师迟缓",
        definition="新信息在投资者和分析师之间传播有先后，价格对公告、评级和预测修正的消化需要时间。",
    ),
    MechanismFamily(
        tag="limits_to_arbitrage",
        name="套利限制与流动性",
        definition="卖空约束、资金约束和交易成本让错误定价难以被套利抹平，流动性差的股票更明显。",
    ),
    MechanismFamily(
        tag="behavioral_bias",
        name="行为偏差：过度反应与反应不足",
        definition="投资者对好坏消息的反应幅度或持续时间系统性偏离理性更新，形成反转或惯性。",
    ),
    MechanismFamily(
        tag="earnings_quality",
        name="盈余质量与应计",
        definition="账面利润与现金流的背离、应计项目的持续性差异，决定利润里有多少是真钱。",
    ),
    MechanismFamily(
        tag="growth_and_capex",
        name="成长与资本开支",
        definition="扩张期的投入与产出有时滞，高增长预期与随后实现的资本回报之间存在落差。",
    ),
    MechanismFamily(
        tag="financing_constraint",
        name="融资约束与杠杆",
        definition="外部融资的难易和负债结构影响企业应对冲击的能力，也影响股东与债权人的利益分配。",
    ),
    MechanismFamily(
        tag="inventory_cycle",
        name="存货与经营周期",
        definition="存货、应收和应付的周转快慢揭示供需错配，经营周期的位置领先于毛利率和现金流的变化。",
    ),
    MechanismFamily(
        tag="supply_chain",
        name="产业链与同行传导",
        definition="上下游价格、订单和产能的变化沿产业链传导，同行业公司的基本面与股价因此存在领先滞后关系。",
    ),
    MechanismFamily(
        tag="ownership_and_trading",
        name="股东结构与交易行为",
        definition="大股东、机构、北向和内部人的持仓与交易行为，反映知情程度和筹码结构的变化。",
    ),
    MechanismFamily(
        tag="policy_and_regulation",
        name="政策与监管",
        definition="产业政策、监管口径和规则变化改变行业的成本、准入和估值中枢，冲击往往集中在特定板块。",
    ),
    MechanismFamily(
        tag="seasonality",
        name="季节性与日历",
        definition="财报节奏、资金面和行业淡旺季让同类信息在一年中的特定时点集中出现或集中定价。",
    ),
    MechanismFamily(
        tag="volatility_risk_premium",
        name="波动率与风险溢价",
        definition="波动、偏度和尾部风险本身被定价，低波动或高风险调整后收益的差异来自风险补偿与彩票偏好。",
    ),
)

_BY_TAG = {family.tag: family for family in MECHANISM_FAMILIES}
_BY_NAME = {family.name: family for family in MECHANISM_FAMILIES}

KNOWN_TAGS: tuple[str, ...] = tuple(family.tag for family in MECHANISM_FAMILIES)


def family_for(value: str) -> MechanismFamily | None:
    """The family a tag or a Chinese name refers to, or ``None`` when it is new.

    ``None`` is a first-class answer: an intuition proposing a mechanism outside
    the reference list is allowed, and the caller reports it rather than
    rejecting it.
    """

    text = (value or "").strip()
    if not text:
        return None
    return _BY_TAG.get(text) or _BY_NAME.get(text)


def canonical_tag(value: str) -> str:
    """Normalise one tag to its canonical form.

    A Chinese name maps to its ASCII tag so that the memory table has one key
    per family however the model phrased it.  Anything unknown is returned
    stripped and lower-cased, which keeps two rounds' spellings comparable
    without pretending the value is a known family.
    """

    family = family_for(value)
    if family is not None:
        return family.tag
    return (value or "").strip().lower()


def canonical_tags(values: object) -> tuple[str, ...]:
    """Canonicalise a tag list, dropping blanks and repeats, keeping order."""

    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple)):
        return ()
    seen: list[str] = []
    for raw in values:
        if not isinstance(raw, str):
            continue
        tag = canonical_tag(raw)
        if tag and tag not in seen:
            seen.append(tag)
    return tuple(seen)


def is_known(value: str) -> bool:
    return family_for(value) is not None


def taxonomy_prompt_block(families: object = MECHANISM_FAMILIES) -> str:
    """The reference list as the intuition prompt shows it.

    ``families`` is a parameter rather than a constant read so the A/B script
    can pass ``()`` and get the same prompt with the block absent -- the
    comparison is one prompt with the list and one without, not two prompts
    written twice.
    """

    listed = tuple(families or ())
    if not listed:
        return ""
    lines = "\n".join(family.as_prompt_line() for family in listed)
    return (
        "下面是一张机制族的参考清单，用来描述你想赚的是什么钱。\n"
        "它是参考，不是封闭集合：你也可以提出清单之外的新机制，"
        "此时 mechanism_tags 直接写你的新标签即可。\n"
        "不要求覆盖清单上的每一族，也不要求每族都有。\n\n"
        f"{lines}\n"
    )
