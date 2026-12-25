"""Cost and unit-economics model for the quality diagnosis (2026-10-02). Pure arithmetic.

Every assumption lives in `ASSUMPTIONS` below, once, with its source; every
table in the report is printed from it, so changing one number and re-running
regenerates all of them::

    .venv/bin/python scripts/quality_diagnosis_costs.py

Token counts were measured locally on the real prompts (o200k tokenizer, see
the report) and scaled by `claude_token_factor` for Anthropic models, whose
tokenizer is not public. Nothing here calls a network service.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Final


@dataclass(frozen=True)
class Assumptions:
    """Every number the model depends on. Change here, nowhere else.

    Attributes
    ----------
    haiku_in_usd_per_mtok, haiku_out_usd_per_mtok
        claude-haiku-4.5 on OpenRouter (public model list, 2026-10-02).
    mini_in_usd_per_mtok, mini_out_usd_per_mtok
        gpt-4o-mini on OpenRouter, the grounding checker.
    openrouter_fee
        Platform fee on card credit purchases (5.5 %).
    eur_per_usd
        Conversion rate (EUR/USD around 1.13 in autumn 2026).
    claude_token_factor
        Claude tokens per o200k token. Calibrated on the paid probe: the shipped
        prompt measured 1,156 billed input tokens where o200k counts ~1,100.
    synthesis_system_tokens_now, synthesis_system_tokens_new
        System prompt, o200k: measured 986 today; the redesigned contract is
        estimated at 1,300 (the probe's prototype billed ~940 tokens in total,
        and the final contract needs the refinements the probe showed).
    synthesis_user_tokens
        Question, channel line and two short facts, o200k, measured 144-332.
    synthesis_out_tokens_now, synthesis_out_tokens_new
        Billed output, measured on the probe: 98 mean today, 263 mean (316 max)
        for the prototype contract.
    grounding_in_tokens_now, grounding_in_tokens_new, grounding_out_tokens
        Grounding call, o200k (gpt-4o-mini uses o200k): system 1,357 measured.
    bounded_synthesis_in_tokens, bounded_synthesis_out_tokens
        Worst case per call AFTER the proposed bounds (facts truncated to
        1,000 chars, max_tokens=700).
    bounded_grounding_in_tokens, bounded_grounding_out_tokens
        Worst case grounding call after bounds.
    extraction_call_usd_typical, extraction_call_usd_full
        From config.py: ~$0.011 for a full 20-message batch; a typical batch
        is smaller.
    supersession_call_usd, backfill_call_usd, variant_episode_usd
        config.py and reports/variant-indexing-part1.txt ($0.0251 / 9).
    stripe_percent, stripe_fixed_eur
        Standard EEA card in Germany: 1.5 % + EUR 0.25 (stripe.com/de/pricing).
    stripe_billing_percent, stripe_tax_percent, managed_payments_percent
        Billing 0.7 %, Tax 0.5 % (no-code), Managed Payments +3.5 %.
    vat_rate
        German VAT, used when the price is VAT-inclusive.
    vps_eur_per_month, domain_eur_per_month
        PLACEHOLDERS for Timur to replace; Lyvure carries all of it here.
    free_guilds_per_paid
        How many Free guilds each paying guild carries.
    free_active_share, free_asks_per_active_day
        Realistic Free usage (not the worst case).
    """

    haiku_in_usd_per_mtok: float = 1.00
    haiku_out_usd_per_mtok: float = 5.00
    mini_in_usd_per_mtok: float = 0.15
    mini_out_usd_per_mtok: float = 0.60
    openrouter_fee: float = 0.055
    eur_per_usd: float = 0.88
    claude_token_factor: float = 1.05
    synthesis_system_tokens_now: int = 986
    synthesis_system_tokens_new: int = 1300
    synthesis_user_tokens: int = 200
    synthesis_out_tokens_now: int = 100
    synthesis_out_tokens_new: int = 280
    grounding_in_tokens_now: int = 1500
    grounding_in_tokens_new: int = 1600
    grounding_out_tokens: int = 80
    bounded_synthesis_in_tokens: int = 6200
    bounded_synthesis_out_tokens: int = 700
    bounded_grounding_in_tokens: int = 4000
    bounded_grounding_out_tokens: int = 300
    extraction_call_usd_typical: float = 0.005
    extraction_call_usd_full: float = 0.011
    supersession_call_usd: float = 0.001
    backfill_call_usd: float = 0.011
    variant_episode_usd: float = 0.0028
    stripe_percent: float = 0.015
    stripe_fixed_eur: float = 0.25
    stripe_billing_percent: float = 0.007
    stripe_tax_percent: float = 0.005
    managed_payments_percent: float = 0.035
    vat_rate: float = 0.19
    vps_eur_per_month: float = 10.0
    domain_eur_per_month: float = 1.25
    free_guilds_per_paid: float = 10.0
    free_active_share: float = 0.15
    free_asks_per_active_day: float = 3.0


ASSUMPTIONS: Final = Assumptions()
DAYS_PER_MONTH: Final = 30


@dataclass(frozen=True)
class Usage:
    """One guild's monthly paid-call volume.

    Attributes
    ----------
    name
        Scenario label.
    asks_per_day, proactive_per_day, extraction_per_day, supersession_per_day
        Daily volumes.
    extraction_full_batches
        True when every extraction call is a full 20-message batch.
    backfill_calls_per_month, new_facts_per_month
        Monthly volumes.
    """

    name: str
    asks_per_day: float
    proactive_per_day: float
    extraction_per_day: float
    supersession_per_day: float
    extraction_full_batches: bool
    backfill_calls_per_month: float
    new_facts_per_month: float


SMALL: Final = Usage("small community", 5, 3, 5, 1, False, 0, 20)
ACTIVE: Final = Usage("active community", 20, 15, 20, 5, False, 30, 60)
# Every per-guild cap at TODAY's default saturated every day; /lyvure-ask, which
# has no cap today, at 150/day.
SATURATED_TODAY: Final = Usage("saturated, today's caps", 150, 60, 50, 50, True, 300, 300)
# Proposed fair-use caps, sized so that ONE guild saturating every cap every
# day costs no more than its subscription nets (see the fair-use table).
SATURATED_PRO: Final = Usage("saturated, Pro caps @9.99", 25, 10, 8, 8, True, 60, 100)
SATURATED_PLUS: Final = Usage("saturated, Plus caps @19.99", 50, 20, 15, 15, True, 150, 200)
# Portfolio shares for the mixed scenario: most paying guilds are small.
MIX: Final = ((SMALL, 0.70), (ACTIVE, 0.25), (SATURATED_PRO, 0.05))


def haiku_usd(tokens_in: float, tokens_out: float, a: Assumptions) -> float:
    """Return the USD cost of one Haiku call, o200k token counts scaled to Claude's."""
    factor = a.claude_token_factor
    return (
        tokens_in * factor * a.haiku_in_usd_per_mtok
        + tokens_out * factor * a.haiku_out_usd_per_mtok
    ) / 1e6


def mini_usd(tokens_in: float, tokens_out: float, a: Assumptions) -> float:
    """Return the USD cost of one gpt-4o-mini call."""
    return (tokens_in * a.mini_in_usd_per_mtok + tokens_out * a.mini_out_usd_per_mtok) / 1e6


def ask_cost_usd(a: Assumptions, *, redesigned: bool) -> float:
    """Return one typical /lyvure-ask: synthesis plus grounding."""
    if redesigned:
        synthesis = haiku_usd(
            a.synthesis_system_tokens_new + a.synthesis_user_tokens, a.synthesis_out_tokens_new, a
        )
        return synthesis + mini_usd(a.grounding_in_tokens_new, a.grounding_out_tokens, a)
    synthesis = haiku_usd(
        a.synthesis_system_tokens_now + a.synthesis_user_tokens, a.synthesis_out_tokens_now, a
    )
    return synthesis + mini_usd(a.grounding_in_tokens_now, a.grounding_out_tokens, a)


def bounded_ask_cost_usd(a: Assumptions) -> float:
    """Return the worst case of one /lyvure-ask once the proposed input/output bounds exist."""
    return haiku_usd(a.bounded_synthesis_in_tokens, a.bounded_synthesis_out_tokens, a) + mini_usd(
        a.bounded_grounding_in_tokens, a.bounded_grounding_out_tokens, a
    )


def unbounded_ask_cost_usd(a: Assumptions) -> float:
    """Return today's pathological /lyvure-ask: ten 4,000-char facts, output until the 30 s timeout."""
    return haiku_usd(14_000, 5_000, a) + mini_usd(5_000, 300, a)


def proactive_cost_usd(a: Assumptions, *, redesigned: bool) -> float:
    """Return one proactive escalation; grounding runs only when the model says it answers (~half)."""
    full = ask_cost_usd(a, redesigned=redesigned)
    grounding = mini_usd(
        a.grounding_in_tokens_new if redesigned else a.grounding_in_tokens_now,
        a.grounding_out_tokens,
        a,
    )
    return full - 0.5 * grounding


def monthly_llm_eur(u: Usage, a: Assumptions, *, redesigned: bool = True) -> float:
    """Return one guild's monthly LLM spend in EUR, OpenRouter fee included."""
    extraction = (
        a.extraction_call_usd_full if u.extraction_full_batches else a.extraction_call_usd_typical
    )
    usd = DAYS_PER_MONTH * (
        u.asks_per_day * ask_cost_usd(a, redesigned=redesigned)
        + u.proactive_per_day * proactive_cost_usd(a, redesigned=redesigned)
        + u.extraction_per_day * extraction
        + u.supersession_per_day * a.supersession_call_usd
    )
    usd += u.backfill_calls_per_month * a.backfill_call_usd
    usd += u.new_facts_per_month * a.variant_episode_usd
    return usd * (1 + a.openrouter_fee) * a.eur_per_usd


def net_revenue_eur(price: float, a: Assumptions, *, vat_inside: bool, managed: bool) -> float:
    """Return what one subscription leaves after VAT (if inside the price) and Stripe fees."""
    percent = a.stripe_percent + a.stripe_billing_percent
    percent += a.managed_payments_percent if managed else a.stripe_tax_percent
    fees = a.stripe_fixed_eur + price * percent
    base = price / (1 + a.vat_rate) if vat_inside else price
    return base - fees


def free_guild_monthly_eur(a: Assumptions, *, realistic: bool, cap_per_day: float) -> float:
    """Return one Free guild's monthly LLM cost: realistic usage, or the cap saturated daily."""
    if realistic:
        asks = a.free_active_share * min(a.free_asks_per_active_day, cap_per_day)
        per_ask = ask_cost_usd(a, redesigned=True)
    else:
        asks = cap_per_day
        per_ask = ask_cost_usd(a, redesigned=True)
    return DAYS_PER_MONTH * asks * per_ask * (1 + a.openrouter_fee) * a.eur_per_usd


def fixed_eur(a: Assumptions) -> float:
    """Return the fixed monthly infrastructure cost."""
    return a.vps_eur_per_month + a.domain_eur_per_month


def mix_llm_eur(a: Assumptions) -> float:
    """Return the average monthly LLM cost of one paying guild under `MIX`."""
    return sum(share * monthly_llm_eur(usage, a) for usage, share in MIX)


def monthly_profit_eur(
    paying: int,
    price: float,
    usage: Usage | None,
    a: Assumptions,
    *,
    vat_inside: bool = True,
    managed: bool = False,
    free_cap: float = 10,
) -> float:
    """Return the operator's monthly profit for `paying` guilds at one usage level (None: MIX)."""
    llm = mix_llm_eur(a) if usage is None else monthly_llm_eur(usage, a)
    per_sub = net_revenue_eur(price, a, vat_inside=vat_inside, managed=managed) - llm
    free = (
        paying
        * a.free_guilds_per_paid
        * free_guild_monthly_eur(a, realistic=True, cap_per_day=free_cap)
    )
    return paying * per_sub - fixed_eur(a) - free


def print_tables(a: Assumptions) -> None:
    """Print every table the report uses."""
    print("## Per-call cost (USD)")
    print(f"/lyvure-ask today, typical            {ask_cost_usd(a, redesigned=False):.4f}")
    print(f"/lyvure-ask redesigned, typical       {ask_cost_usd(a, redesigned=True):.4f}")
    print(f"/lyvure-ask worst case after bounds   {bounded_ask_cost_usd(a):.4f}")
    print(f"/lyvure-ask pathological today        {unbounded_ask_cost_usd(a):.4f}")
    print(
        f"proactive escalation today/new      {proactive_cost_usd(a, redesigned=False):.4f}"
        f" / {proactive_cost_usd(a, redesigned=True):.4f}"
    )
    sonnet = replace(a, haiku_in_usd_per_mtok=2.0, haiku_out_usd_per_mtok=10.0)
    print(f"/lyvure-ask redesigned on Sonnet 5.5  {ask_cost_usd(sonnet, redesigned=True):.4f}")
    print(f"LLM query rewrite (Haiku, 450/60)   {haiku_usd(450, 60, a):.4f}")
    print(f"LLM query rewrite (4o-mini)         {mini_usd(450, 60, a):.5f}")

    print("\n## Monthly LLM cost per paid guild (EUR, OpenRouter fee incl.)")
    for usage in (SMALL, ACTIVE, SATURATED_PRO, SATURATED_PLUS, SATURATED_TODAY):
        print(
            f"{usage.name:30} today {monthly_llm_eur(usage, a, redesigned=False):6.2f}"
            f"  redesigned {monthly_llm_eur(usage, a):6.2f}"
        )
    for usage in (SATURATED_TODAY, SATURATED_PRO):
        no_ask = replace(usage, asks_per_day=0)
        print(f"{usage.name + ', without asks':44} {monthly_llm_eur(no_ask, a):6.2f}")
    print(f"{'portfolio mix (70/25/5)':30} {mix_llm_eur(a):6.2f}")

    print("\n## Free tier worst case (cap saturated every day, typical-size calls), EUR/month")
    for cap in (10, 15, 25):
        one = free_guild_monthly_eur(a, realistic=False, cap_per_day=cap)
        row = "  ".join(f"{n:>6} guilds {one * n:9.2f}" for n in (100, 1_000, 10_000))
        print(f"cap {cap:>2}/day: per guild {one:5.2f} | {row}")
    bound = bounded_ask_cost_usd(a) * (1 + a.openrouter_fee) * a.eur_per_usd * DAYS_PER_MONTH
    print(f"cap 10/day, every call at the bounded maximum: per guild {10 * bound:.2f}")
    realistic = free_guild_monthly_eur(a, realistic=True, cap_per_day=10)
    print(
        f"realistic Free guild: {realistic:.3f} EUR/month; 10,000 guilds {realistic * 10_000:.0f}"
    )

    print("\n## Net revenue per subscription (EUR) at gross price")
    print("price  | VAT inside, direct | VAT inside, Managed | no VAT, direct | no VAT, Managed")
    for price in (4.99, 5.99, 7.99, 9.99, 12.99, 14.99, 19.99):
        cells = [
            net_revenue_eur(price, a, vat_inside=v, managed=m)
            for v, m in ((True, False), (True, True), (False, False), (False, True))
        ]
        print(f"{price:5.2f}  | " + " | ".join(f"{c:6.2f}" for c in cells))

    print("\n## Monthly profit (EUR), VAT inside, Stripe direct, Free carried 10:1, Pro caps")
    profiles: tuple[tuple[str, Usage | None], ...] = (
        ("mix", None),
        ("all active", ACTIVE),
        ("all saturated", SATURATED_PRO),
    )
    for label, profile in profiles:
        for price in (4.99, 7.99, 9.99, 14.99):
            row = "  ".join(
                f"{n:>3}: {monthly_profit_eur(n, price, profile, a):8.2f}" for n in (10, 50, 200)
            )
            print(f"{label:14} {price:5.2f} | {row}")

    print("\n## Break-even paying guilds (mix, VAT inside, direct)")
    free = a.free_guilds_per_paid * free_guild_monthly_eur(a, realistic=True, cap_per_day=10)
    for price in (4.99, 5.99, 7.99, 9.99, 14.99):
        margin = net_revenue_eur(price, a, vat_inside=True, managed=False) - mix_llm_eur(a) - free
        verdict = f"{fixed_eur(a) / margin:5.1f} guilds" if margin > 0 else "never"
        print(f"{price:5.2f}: margin/guild {margin:6.2f} -> {verdict}")

    print("\n## Fair use: one guild saturating the proposed caps every day")
    for tier, price_point in ((SATURATED_PRO, 9.99), (SATURATED_PLUS, 19.99)):
        cost = monthly_llm_eur(tier, a)
        net = net_revenue_eur(price_point, a, vat_inside=True, managed=False)
        print(f"{tier.name:30} LLM {cost:6.2f} vs net {net:6.2f} -> {net - cost:+6.2f}")
    saturated = monthly_llm_eur(SATURATED_PRO, a)
    rest = monthly_llm_eur(replace(SATURATED_PRO, asks_per_day=0), a)
    per_ask_month = (
        ask_cost_usd(a, redesigned=True) * DAYS_PER_MONTH * (1 + a.openrouter_fee) * a.eur_per_usd
    )
    for price in (7.99, 9.99, 12.99, 14.99):
        net = net_revenue_eur(price, a, vat_inside=True, managed=False)
        room = net - rest
        asks = f"{room / per_ask_month:5.0f} asks/day" if room > 0 else "negative"
        print(
            f"{price:5.2f}: net {net:5.2f}, saturated LLM {saturated:5.2f} -> {net - saturated:+6.2f};"
            f" max asks/day before a loss (other caps saturated): {asks}"
        )

    print("\n## Higher tier: today's caps saturated, Haiku vs Sonnet 5.5 synthesis")
    for label, model in (("Haiku", a), ("Sonnet 5.5", sonnet)):
        cost = monthly_llm_eur(SATURATED_TODAY, model)
        print(
            f"{label:10} saturated {cost:6.2f} EUR -> break-even gross price {(cost + a.stripe_fixed_eur) * (1 + a.vat_rate) / (1 - (a.stripe_percent + a.stripe_billing_percent + a.stripe_tax_percent) * (1 + a.vat_rate)):6.2f}"
        )


def sensitivity(a: Assumptions) -> None:
    """Print how far monthly profit moves when each assumption moves by half."""

    def base(x: Assumptions) -> float:
        return monthly_profit_eur(50, 9.99, None, x)

    reference = base(a)
    print(f"\n## Sensitivity: 50 paying guilds, EUR 9.99, mix -> profit {reference:.2f} EUR/month")
    knobs: dict[str, Callable[[float], Assumptions]] = {
        "LLM prices (all)": lambda f: replace(
            a,
            haiku_in_usd_per_mtok=a.haiku_in_usd_per_mtok * f,
            haiku_out_usd_per_mtok=a.haiku_out_usd_per_mtok * f,
            mini_in_usd_per_mtok=a.mini_in_usd_per_mtok * f,
            mini_out_usd_per_mtok=a.mini_out_usd_per_mtok * f,
            extraction_call_usd_typical=a.extraction_call_usd_typical * f,
            extraction_call_usd_full=a.extraction_call_usd_full * f,
            supersession_call_usd=a.supersession_call_usd * f,
            backfill_call_usd=a.backfill_call_usd * f,
            variant_episode_usd=a.variant_episode_usd * f,
        ),
        "extraction cost/call": lambda f: replace(
            a,
            extraction_call_usd_typical=a.extraction_call_usd_typical * f,
            extraction_call_usd_full=a.extraction_call_usd_full * f,
        ),
        "answer length (out tokens)": lambda f: replace(
            a, synthesis_out_tokens_new=int(a.synthesis_out_tokens_new * f)
        ),
        "VPS cost": lambda f: replace(a, vps_eur_per_month=a.vps_eur_per_month * f),
        "Free guilds per paid": lambda f: replace(
            a, free_guilds_per_paid=a.free_guilds_per_paid * f
        ),
        "Free active share": lambda f: replace(a, free_active_share=a.free_active_share * f),
        "EUR per USD": lambda f: replace(a, eur_per_usd=a.eur_per_usd * f),
        "Stripe percent": lambda f: replace(a, stripe_percent=a.stripe_percent * f),
    }
    for name, make in knobs.items():
        low, high = base(make(0.5)), base(make(1.5))
        print(f"{name:28} x0.5 {low - reference:+8.2f}   x1.5 {high - reference:+8.2f}")
    print(
        f"{'no VAT inside the price':28} {monthly_profit_eur(50, 9.99, None, a, vat_inside=False) - reference:+8.2f}"
    )
    print(
        f"{'Managed Payments':28} {monthly_profit_eur(50, 9.99, None, a, managed=True) - reference:+8.2f}"
    )
    print(f"{'every guild active':28} {monthly_profit_eur(50, 9.99, ACTIVE, a) - reference:+8.2f}")
    print(
        f"{'every guild saturated (Pro)':28} {monthly_profit_eur(50, 9.99, SATURATED_PRO, a) - reference:+8.2f}"
    )


if __name__ == "__main__":
    print_tables(ASSUMPTIONS)
    sensitivity(ASSUMPTIONS)
