"""Shared plumbing for the Stufe 6h paid harnesses: run-time prices, the ledger, the arms.

    from knowledge_care_paid import open_ledger, install, ARMS

THIS SPENDS REAL MONEY only through the harnesses that import it, under the
rules of every paid harness here: refused unless LYVURE_RUN_REAL_LLM is set,
every call metered by scripts/llm_metering.py against its bucket and the total
ceiling BEFORE the request leaves (Stufe 6h: 15 USD in all).

Prices are read from OpenRouter's public model list at the moment a harness
starts (the standing rule: a carried price went stale by 3.7x once); the
provider's own reported cost is what the ledger books per call.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_metering import (
    RUN_REAL_LLM_ENV,
    ArmRouting,
    CallRecord,
    CeilingReachedError,
    Ledger,
    ModelPrice,
    install_metering,
)

BUCKET_CEILINGS: Final[dict[str, float]] = {
    "pilot": 0.50,
    "pairs": 4.00,
    "timeline": 3.00,
    "e2e": 2.50,
    "reserve": 5.00,
}
TOTAL_CEILING: Final = 15.00

_MODELS_URL: Final = "https://openrouter.ai/api/v1/models"


@dataclass(frozen=True)
class PaidArm:
    """One model as a harness calls it.

    Attributes
    ----------
    key
        Short name for files and tables.
    model
        The litellm model string.
    routing
        Request options the metering adds (reasoning, output ceiling).
    """

    key: str
    model: str
    routing: ArmRouting = field(default_factory=ArmRouting)


ARMS: Final[dict[str, PaidArm]] = {
    arm.key: arm
    for arm in (
        # The supersession judge as .env.example ships it.
        PaidArm("haiku", "openrouter/anthropic/claude-haiku-4.5"),
        # The judge P5c measured with no wrong replacement at all.
        PaidArm(
            "gemini38",
            "openrouter/google/gemini-3.8-flash",
            ArmRouting(reasoning={"effort": "low"}, max_tokens=2000),
        ),
        # The proactive answer route of production (Stufe 6g memory: v2 with
        # DeepSeek V4.1 Flash, 4000 output tokens) and its checker candidates.
        PaidArm(
            "deepseek-think",
            "openrouter/deepseek/deepseek-v4.1-flash",
            ArmRouting(max_tokens=4000),
        ),
        PaidArm("gpt4omini", "openrouter/openai/gpt-4o-mini"),
    )
}


def require_opt_in() -> bool:
    """Report whether the operator opted in to paid calls (and say so when not)."""
    if os.environ.get(RUN_REAL_LLM_ENV):
        return True
    print(f"Refusing to spend money: set {RUN_REAL_LLM_ENV}=1 to run this harness.")
    return False


def runtime_prices(models: list[str]) -> dict[str, ModelPrice]:
    """Read the listed price of each model from OpenRouter's public list.

    Parameters
    ----------
    models
        litellm model strings ("openrouter/<id>").

    Returns
    -------
    dict[str, ModelPrice]
        By litellm model string; a model missing from the list is left out
        (the metering then refuses it).
    """
    with urllib.request.urlopen(_MODELS_URL, timeout=30) as response:
        listing = json.load(response)["data"]
    by_id = {entry["id"]: entry for entry in listing}
    table: dict[str, ModelPrice] = {}
    for model in models:
        entry = by_id.get(model.removeprefix("openrouter/"))
        if entry is None:
            continue
        pricing = entry["pricing"]
        table[model] = ModelPrice(
            input_usd=float(pricing["prompt"]) * 1_000_000,
            output_usd=float(pricing["completion"]) * 1_000_000,
        )
    return table


def harness_environment() -> None:
    """Give load_settings() the placeholders a harness needs (never a real token)."""
    os.environ.setdefault("DISCORD_TOKEN", "harness-placeholder")


def open_ledger(path: Path) -> Ledger:
    """Open (or create) the run's ledger with the Stufe 6h ceilings."""
    return Ledger(path, BUCKET_CEILINGS, TOTAL_CEILING)


CEILING_HITS: list[str] = []


def install(
    ledger: Ledger,
    *,
    bucket: str,
    label: str,
    arms: list[PaidArm],
    records: dict[str, CallRecord],
) -> Callable[[], None]:
    """Meter every litellm call of the process for these arms, prices read now.

    Parameters
    ----------
    ledger
        The run's ledger.
    bucket, label
        Where and under which name each call is booked.
    arms
        The models the run may call.
    records
        Receives each call's raw record by tag.

    Returns
    -------
    Callable[[], None]
        Restores litellm.
    """
    prices = runtime_prices([arm.model for arm in arms])
    for arm in arms:
        price = prices.get(arm.model)
        shown = f"${price.input_usd:.3f}/${price.output_usd:.3f} per Mtok" if price else "NO PRICE"
        print(f"price {arm.model}: {shown}", flush=True)
    restore = install_metering(
        ledger,
        bucket=bucket,
        label=label,
        records=records,
        prices=prices,
        routing={arm.model: arm.routing for arm in arms},
    )
    import litellm

    metered = litellm.acompletion

    async def noting(*args: Any, **kwargs: Any) -> Any:
        try:
            return await metered(*args, **kwargs)
        except CeilingReachedError as exc:
            CEILING_HITS.append(str(exc))
            print(f"CEILING: {exc}", flush=True)
            raise

    litellm.acompletion = noting

    def restore_all() -> None:
        litellm.acompletion = metered
        restore()

    return restore_all
