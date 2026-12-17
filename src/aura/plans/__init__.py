"""Plans and quotas (Stufe 6a): Free, Pro and Pro Plus, behind PLAN_TIERS_ENABLED.

What a plan allows lives here, split into small modules that each answer one
question:

- `aura.plans.limits` -- the frozen per-plan limits built from settings, and
  which capabilities a plan has;
- `aura.plans.calendar` -- the UTC day and month windows every quota counts in;
- `aura.plans.text_limit` -- cutting a message to the prompt limit without
  breaking a character;
- `aura.plans.capture` -- which capture channels run, the held queue's bound
  and the Free review pause;
- `aura.plans.imports` -- how much importing older messages a guild has left;
- `aura.plans.cost_brake` -- the Free-wide daily brake and the per-guild
  monthly brake;
- `aura.plans.trials` -- when a guild gets its one trial;
- `aura.plans.usage` -- the numbers /aura-plan shows.

With PLAN_TIERS_ENABLED off nothing in this package is called: every call site
keeps its pre-Stufe-6a path. This package imports aura.billing and aura.db,
never a Discord or model-calling module, except `aura.plans.trials`, which is
given a guild by its caller.
"""
