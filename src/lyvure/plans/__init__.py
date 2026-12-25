"""Plans and quotas (Stufe 6a): Free, Pro and Pro Plus, behind PLAN_TIERS_ENABLED.

What a plan allows lives here, split into small modules that each answer one
question:

- `lyvure.plans.limits` -- the frozen per-plan limits built from settings, and
  which capabilities a plan has;
- `lyvure.plans.calendar` -- the UTC day and month windows every quota counts in;
- `lyvure.plans.text_limit` -- cutting a message to the prompt limit without
  breaking a character;
- `lyvure.plans.capture` -- which capture channels run, the held queue's bound
  and the Free review pause;
- `lyvure.plans.imports` -- how much importing older messages a guild has left;
- `lyvure.plans.cost_brake` -- the Free-wide daily brake and the per-guild
  monthly brake;
- `lyvure.plans.trials` -- when a guild gets its one trial;
- `lyvure.plans.usage` -- the numbers /lyvure-plan shows.

With PLAN_TIERS_ENABLED off nothing in this package is called: every call site
keeps its pre-Stufe-6a path. This package imports lyvure.billing and lyvure.db,
never a Discord or model-calling module, except `lyvure.plans.trials`, which is
given a guild by its caller.
"""
