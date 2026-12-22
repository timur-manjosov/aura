"""Current, model-free welcome summaries.

Automatic welcomes use the configured channel. A recipient may explicitly
request one private copy via /aura-help. Failed channel sends never trigger
a private message. Both destinations share the same UTC daily allowance.
"""

from aura.onboarding.builder import OnboardingContent, build_onboarding_content
from aura.onboarding.formatter import build_onboarding_embed, onboarding_locale
from aura.onboarding.gateway import ClientOnboardingGateway, OnboardingGateway
from aura.onboarding.listener import handle_member_join

__all__ = [
    "ClientOnboardingGateway",
    "OnboardingContent",
    "OnboardingGateway",
    "build_onboarding_content",
    "build_onboarding_embed",
    "handle_member_join",
    "onboarding_locale",
]
