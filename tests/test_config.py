"""Tests for lyvure.config: settings loading and validation.

Every test clears the relevant environment variables first (clean_env,
below) so behavior is deterministic regardless of what's actually exported
in the shell running the tests, or whether a real .env happens to exist in
the current working directory.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lyvure.config import ConfigurationError, ModelComponent, Settings, load_settings

_ENV_KEYS = (
    "DISCORD_TOKEN",
    "LLM_PROVIDER",
    "LLM_API_KEY",
    "SYNTHESIS_MODEL",
    "PROACTIVE_MODEL",
    "SIMILARITY_THRESHOLD",
    "PROACTIVE_QUESTION_THRESHOLD",
    "PROACTIVE_SIMILARITY_THRESHOLD",
    "PROACTIVE_CONFIDENCE_GAP",
    "PROACTIVE_COOLDOWN_SECONDS",
    "PROACTIVE_DAILY_CAP",
    "VARIANT_MODEL",
    "VARIANT_AUDIT_MODEL",
    "VARIANT_COUNT",
    "VARIANT_DAILY_CAP",
    "BACKFILL_DAILY_CAP",
    "BACKFILL_PAGE_PAUSE_SECONDS",
    "BACKFILL_CHECK_INTERVAL_SECONDS",
    "DATABASE_PATH",
    "EMBEDDING_MODEL",
    "LOG_LEVEL",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def _settings(**overrides: str) -> Settings:
    """Build Settings from explicit values only, ignoring any real .env file on disk."""
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


class TestDiscordTokenValidation:
    def test_valid_token_is_accepted_and_stripped(self) -> None:
        settings = _settings(discord_token="  abc123  ")
        assert settings.discord_token.get_secret_value() == "abc123"

    def test_missing_token_raises(self) -> None:
        with pytest.raises(ValueError, match="DISCORD_TOKEN"):
            _settings()

    def test_missing_token_error_points_to_env_example(self) -> None:
        with pytest.raises(ValueError, match=r"\.env\.example"):
            _settings()

    def test_empty_string_token_raises(self) -> None:
        with pytest.raises(ValueError, match="DISCORD_TOKEN"):
            _settings(discord_token="")

    def test_whitespace_only_token_raises(self) -> None:
        with pytest.raises(ValueError, match="DISCORD_TOKEN"):
            _settings(discord_token="   \t\n  ")


class TestDefaults:
    def test_default_values(self) -> None:
        settings = _settings(discord_token="valid-token")
        assert settings.llm_provider is None
        assert settings.llm_api_key is None
        assert settings.synthesis_model is None
        assert settings.similarity_threshold == 0.4
        assert settings.database_path == "data/lyvure.db"
        assert (
            settings.embedding_model
            == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        assert settings.log_level == "INFO"

    def test_proactive_defaults(self) -> None:
        # Phase 2b-3 recalibration -- see config.py for the per-field
        # evidence from the phase-2b-2 synthetic-corpus simulation.
        # question/similarity are further loosened beyond that calibration
        # as a deliberate, permanent operational decision (same sweeps, more
        # recall-friendly rows) -- see config.py's comments and
        # reports/operational-values-decision.txt.
        settings = _settings(discord_token="valid-token")
        assert settings.proactive_question_threshold == -0.22
        assert settings.proactive_similarity_threshold == 0.20
        assert settings.proactive_confidence_gap == 0.05
        assert settings.proactive_cooldown_seconds == 900.0
        assert settings.proactive_daily_cap == 60

    def test_extraction_default(self) -> None:
        # Phase 3a-1b calibrated -0.02 (supersedes 3a-1's -0.03) -- see
        # config.py for the full sweep evidence. -0.04 is used instead as a
        # deliberate, permanent operational decision (same sweep, a
        # different, more recall-friendly row); see config.py's
        # extraction_fact_worthiness_threshold comment and
        # reports/operational-values-decision.txt.
        settings = _settings(discord_token="valid-token")
        assert settings.extraction_fact_worthiness_threshold == -0.04

    def test_extraction_pipeline_defaults(self) -> None:
        # Phase 3a-2's knobs. Pinned here so a change to any of them is a
        # decision someone made rather than a drift nobody noticed -- these
        # bound real spending.
        settings = _settings(discord_token="valid-token")
        assert settings.extraction_batch_window_seconds == 300.0
        assert settings.extraction_batch_max_messages == 20
        assert settings.extraction_daily_cap == 50
        # Extraction-dedup-threshold-calibration report: 0.60, down from 0.70,
        # see config.py for the full sweep evidence. 0.53 is used instead as a
        # deliberate, permanent operational decision (same report's named
        # recall-leaning alternative); see config.py's
        # extraction_dedup_similarity_threshold comment and
        # reports/operational-values-decision.txt.
        assert settings.extraction_dedup_similarity_threshold == 0.53
        # Unset by default, like every other model: a hardcoded model with no
        # key would look configured in code while failing on every call.
        assert settings.extraction_model is None

    def test_supersession_defaults(self) -> None:
        # Phase 3a-3's own budget, deliberately independent of extraction's so
        # that spending every judgement cannot consume the extraction calls that
        # produce candidates in the first place.
        settings = _settings(discord_token="valid-token")
        assert settings.supersession_daily_cap == 50
        assert settings.supersession_model is None

    def test_backfill_defaults(self) -> None:
        # Phase 3b's knobs. Pinned here for the same reason the extraction ones
        # are: the cap bounds real spending, and a drift in it should be a
        # decision someone made rather than something nobody noticed.
        settings = _settings(discord_token="valid-token")
        assert settings.backfill_daily_cap == 30
        assert settings.backfill_page_pause_seconds == 1.0
        assert settings.backfill_check_interval_seconds == 30.0

    def test_backfills_budget_sits_under_extractions_on_purpose(self) -> None:
        # Not a coincidence and not a free choice: on a day where both are
        # saturated, the always-on mechanism must keep the larger share, because
        # live extraction has no second chance at a message and backfill has
        # nothing but second chances. See config.py's backfill_daily_cap comment.
        settings = _settings(discord_token="valid-token")
        assert settings.backfill_daily_cap < settings.extraction_daily_cap

    def test_backfill_has_no_model_of_its_own(self) -> None:
        # Deliberate: backfill runs the extraction chain, so a separate model
        # value would be a second definition of what a fact looks like. There is
        # no BACKFILL_MODEL and there should not be one.
        assert not any(component.value.startswith("backfill") for component in ModelComponent)
        assert not hasattr(_settings(discord_token="valid-token"), "backfill_model")

    def test_the_proactive_gate_bar_may_now_be_looser_than_the_direct_query_bar(self) -> None:
        # Phase 2b-3 deliberately inverted the ordering this test asserted
        # through Phase 2b-2: proactive_similarity_threshold (now further
        # loosened below its 0.30 calibrated default as a permanent
        # operational decision) is BELOW similarity_threshold (0.4). That is
        # safe, not a regression, because the two thresholds serve different
        # purposes and always have: proactive_similarity_threshold is only
        # the gate's "is this worth attempting" bar (lyvure.proactive.gate),
        # while the content
        # actually handed to the LLM is independently re-filtered by
        # similarity_threshold in lyvure.proactive.responder.respond_with_
        # synthesis, regardless of how loose the gate is -- see
        # test_proactive_responder.py::test_a_fact_between_the_gate_bar_and_
        # the_direct_query_bar_still_never_synthesizes for the proof. This
        # test just pins the new, intentional ordering so a future change
        # doesn't silently drift back without a decision behind it.
        settings = _settings(discord_token="valid-token")
        assert settings.proactive_similarity_threshold < settings.similarity_threshold

    def test_overrides_are_respected(self) -> None:
        settings = _settings(
            discord_token="valid-token",
            llm_provider="openai",
            log_level="DEBUG",
        )
        assert settings.llm_provider == "openai"
        assert settings.log_level == "DEBUG"


class TestProactiveSettingsValidation:
    """A typo in .env must abort startup, not silently disable a safety net."""

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            # -2.0 is the score question_likeness returns for text it cannot
            # score at all, so a threshold there would admit empty messages.
            ("PROACTIVE_QUESTION_THRESHOLD", "-2.0"),
            ("PROACTIVE_QUESTION_THRESHOLD", "-3"),
            ("PROACTIVE_QUESTION_THRESHOLD", "2.5"),
            ("PROACTIVE_QUESTION_THRESHOLD", "not-a-number"),
            # Outside the range a cosine similarity can occupy, so it would
            # either never match or always match.
            ("PROACTIVE_SIMILARITY_THRESHOLD", "1.5"),
            ("PROACTIVE_SIMILARITY_THRESHOLD", "-1.5"),
            ("PROACTIVE_CONFIDENCE_GAP", "-0.1"),
            ("PROACTIVE_CONFIDENCE_GAP", "3"),
            ("PROACTIVE_COOLDOWN_SECONDS", "-1"),
            # A negative cap is the dangerous one: read as "no cap" by a naive
            # comparison, it would remove the daily limit entirely.
            ("PROACTIVE_DAILY_CAP", "-1"),
            ("PROACTIVE_DAILY_CAP", "1.5"),
            ("EXTRACTION_FACT_WORTHINESS_THRESHOLD", "-2.0"),
            ("EXTRACTION_FACT_WORTHINESS_THRESHOLD", "2.5"),
            ("EXTRACTION_FACT_WORTHINESS_THRESHOLD", "not-a-number"),
            # A negative backfill cap is the dangerous one, for the same reason
            # a negative proactive cap is: read as "no cap" it removes the
            # limit entirely -- and this one bounds a bulk job over a whole
            # channel's history.
            ("BACKFILL_DAILY_CAP", "-1"),
            ("BACKFILL_DAILY_CAP", "1.5"),
            ("BACKFILL_DAILY_CAP", "not-a-number"),
            ("BACKFILL_PAGE_PAUSE_SECONDS", "-1"),
            ("BACKFILL_PAGE_PAUSE_SECONDS", "3600"),
            # Zero would spin the worker task against the database in a tight
            # loop; a value in days would leave a capped run stalled most of a
            # day after its budget resets at midnight.
            ("BACKFILL_CHECK_INTERVAL_SECONDS", "0"),
            ("BACKFILL_CHECK_INTERVAL_SECONDS", "0.5"),
            ("BACKFILL_CHECK_INTERVAL_SECONDS", "999999"),
        ],
    )
    def test_an_out_of_range_value_is_refused_with_a_readable_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, key: str, value: str
    ) -> None:
        monkeypatch.chdir(tmp_path)  # no .env file here
        monkeypatch.setenv("DISCORD_TOKEN", "valid-token")
        monkeypatch.setenv(key, value)

        with pytest.raises(ConfigurationError):
            load_settings()

    @pytest.mark.parametrize(
        ("key", "value", "attribute", "expected"),
        [
            ("PROACTIVE_QUESTION_THRESHOLD", "0.05", "proactive_question_threshold", 0.05),
            ("PROACTIVE_SIMILARITY_THRESHOLD", "0.5", "proactive_similarity_threshold", 0.5),
            ("PROACTIVE_CONFIDENCE_GAP", "0.0", "proactive_confidence_gap", 0.0),
            ("PROACTIVE_COOLDOWN_SECONDS", "0", "proactive_cooldown_seconds", 0.0),
            # Zero is a deliberate off switch for proactive relief, not a
            # misconfiguration, so it has to be accepted.
            ("PROACTIVE_DAILY_CAP", "0", "proactive_daily_cap", 0),
            ("PROACTIVE_DAILY_CAP", "500", "proactive_daily_cap", 500),
            (
                "EXTRACTION_FACT_WORTHINESS_THRESHOLD",
                "0.1",
                "extraction_fact_worthiness_threshold",
                0.1,
            ),
            # Zero is a deliberate off switch for backfill -- it stops every run
            # in its tracks without losing a cursor and without touching live
            # extraction -- so it has to be accepted.
            ("BACKFILL_DAILY_CAP", "0", "backfill_daily_cap", 0),
            ("BACKFILL_DAILY_CAP", "200", "backfill_daily_cap", 200),
            # Zero means "as fast as discord.py allows", which is a reasonable
            # choice against a small private test server.
            ("BACKFILL_PAGE_PAUSE_SECONDS", "0", "backfill_page_pause_seconds", 0.0),
            ("BACKFILL_PAGE_PAUSE_SECONDS", "2.5", "backfill_page_pause_seconds", 2.5),
            (
                "BACKFILL_CHECK_INTERVAL_SECONDS",
                "300",
                "backfill_check_interval_seconds",
                300.0,
            ),
        ],
    )
    def test_a_valid_override_is_read_from_the_environment(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        key: str,
        value: str,
        attribute: str,
        expected: float,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("DISCORD_TOKEN", "valid-token")
        monkeypatch.setenv(key, value)

        assert getattr(load_settings(), attribute) == expected


class TestIsLlmConfigured:
    def test_false_when_neither_key_nor_model_set(self) -> None:
        settings = _settings(discord_token="valid-token")
        assert settings.is_llm_configured(ModelComponent.SYNTHESIS) is False

    def test_false_when_only_api_key_set(self) -> None:
        settings = _settings(discord_token="valid-token", llm_api_key="sk-fake")
        assert settings.is_llm_configured(ModelComponent.SYNTHESIS) is False

    def test_false_when_only_synthesis_model_set(self) -> None:
        settings = _settings(discord_token="valid-token", synthesis_model="openrouter/foo/bar")
        assert settings.is_llm_configured(ModelComponent.SYNTHESIS) is False

    def test_true_when_both_are_set(self) -> None:
        settings = _settings(
            discord_token="valid-token", llm_api_key="sk-fake", synthesis_model="openrouter/foo/bar"
        )
        assert settings.is_llm_configured(ModelComponent.SYNTHESIS) is True

    def test_false_when_api_key_is_blank_string(self) -> None:
        settings = _settings(
            discord_token="valid-token", llm_api_key="", synthesis_model="openrouter/foo/bar"
        )
        assert settings.is_llm_configured(ModelComponent.SYNTHESIS) is False

    def test_proactive_is_configured_off_synthesis_model_alone(self) -> None:
        # PROACTIVE_MODEL falls back to the synthesis model, so a deployment
        # that set only SYNTHESIS_MODEL has a configured proactive trigger too.
        settings = _settings(
            discord_token="valid-token", llm_api_key="sk-fake", synthesis_model="openrouter/foo/bar"
        )
        assert settings.is_llm_configured(ModelComponent.PROACTIVE) is True

    def test_proactive_needs_the_api_key_like_synthesis_does(self) -> None:
        settings = _settings(discord_token="valid-token", proactive_model="openrouter/foo/bar")
        assert settings.is_llm_configured(ModelComponent.PROACTIVE) is False


class TestResolveModel:
    """The one seam every LLM-calling component resolves its model through."""

    def test_synthesis_resolves_to_the_synthesis_model(self) -> None:
        settings = _settings(discord_token="valid-token", synthesis_model="a/b")
        assert settings.resolve_model(ModelComponent.SYNTHESIS) == "a/b"

    def test_proactive_uses_its_own_model_when_set(self) -> None:
        settings = _settings(
            discord_token="valid-token", synthesis_model="a/b", proactive_model="c/d"
        )
        assert settings.resolve_model(ModelComponent.PROACTIVE) == "c/d"

    def test_proactive_falls_back_to_the_synthesis_model_when_unset(self) -> None:
        # "Not assumed to differ from SYNTHESIS_MODEL by default" (CLAUDE.md):
        # a single configured model powers both triggers.
        settings = _settings(discord_token="valid-token", synthesis_model="a/b")
        assert settings.proactive_model is None
        assert settings.resolve_model(ModelComponent.PROACTIVE) == "a/b"

    def test_proactive_model_env_override_is_read(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("DISCORD_TOKEN", "valid-token")
        monkeypatch.setenv("PROACTIVE_MODEL", "openrouter/some/model")
        assert load_settings().proactive_model == "openrouter/some/model"

    def test_extraction_uses_its_own_model_when_set(self) -> None:
        settings = _settings(
            discord_token="valid-token", synthesis_model="a/b", extraction_model="e/f"
        )
        assert settings.resolve_model(ModelComponent.EXTRACTION) == "e/f"

    def test_extraction_falls_back_to_the_synthesis_model_when_unset(self) -> None:
        settings = _settings(discord_token="valid-token", synthesis_model="a/b")
        assert settings.extraction_model is None
        assert settings.resolve_model(ModelComponent.EXTRACTION) == "a/b"

    def test_extraction_model_env_override_is_read(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("DISCORD_TOKEN", "valid-token")
        monkeypatch.setenv("EXTRACTION_MODEL", "openrouter/some/extractor")
        assert load_settings().extraction_model == "openrouter/some/extractor"

    def test_extraction_is_configured_off_synthesis_model_alone(self) -> None:
        settings = _settings(
            discord_token="valid-token",
            llm_api_key="sk-fake",
            synthesis_model="openrouter/foo/bar",
        )
        assert settings.is_llm_configured(ModelComponent.EXTRACTION) is True

    def test_extraction_needs_the_api_key_like_the_others(self) -> None:
        settings = _settings(discord_token="valid-token", extraction_model="openrouter/foo/bar")
        assert settings.is_llm_configured(ModelComponent.EXTRACTION) is False

    def test_supersession_uses_its_own_model_when_set(self) -> None:
        settings = _settings(
            discord_token="valid-token", synthesis_model="a/b", supersession_model="s/j"
        )
        assert settings.resolve_model(ModelComponent.SUPERSESSION) == "s/j"

    def test_supersession_does_not_inherit_the_extraction_model(self) -> None:
        # Two separate call sites with two separate bake-off answers behind
        # them: EXTRACTION_MODEL carries Phase 2's result as an admitted
        # assumption, while SUPERSESSION_MODEL was measured for its own task.
        # Chaining one to the other would re-point a measured choice whenever
        # the assumed one changed.
        settings = _settings(
            discord_token="valid-token", synthesis_model="a/b", extraction_model="e/f"
        )
        assert settings.resolve_model(ModelComponent.SUPERSESSION) == "a/b"

    def test_supersession_falls_back_to_the_synthesis_model_when_unset(self) -> None:
        settings = _settings(discord_token="valid-token", synthesis_model="a/b")
        assert settings.supersession_model is None
        assert settings.resolve_model(ModelComponent.SUPERSESSION) == "a/b"

    def test_supersession_model_env_override_is_read(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("DISCORD_TOKEN", "valid-token")
        monkeypatch.setenv("SUPERSESSION_MODEL", "openrouter/some/judge")
        assert load_settings().supersession_model == "openrouter/some/judge"

    def test_supersession_needs_the_api_key_like_the_others(self) -> None:
        settings = _settings(discord_token="valid-token", supersession_model="openrouter/foo/bar")
        assert settings.is_llm_configured(ModelComponent.SUPERSESSION) is False

    def test_every_component_is_resolvable(self) -> None:
        # resolve_model's match statement has no default arm, so a member added
        # to ModelComponent without one silently returns None instead of
        # failing -- and a component whose model resolves to None never runs.
        # VARIANT_AUDIT, GROUNDING_CHECK, ANSWER_V2_CHECK and EXTRACTION_VERIFY
        # are excluded on purpose: they are the deliberate exceptions to "falls
        # back to synthesis_model", each covered on its own
        # (TestVariantModelResolution, TestGroundingCheckModelResolution,
        # tests/test_answer_settings.py, tests/test_background_settings.py). All
        # four exist to check another model's output, so a fallback would
        # silently collapse the check onto the model it is supposed to be
        # independent of.
        no_fallback = {
            ModelComponent.VARIANT_AUDIT,
            ModelComponent.GROUNDING_CHECK,
            ModelComponent.ANSWER_V2_CHECK,
            ModelComponent.EXTRACTION_VERIFY,
        }
        settings = _settings(discord_token="valid-token", synthesis_model="a/b")
        for component in ModelComponent:
            if component in no_fallback:
                continue
            assert settings.resolve_model(component) == "a/b"

    def test_all_unset_resolves_to_none_for_every_component(self) -> None:
        settings = _settings(discord_token="valid-token")
        for component in ModelComponent:
            assert settings.resolve_model(component) is None


class TestVariantModelResolution:
    """VARIANT falls back to synthesis like every other component; VARIANT_AUDIT never does."""

    def test_variant_uses_its_own_model_when_set(self) -> None:
        settings = _settings(
            discord_token="valid-token", synthesis_model="a/b", variant_model="v/g"
        )
        assert settings.resolve_model(ModelComponent.VARIANT) == "v/g"

    def test_variant_falls_back_to_the_synthesis_model_when_unset(self) -> None:
        settings = _settings(discord_token="valid-token", synthesis_model="a/b")
        assert settings.variant_model is None
        assert settings.resolve_model(ModelComponent.VARIANT) == "a/b"

    def test_variant_model_env_override_is_read(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("DISCORD_TOKEN", "valid-token")
        monkeypatch.setenv("VARIANT_MODEL", "openrouter/some/generator")
        assert load_settings().variant_model == "openrouter/some/generator"

    def test_variant_audit_never_falls_back_to_synthesis(self) -> None:
        # The one field in this file that deliberately breaks the
        # "falls back to synthesis_model" convention: falling back would let
        # an unconfigured deployment silently audit the generator with a
        # model from the same family, defeating the independence the whole
        # check exists for.
        settings = _settings(
            discord_token="valid-token", synthesis_model="a/b", variant_model="a/b"
        )
        assert settings.variant_audit_model is None
        assert settings.resolve_model(ModelComponent.VARIANT_AUDIT) is None

    def test_variant_audit_uses_its_own_model_when_set(self) -> None:
        settings = _settings(
            discord_token="valid-token",
            synthesis_model="a/b",
            variant_audit_model="different/vendor",
        )
        assert settings.resolve_model(ModelComponent.VARIANT_AUDIT) == "different/vendor"

    def test_variant_audit_model_env_override_is_read(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("DISCORD_TOKEN", "valid-token")
        monkeypatch.setenv("VARIANT_AUDIT_MODEL", "openrouter/some/auditor")
        assert load_settings().variant_audit_model == "openrouter/some/auditor"

    def test_variant_is_configured_off_synthesis_model_alone(self) -> None:
        settings = _settings(
            discord_token="valid-token",
            llm_api_key="sk-fake",
            synthesis_model="openrouter/foo/bar",
        )
        assert settings.is_llm_configured(ModelComponent.VARIANT) is True

    def test_variant_audit_is_not_configured_off_synthesis_model_alone(self) -> None:
        # The behavioural consequence of the no-fallback rule above: setting
        # only SYNTHESIS_MODEL configures every other component but leaves the
        # independent audit off, so no variant can ever be stored until an
        # operator explicitly picks a different-vendor auditor.
        settings = _settings(
            discord_token="valid-token",
            llm_api_key="sk-fake",
            synthesis_model="openrouter/foo/bar",
        )
        assert settings.is_llm_configured(ModelComponent.VARIANT_AUDIT) is False

    def test_variant_audit_needs_the_api_key_like_the_others(self) -> None:
        settings = _settings(discord_token="valid-token", variant_audit_model="openrouter/foo/bar")
        assert settings.is_llm_configured(ModelComponent.VARIANT_AUDIT) is False

    def test_variant_count_default(self) -> None:
        settings = _settings(discord_token="valid-token")
        assert settings.variant_count == 6

    def test_variant_daily_cap_default(self) -> None:
        settings = _settings(discord_token="valid-token")
        assert settings.variant_daily_cap == 200

    def test_variant_count_env_override_is_read(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("DISCORD_TOKEN", "valid-token")
        monkeypatch.setenv("VARIANT_COUNT", "3")
        assert load_settings().variant_count == 3

    def test_variant_count_rejects_zero(self) -> None:
        with pytest.raises(Exception):  # noqa: B017
            _settings(discord_token="valid-token", variant_count="0")

    def test_variant_daily_cap_rejects_negative(self) -> None:
        with pytest.raises(Exception):  # noqa: B017
            _settings(discord_token="valid-token", variant_daily_cap="-1")


class TestGroundingCheckModelResolution:
    """The second field that deliberately never falls back to synthesis_model."""

    def test_grounding_check_never_falls_back_to_synthesis(self) -> None:
        # The independence the check exists for is a config property first. If
        # this fell back, a deployment that set only SYNTHESIS_MODEL would have
        # the synthesis model checking its own answer and reporting "verified"
        # -- worse than no check, because it looks like one.
        settings = _settings(discord_token="valid-token", synthesis_model="a/b")
        assert settings.grounding_check_model is None
        assert settings.resolve_model(ModelComponent.GROUNDING_CHECK) is None

    def test_grounding_check_uses_its_own_model_when_set(self) -> None:
        settings = _settings(
            discord_token="valid-token",
            synthesis_model="a/b",
            grounding_check_model="different/vendor",
        )
        assert settings.resolve_model(ModelComponent.GROUNDING_CHECK) == "different/vendor"

    def test_grounding_check_model_env_override_is_read(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("DISCORD_TOKEN", "valid-token")
        monkeypatch.setenv("GROUNDING_CHECK_MODEL", "openrouter/some/checker")
        assert load_settings().grounding_check_model == "openrouter/some/checker"

    def test_grounding_check_is_not_configured_off_synthesis_model_alone(self) -> None:
        settings = _settings(
            discord_token="valid-token",
            llm_api_key="sk-fake",
            synthesis_model="openrouter/foo/bar",
        )
        assert settings.is_llm_configured(ModelComponent.GROUNDING_CHECK) is False

    def test_grounding_check_needs_the_api_key_like_the_others(self) -> None:
        settings = _settings(
            discord_token="valid-token", grounding_check_model="openrouter/foo/bar"
        )
        assert settings.is_llm_configured(ModelComponent.GROUNDING_CHECK) is False

    @pytest.mark.reads_dotenv_file
    def test_an_existing_dotenv_without_the_key_still_loads(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # The deployment-safety half of the no-fallback decision: pydantic-settings
        # runs with extra="forbid", so a NEW required key would be one thing --
        # but the risk here is the reverse, an existing .env that predates this
        # field. It must still start, with the check simply not running.
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".env").write_text(
            "DISCORD_TOKEN=from-dotenv\nSYNTHESIS_MODEL=openrouter/foo/bar\n", encoding="utf-8"
        )
        settings = load_settings()
        assert settings.grounding_check_model is None
        assert settings.resolve_model(ModelComponent.SYNTHESIS) == "openrouter/foo/bar"


class TestLoadSettings:
    """Integration-level tests for the production entry point, load_settings()."""

    def test_missing_token_raises_configuration_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)  # no .env file here
        with pytest.raises(ConfigurationError, match="DISCORD_TOKEN"):
            load_settings()

    def test_configuration_error_mentions_env_example(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ConfigurationError, match=r"\.env\.example"):
            load_settings()

    def test_whitespace_only_env_var_raises_configuration_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("DISCORD_TOKEN", "   ")
        with pytest.raises(ConfigurationError, match="DISCORD_TOKEN"):
            load_settings()

    def test_succeeds_with_real_env_var_and_no_dotenv_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("DISCORD_TOKEN", "real-token-value")
        settings = load_settings()
        assert settings.discord_token.get_secret_value() == "real-token-value"

    @pytest.mark.reads_dotenv_file
    def test_reads_token_from_dotenv_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".env").write_text("DISCORD_TOKEN=from-dotenv-file\n", encoding="utf-8")
        settings = load_settings()
        assert settings.discord_token.get_secret_value() == "from-dotenv-file"

    @pytest.mark.reads_dotenv_file
    def test_real_env_var_takes_precedence_over_dotenv_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".env").write_text("DISCORD_TOKEN=from-file\n", encoding="utf-8")
        monkeypatch.setenv("DISCORD_TOKEN", "from-real-env")
        settings = load_settings()
        assert settings.discord_token.get_secret_value() == "from-real-env"


class TestBlankOptionalStringsMeanUnset:
    """One validator owns every optional string a blank `.env` line must leave unset."""

    @pytest.mark.parametrize(
        ("env_key", "field"),
        [
            ("INTERNAL_API_SECRET", "internal_api_secret"),
            ("BILLING_DASHBOARD_URL", "billing_dashboard_url"),
            ("DATABASE_ENCRYPTION_KEY", "database_encryption_key"),
            ("PRIVACY_POLICY_URL", "privacy_policy_url"),
            ("PRIVACY_CONTACT", "privacy_contact"),
        ],
    )
    @pytest.mark.parametrize("blank", ["", "   ", "\t \n"])
    def test_a_blank_environment_value_reads_as_unset(
        self, monkeypatch: pytest.MonkeyPatch, env_key: str, field: str, blank: str
    ) -> None:
        monkeypatch.setenv(env_key, blank)
        assert getattr(_settings(discord_token="abc123"), field) is None


def test_database_cutover_requires_an_explicit_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DISCORD_TOKEN", "synthetic")
    Path("data").mkdir()
    assert load_settings().database_path == "data/lyvure.db"
    previous = Path("data/aura.db")
    previous.touch()
    # Copying the fresh template over an existing installation must not
    # create a second, empty database beside the old one.
    monkeypatch.setenv("DATABASE_PATH", "data/lyvure.db")
    with pytest.raises(ConfigurationError, match="DATABASE_PATH"):
        load_settings()
    monkeypatch.delenv("DATABASE_PATH")
    for _ in range(2):
        with pytest.raises(ConfigurationError, match="DATABASE_PATH"):
            load_settings()
        Path("data/lyvure.db").touch()
    for name in (str(previous), "data/lyvure.db"):
        monkeypatch.setenv("DATABASE_PATH", name)
        assert load_settings().database_path == name
