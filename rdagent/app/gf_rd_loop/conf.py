"""GF factor-loop configuration."""

import os

from dotenv import find_dotenv, load_dotenv
from pydantic import Field
from pydantic_settings import SettingsConfigDict

from rdagent.components.workflow.conf import BasePropSetting

GF_LLM_BACKEND = "rdagent.oai.backend.LiteLLMAPIBackend"
GF_LLM_CHAT_MODEL = "deepseek/deepseek-flash"


class GFFactorPropSetting(BasePropSetting):
    model_config = SettingsConfigDict(env_prefix="GF_FACTOR_", protected_namespaces=())

    # 1) override base settings for the GF scenario
    scen: str = "rdagent.scenarios.gf_quant.experiment.gf_factor_experiment.GFFactorScenario"
    """Scenario class for GF Factor"""

    hypothesis_gen: str = "rdagent.scenarios.gf_quant.proposal.GFFactorHypothesisGen"
    """Hypothesis generation class"""

    hypothesis2experiment: str = "rdagent.scenarios.gf_quant.proposal.GFFactorHypothesis2Experiment"
    """Hypothesis to experiment class"""

    coder: str = "rdagent.scenarios.gf_quant.developer.coder.GFFactorCoder"
    """Lightweight coder that validates the remote GF factor DSL"""

    runner: str = "rdagent.scenarios.gf_quant.developer.factor_runner.GFFactorRunner"
    """Remote SSH runner for GF factor expressions"""

    summarizer: str = "rdagent.scenarios.gf_quant.developer.feedback.GFFactorExperiment2Feedback"
    """Summarizer class (reused from Qlib)"""

    exploration_probability: float = Field(default=0.30, ge=0.0, le=1.0)
    """Chance that a non-forced round starts an independent research direction."""

    max_same_family_streak: int = Field(default=6, ge=1)
    """Force exploration after this many rounds in one fine-grained research direction."""

    stagnation_patience: int = Field(default=3, ge=1)
    """Force exploration after this many consecutive rounds fail to improve SOTA."""

    search_random_seed: int | None = None
    """Optional reproducible seed for mode selection and least-tested direction ties."""


GF_FACTOR_PROP_SETTING = GFFactorPropSetting()


def configure_gf_llm_backend() -> None:
    """
    Wire the GF LLM backend (DeepSeek through LiteLLM) into RD-Agent.

    Reads ``GFAGENT_DEEPSEEK_API_KEY`` from the environment once and exposes it
    to LiteLLM as ``DEEPSEEK_API_KEY``; sets the chat model and backend on the
    shared settings singletons. It is safe to call multiple times.

    The repository's ``.env`` is loaded here rather than left to each entry
    point: entry points that skipped ``load_dotenv()`` (the MCTS search among
    them) would otherwise find ``GFAGENT_DEEPSEEK_API_KEY`` missing and let
    LiteLLM fall through to an ambient ``DEEPSEEK_API_KEY`` belonging to
    another account.  ``load_dotenv`` never overwrites an existing environment
    variable, so an operator who exports the key explicitly still wins.

    The repository's key is assigned rather than defaulted into place.  The two
    names are not interchangeable: ``DEEPSEEK_API_KEY`` is a name other tools on
    the machine also use, so an ambient value of it is a collision rather than an
    override, and with ``setdefault`` the project's own ``.env`` would silently
    lose to whatever happened to be exported in the shell that launched the run.
    """

    from rdagent.oai.backend.litellm import LITELLM_SETTINGS
    from rdagent.oai.llm_conf import LLM_SETTINGS

    from rdagent.scenarios.gf_quant.conf import (
        FACTOR_PROPOSAL_LOGGER_TAG,
        GF_SCENARIO_SETTINGS,
    )

    # Load the repository's .env before reading the key.  ``find_dotenv`` walks
    # up from this file, so it lands on the repo root regardless of the cwd the
    # entry point was launched from.
    load_dotenv(find_dotenv(), override=False)

    api_key = os.environ.get(GF_SCENARIO_SETTINGS.deepseek_api_key_env, "")
    if not api_key:
        raise RuntimeError(
            f"{GF_SCENARIO_SETTINGS.deepseek_api_key_env} is empty after loading the "
            "repository .env. Refusing to fall back to an ambient DEEPSEEK_API_KEY."
        )
    # LiteLLM's deepseek provider reads DEEPSEEK_API_KEY from the environment.
    os.environ["DEEPSEEK_API_KEY"] = api_key
    os.environ.setdefault("DEEPSEEK_API_BASE", GF_SCENARIO_SETTINGS.llm_base_url)

    LLM_SETTINGS.backend = GF_SCENARIO_SETTINGS.llm_backend
    LITELLM_SETTINGS.chat_model = GF_SCENARIO_SETTINGS.llm_chat_model
    LITELLM_SETTINGS.chat_openai_base_url = GF_SCENARIO_SETTINGS.llm_base_url

    # Factor proposals run under their own logger tag, so the backend's
    # tag-scoped map can raise the temperature for them alone; the strategy
    # proposer keeps the global ``chat_temperature``.  Merged rather than
    # assigned so an operator-supplied map survives.
    LITELLM_SETTINGS.chat_model_map = {
        **LITELLM_SETTINGS.chat_model_map,
        FACTOR_PROPOSAL_LOGGER_TAG: {
            "model": GF_SCENARIO_SETTINGS.llm_chat_model,
            "temperature": str(GF_SCENARIO_SETTINGS.factor_proposal_temperature),
        },
    }
