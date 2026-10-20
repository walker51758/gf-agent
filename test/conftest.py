"""Test-suite environment.

LiteLLM fetches its model cost map from GitHub on first use and retries with
backoff when the network is unreachable.  On this machine that is 134 s per
process, paid by every test that constructs a run or an agent, and it turns a
suite that should take minutes into one that does not finish inside an hour.
The fetch already falls back to the copy bundled with the package, so pointing
LiteLLM at that copy changes no behaviour and removes the dependency on GitHub
being reachable from a unit test.

``setdefault`` leaves an explicit value in the environment alone.
"""

import os

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
