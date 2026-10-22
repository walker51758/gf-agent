"""Which intuition a node is read under, decided once for every reader.

Two artefacts answer this question about the same node -- the run report and the
card the viewer serves -- and they used to answer it with two different rules.
The report asked whether the leaf's intuition *differs* from its branch root's;
the card asked whether the leaf had one at all.  The proposer hands the branch's
own intuition down to every child it opens, so on a real run the same leaf came
out as ``branch`` in ``report.json`` and as ``node`` in ``/api/tree``.

The rule, stated once:

* the leaf carries an intuition **and** it differs from its branch root's ->
  ``node``: the leaf argues from something the branch did not say;
* the leaf carries a copy of the branch's own intuition -> ``branch``: a copy is
  not an intuition of its own, and reporting it as one puts the same answer in
  the column for every leaf in the run;
* the leaf carries nothing -> ``branch``: it is read under the premise of the
  branch it descends from, which may itself be empty.

Identity is compared on ``intuition_id`` and ``title``, the two fields both
readers print.  A leaf that copied the title but minted a new id counts as its
own, because it says it is.
"""

from __future__ import annotations

from typing import Any, Mapping

NODE_SOURCE = "node"
BRANCH_SOURCE = "branch"


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def intuition_source(node_intuition: Any, branch_intuition: Any) -> tuple[dict[str, Any], str]:
    """The intuition this node is read under, and where that reading comes from."""

    own = _mapping(node_intuition)
    branch = _mapping(branch_intuition)
    carries_one = bool(own.get("intuition_id") or own.get("title"))
    same_as_branch = own.get("intuition_id") == branch.get("intuition_id") and own.get("title") == branch.get(
        "title"
    )
    if carries_one and not same_as_branch:
        return own, NODE_SOURCE
    return branch, BRANCH_SOURCE


__all__ = ["BRANCH_SOURCE", "NODE_SOURCE", "intuition_source"]
