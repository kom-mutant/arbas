"""Choose PPO rows without breaking GRPO groups."""

from collections import defaultdict
from collections.abc import Sequence
from math import isfinite


def select_grpo_rows(
    uids: Sequence[str],
    rollout_ids: Sequence[str],
    scores: Sequence[float],
    dropped: Sequence[bool],
    *,
    rollout_n: int,
    minibatch_groups: int,
    max_updates: int | None,
) -> tuple[list[int], dict[str, int | float]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, uid in enumerate(uids):
        groups[uid].append(index)

    informative = []
    uniform = []
    failures = successes = 0
    for rows in groups.values():
        if len(rows) != rollout_n or len({rollout_ids[row] for row in rows}) != rollout_n:
            continue
        if any(dropped[row] or not isfinite(scores[row]) for row in rows):
            continue
        rewards = [scores[row] for row in rows]
        failures += max(rewards) == 0.0
        successes += min(rewards) > 0.0
        (uniform if min(rewards) == max(rewards) else informative).append(rows)

    complete = len(informative) + len(uniform)
    batches = min(
        (len(informative) + minibatch_groups - 1) // minibatch_groups,
        complete // minibatch_groups,
    )
    if max_updates is not None:
        batches = min(batches, max_updates)
    selected = (informative + uniform)[: batches * minibatch_groups]
    return [row for rows in selected for row in rows], {
        "training/n_complete_groups": complete,
        "training/n_incomplete_groups": len(groups) - complete,
        "training/zero_variance_group_fraction": len(uniform) / complete if complete else 0.0,
        "training/n_all_failed_groups": failures,
        "training/n_all_solved_groups": successes,
    }
