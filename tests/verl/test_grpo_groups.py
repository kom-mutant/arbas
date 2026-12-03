from agentlightning.verl.grpo_groups import select_grpo_rows


def test_grpo_keeps_only_whole_groups_and_prefers_groups_with_reward_variance():
    rows, metrics = select_grpo_rows(
        ["lost", "zero", "zero", "mixed", "mixed", "dropped", "dropped"],
        ["r0", "r1", "r2", "r3", "r4", "r5", "r6"],
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        [False, False, False, False, False, True, False],
        rollout_n=2,
        minibatch_groups=2,
        max_updates=1,
    )

    assert rows == [3, 4, 1, 2]
    assert metrics["training/n_complete_groups"] == 2
    assert metrics["training/n_incomplete_groups"] == 2
    assert metrics["training/zero_variance_group_fraction"] == 0.5


def test_grpo_skips_update_when_all_rewards_are_equal():
    rows, metrics = select_grpo_rows(
        ["task", "task"],
        ["r0", "r1"],
        [1.0, 1.0],
        [False, False],
        rollout_n=2,
        minibatch_groups=1,
        max_updates=None,
    )

    assert rows == []
    assert metrics["training/n_all_solved_groups"] == 1
    assert metrics["training/zero_variance_group_fraction"] == 1.0
