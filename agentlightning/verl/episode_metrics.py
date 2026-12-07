"""Batch metrics from evaluator results and usage reported by rollout workers."""

from .agl_rollout_manager import CompletedRollout


def summarize_episodes(rollouts: list[CompletedRollout], episode_totals: dict[str, float]) -> dict[str, int | float]:
    """Separate test outcomes from reward shaping and account for spend on retries."""
    n_rollouts = len(rollouts)
    if not n_rollouts:
        return {}

    evaluations = [(rollout.data_id, result) for rollout in rollouts if (result := rollout.evaluation) is not None]
    tasks = {rollout.data_id for rollout in rollouts}
    solved_tasks = {task for task, result in evaluations if result["resolved"]}
    evaluated_tasks = {task for task, _ in evaluations}
    solved = sum(result["resolved"] for _, result in evaluations)
    retries = sum(rollout.retries for rollout in rollouts)
    metrics: dict[str, int | float] = {
        "quality/rollouts_evaluated": len(evaluations),
        "quality/rollouts_solved": solved,
        "quality/tasks_with_solution": len(solved_tasks),
        "quality/tasks_without_evaluation": len(tasks - evaluated_tasks),
        "quality/rollouts_without_evaluation": n_rollouts - len(evaluations),
        "quality/retry_attempts": retries,
    }
    if evaluations:
        metrics["quality/rollout_solve_rate"] = solved / len(evaluations)
        metrics["quality/task_solve_rate"] = len(solved_tasks) / len(tasks)
        test_counts = [counts for _, result in evaluations if (counts := result.get("test_counts"))]
        if test_counts:
            metrics["quality/mean_f2p_pass_fraction"] = sum(
                counts["f2p_passed"] / counts["f2p_total"] for counts in test_counts
            ) / len(test_counts)

    # Retries keep their usage in episode_totals but count as one rollout in the denominator.
    if reported_attempts := episode_totals.get("episodes"):
        metrics["efficiency/attempt_telemetry_coverage"] = reported_attempts / (n_rollouts + retries)
        for role in ("policy", "subagent"):
            for kind in ("prompt", "completion"):
                total = episode_totals.get(f"usage/{role}/{kind}_tokens", 0)
                metrics[f"efficiency/{role}/{kind}_tokens_per_rollout"] = total / n_rollouts
        metrics["efficiency/subagent/prompt_tokens_per_step"] = episode_totals.get("usage/subagent/prompt_tokens", 0)
        for source in ("actual", "estimated"):
            if f"usage/subagent/{source}_usd" in episode_totals:
                metrics[f"efficiency/subagent/{source}_usd_per_step"] = episode_totals[f"usage/subagent/{source}_usd"]
        metrics["efficiency/policy_turns_per_rollout"] = episode_totals.get("usage/policy/calls", 0) / n_rollouts
        metrics["efficiency/delegations_per_rollout"] = episode_totals.get("assignments", 0) / n_rollouts
        for phase in ("setup", "solve", "evaluation"):
            if f"episode_seconds/{phase}" in episode_totals:
                metrics[f"timing/worker_{phase}_s_per_rollout"] = (
                    episode_totals[f"episode_seconds/{phase}"] / n_rollouts
                )
    return metrics
