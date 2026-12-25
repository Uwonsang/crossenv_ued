"""Per-state diagnostics adapted from static-grid-diagnostics paper_stiffness.py."""
import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import wandb


def _parameterwise_gsnr(
    gradient_sum, gradient_squared_sum, samplewise_count, epsilon
):
    """Mean (and mean log10) of per-parameter sample-wise GSNR."""

    # Liu et al. (ICLR 2020) define a parameter's GSNR as its squared
    # sample-wise mean gradient divided by its sample-wise gradient variance.
    # Accumulating first and second moments keeps memory linear in the number
    # of parameters instead of materializing samples x params.
    gsnr_count = jnp.maximum(samplewise_count, 1.0)
    variance_denominator = jnp.maximum(samplewise_count - 1.0, 1.0)
    gsnr_total = jnp.asarray(0.0, dtype=jnp.float32)
    gsnr_log_total = jnp.asarray(0.0, dtype=jnp.float32)
    parameter_count = jnp.asarray(0.0, dtype=jnp.float32)
    for gradient_sum_leaf, gradient_squared_sum_leaf in zip(
        jax.tree_util.tree_leaves(gradient_sum),
        jax.tree_util.tree_leaves(gradient_squared_sum),
    ):
        mean_gradient = gradient_sum_leaf / gsnr_count
        gradient_variance = jnp.maximum(
            gradient_squared_sum_leaf
            - gsnr_count * jnp.square(mean_gradient),
            0.0,
        ) / variance_denominator
        coordinate_gsnr = jnp.square(mean_gradient) / (
            gradient_variance + epsilon
        )
        gsnr_total += jnp.sum(coordinate_gsnr)
        gsnr_log_total += jnp.sum(
            jnp.log10(jnp.maximum(coordinate_gsnr, epsilon))
        )
        parameter_count += jnp.asarray(
            gradient_sum_leaf.size, dtype=jnp.float32
        )
    valid_gsnr = jnp.logical_and(
        samplewise_count > 1.0, parameter_count > 0.0
    )
    gsnr_mean = jnp.where(
        valid_gsnr,
        gsnr_total / jnp.maximum(parameter_count, 1.0),
        jnp.asarray(jnp.nan, dtype=jnp.float32),
    )
    gsnr_mean_log10 = jnp.where(
        valid_gsnr,
        gsnr_log_total / jnp.maximum(parameter_count, 1.0),
        jnp.asarray(jnp.nan, dtype=jnp.float32),
    )
    return gsnr_mean, gsnr_mean_log10


def _trunk_head_gsnr(
    loss_name,
    gradient_sum,
    gradient_squared_sum,
    samplewise_count,
    trunk_param_keys,
    epsilon,
):
    """Split parameter-wise GSNR into trunk and head root modules."""

    trunk_keys = set(trunk_param_keys)
    if not trunk_keys or not trunk_keys.issubset(gradient_sum.keys()):
        raise ValueError(
            f"{loss_name} trunk keys must be a non-empty subset of the "
            "differentiated parameter keys."
        )
    metrics = {}
    for part, keys in (
        ("trunk", [key for key in gradient_sum if key in trunk_keys]),
        ("head", [key for key in gradient_sum if key not in trunk_keys]),
    ):
        gsnr_mean, gsnr_mean_log10 = _parameterwise_gsnr(
            {key: gradient_sum[key] for key in keys},
            {key: gradient_squared_sum[key] for key in keys},
            samplewise_count,
            epsilon,
        )
        metrics[f"{loss_name}_{part}_parameterwise_gsnr_mean"] = gsnr_mean
        metrics[f"{loss_name}_{part}_parameterwise_gsnr_mean_log10"] = (
            gsnr_mean_log10
        )
    return metrics


def log_gsnr(config, step, epoch, network, params, minibatches):
    """Use the first shuffled PPO minibatch before any optimizer step."""
    interval = config.get("GSNR_INTERVAL", 0)
    if not interval:
        return
    if interval < 0:
        raise ValueError("GSNR_INTERVAL must be nonnegative")

    def write(index, metrics):
        path = Path(config["filepath"]) / "gsnr.csv"
        row = {"update": int(index), "env_step": int(index) * config["NUM_STEPS"] * config["NUM_ENVS"]}
        row.update({f"sample_gradient_gsnr/{k}": float(v) for k, v in metrics.items()})
        with path.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            if not stream.tell():
                writer.writeheader()
            writer.writerow(row)
        if config["WANDB_MODE"] != "disabled":
            wandb.log(row, commit=False)

    def measure():
        tree = jax.tree_util.tree_map
        init, batch, adv, targets, _ = tree(lambda x: x[0], minibatches)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        inputs = batch.obs, batch.done, batch.agent_positions

        # Replay the selected trajectories to get fixed pre-action LSTM carries.
        def replay(hidden, x):
            return network.apply(params, hidden, tree(lambda v: v[None], x))[0], hidden

        _, carries = jax.lax.scan(replay, tree(lambda x: x[0], init), inputs)
        n = adv.size
        chunk = 8 if n > 8 and n % 8 == 0 else 1
        samples = tree(lambda x: x.reshape((n // chunk, chunk) + x.shape[2:]),
                       (carries, inputs, batch.action, batch.log_prob, adv, targets))
        # Keep the same root modules as IDAAC diagnostics, excluding auxiliary heads.
        selected = {k: v for k, v in params["params"].items() if k.startswith(("actor_", "critic_"))}

        def objective(weights, sample):
            hidden, x, action, old_logp, advantage, target = sample
            full = {**params, "params": {**params["params"], **weights}}
            _, pi, value = network.apply(full, tree(lambda v: v[None], hidden),
                                         tree(lambda v: v[None, None], x))
            ratio = jnp.exp(pi.log_prob(action).reshape(()) - old_logp)
            eps = config["CLIP_EPS"]
            policy = -jnp.minimum(ratio * advantage, jnp.clip(ratio, 1-eps, 1+eps) * advantage)
            # Disjoint actor and critic trees give independent gradients in one pass.
            return policy - config["ENT_COEF"] * pi.entropy().reshape(()) + 0.5 * (value.reshape(()) - target)**2

        def accumulate(moments, group):
            grads = jax.vmap(jax.grad(objective), in_axes=(None, 0))(selected, group)
            sums, squares = moments
            return (tree(lambda s, g: s + g.sum(0), sums, grads),
                    tree(lambda s, g: s + (g**2).sum(0), squares, grads)), None

        zeros = tree(jnp.zeros_like, selected)
        (sums, squares), _ = jax.lax.scan(accumulate, (zeros, zeros), samples)
        metrics = {"sample_count": jnp.asarray(n)}
        for name, root in (("policy", "actor"), ("value", "critic")):
            first, second = ({k: v for k, v in m.items() if k.startswith(root + "_")}
                             for m in (sums, squares))
            mean, log = _parameterwise_gsnr(first, second, n, 1e-12)
            metrics[f"{name}_parameterwise_gsnr_mean"] = mean
            metrics[f"{name}_parameterwise_gsnr_mean_log10"] = log
            metrics.update(_trunk_head_gsnr(name, first, second, n, (root + "_trunk",), 1e-12))
        return jax.experimental.io_callback(write, None, step, metrics, ordered=True)

    jax.lax.cond((epoch == 0) & ((step == 1) | (step % interval == 0)), measure, lambda: None)
