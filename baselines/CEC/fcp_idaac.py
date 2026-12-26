"""Single-layout FCP with an IDAAC ego and frozen original FCP population policies."""
import pickle
from baselines.CEC.idaac_checkpoint import BestCheckpoint, RollingCheckpoint
from baselines.CEC.idaac_gsnr import log_gsnr
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
import hydra
from omegaconf import OmegaConf

from jaxmarl.wrappers.baselines import LogWrapper

import wandb
from baselines.CEC.idaac_network import ActorCriticRNN as IDAACEgo
from jax_tqdm import scan_tqdm
from pathlib import Path

from baselines.CEC.fcp_general import (
    ActorCriticRNN, ScannedRNN, Transition, batchify, initialize_environment, unbatchify,
)

def make_train(config, update_step=0, checkpoint=None):
    start = checkpoint.start if checkpoint else 0
    best_checkpoint = BestCheckpoint(config, start)
    env = initialize_environment(config)
    
    config["NUM_ACTORS"] = env.num_agents * config["NUM_ENVS"]
    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    resume_update_step = update_step * (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])
    config["MAX_TRAIN_UPDATES"] = (
        config["MAX_TRAIN_STEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    config["MINIBATCH_SIZE"] = (
        config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    )
    config["CLIP_EPS"] = (
        config["CLIP_EPS"] / env.num_agents
        if config["SCALE_CLIP_EPS"]
        else config["CLIP_EPS"]
    )
    config["obs_dim"] = env.observation_space(env.agents[0]).shape
    env = LogWrapper(env, env_params={'random_reset_fn': config['ENV_KWARGS']['random_reset_fn']})

    def linear_schedule(count):
        frac = (
            1.0
            - ((count + resume_update_step) // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]))
            / config["MAX_TRAIN_UPDATES"]
        )
        frac = jnp.maximum(1e-9, frac)
        return config["LR"] * frac

    def train(rng, frozen_param_stack, model_params=None, update_step=0, num_stacked_params=1, resume=None):
        # INIT NETWORK
        partner = ActorCriticRNN(env.action_space(env.agents[0]).n, config=config)
        initialize_carry = IDAACEgo.initialize_carry
        network = IDAACEgo(env.action_space(env.agents[0]).n, config=config)
        rng, _rng = jax.random.split(rng)
        # get flattened obs dim
        flattened_obs_dim = 1
        for dim in env.observation_space(env.agents[0]).shape:
            flattened_obs_dim *= dim
        init_x = (
            jnp.zeros(
                (1, config["NUM_ENVS"], flattened_obs_dim)
            ),
            jnp.zeros((1, config["NUM_ENVS"])),
            jnp.zeros((1, config["NUM_ENVS"], 2, 2)).astype(jnp.int32)
        )
        init_hstate = initialize_carry(config["NUM_ENVS"], config["GRU_HIDDEN_DIM"])
        network_params = network.init(_rng, init_hstate, init_x)
        if model_params is not None:
            network_params = model_params
        if config["ANNEAL_LR"]:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=linear_schedule, eps=1e-5),
            )
        else:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(config["LR"], eps=1e-5),
            )
        def parameter_group(path, _):
            names = [getattr(key, "key", "") for key in path]
            if any("order_classifier" in name for name in names):
                return "classifier"
            if any("critic" in name for name in names):
                return "critic"
            return "actor"

        labels = jax.tree_util.tree_map_with_path(parameter_group, network_params)
        tx = optax.multi_transform({name: tx for name in ("actor", "critic", "classifier")}, labels)
        train_state = TrainState.create(
            apply_fn=network.apply,
            params=network_params,
            tx=tx,
        )

        # INIT ENV
        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config["NUM_ENVS"])
        obsv, env_state = jax.vmap(env.reset, in_axes=(0,))(reset_rng)
        init_hstate = initialize_carry(config["NUM_ACTORS"], config["GRU_HIDDEN_DIM"])

        # TRAIN LOOP
        @scan_tqdm(int(config["NUM_UPDATES"]) - start)
        def _update_step(update_runner_state, unused, frozen_param_stack=frozen_param_stack, num_stacked_params=num_stacked_params):
            # COLLECT TRAJECTORIES
            runner_state, update_steps, best = update_runner_state

            def _env_step(runner_state, unused):
                train_state, env_state, last_obs, last_done, hstate, rng, frozen_param, other_hstate, frozen_is_agent_1 = runner_state

                # SELECT ACTION
                rng, _rng = jax.random.split(rng)
                obs_batch = batchify(last_obs, env.agents, config["NUM_ACTORS"])
                agent_positions = {'agent_0': env_state.env_state.agent_pos, 'agent_1': env_state.env_state.agent_pos}  
                agent_positions = batchify(agent_positions, env.agents, config["NUM_ACTORS"])
                ac_in = (
                    obs_batch[np.newaxis, :],
                    last_done[np.newaxis, :],
                    agent_positions[np.newaxis, :],
                )
                hstate, pi, value = network.apply(train_state.params, hstate, ac_in)
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)
                env_act = unbatchify(
                    action, env.agents, config["NUM_ENVS"], env.num_agents
                )

                # Get other agent actions
                other_hstate, other_pi, other_value = partner.apply(frozen_param, other_hstate, ac_in)
                other_action = other_pi.sample(seed=_rng)
                other_log_prob = other_pi.log_prob(other_action)
                other_env_act = unbatchify(
                    other_action, env.agents, config["NUM_ENVS"], env.num_agents
                )
                other_env_act = {k: v.squeeze() for k, v in other_env_act.items()}
                env_act = {k: v.squeeze() for k, v in env_act.items()}
                env_act['agent_0'] = jnp.where(frozen_is_agent_1, env_act['agent_0'], other_env_act['agent_0'])
                env_act['agent_1'] = jnp.where(frozen_is_agent_1, other_env_act['agent_1'], env_act['agent_1'])

                # STEP ENV
                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, config["NUM_ENVS"])
                obsv, env_state, reward, done, info = jax.vmap(
                    env.step, in_axes=(0, 0, 0)
                )(rng_step, env_state, env_act)
                
                # remove shaped rewards
                del info['shaped_reward']

                info = jax.tree_map(lambda x: x.reshape((config["NUM_ACTORS"])), info)
                done_batch = batchify(done, env.agents, config["NUM_ACTORS"]).squeeze()
                transition = Transition(
                    jnp.tile(done["__all__"], env.num_agents),
                    last_done,
                    action.squeeze(),
                    value.squeeze(),
                    batchify(reward, env.agents, config["NUM_ACTORS"]).squeeze(),
                    log_prob.squeeze(),
                    obs_batch,
                    info,
                    agent_positions
                )
                runner_state = (train_state, env_state, obsv, done_batch, hstate, rng, frozen_param, other_hstate, frozen_is_agent_1)
                return runner_state, transition

            initial_hstate = runner_state[-2]
            init_other_hstate = ScannedRNN.initialize_carry(config["NUM_ACTORS"], config["GRU_HIDDEN_DIM"])

            train_state, env_state, last_obs, last_done, hstate, rng = runner_state
            # sample param from 3 * 6 possible params
            seed = jax.random.randint(rng, (1,), minval=0, maxval=num_stacked_params)[0]
            frozen_param = jax.tree_map(lambda x: x[seed], frozen_param_stack)
            rng, _rng = jax.random.split(rng)
            frozen_is_agent_1 = jax.random.bernoulli(_rng, 0.5)

            rollout_runner_state = train_state, env_state, last_obs, last_done, hstate, rng, frozen_param, init_other_hstate, frozen_is_agent_1
            rollout_runner_state, traj_batch = jax.lax.scan(
                _env_step, rollout_runner_state, None, config["NUM_STEPS"]
            )
            train_state, env_state, last_obs, last_done, hstate, rng, frozen_param, init_other_hstate, frozen_is_agent_1 = rollout_runner_state
            runner_state = train_state, env_state, last_obs, last_done, hstate, rng

            # Restrict IDAAC auxiliary objectives to the seat controlled by the ego.
            agent_0_is_trained = frozen_is_agent_1.astype(jnp.float32)
            agent_1_is_trained = 1.0 - agent_0_is_trained
            actor_mask = jnp.concatenate([
                jnp.full((config["NUM_ENVS"],), agent_0_is_trained),
                jnp.full((config["NUM_ENVS"],), agent_1_is_trained),
            ])
            actor_mask = jnp.broadcast_to(actor_mask[None, :], (config["NUM_STEPS"], config["NUM_ACTORS"]))

            # CALCULATE ADVANTAGE
            train_state, env_state, last_obs, last_done, hstate, rng = runner_state
            last_obs_batch = batchify(last_obs, env.agents, config["NUM_ACTORS"])
            agent_positions = {'agent_0': env_state.env_state.agent_pos, 'agent_1': env_state.env_state.agent_pos}
            agent_positions = batchify(agent_positions, env.agents, config["NUM_ACTORS"])
            ac_in = (
                last_obs_batch[np.newaxis, :],
                last_done[np.newaxis, :],
                agent_positions[np.newaxis, :],
            )
            _, _, last_val = network.apply(train_state.params, hstate, ac_in)
            last_val = last_val.squeeze()

            def _calculate_gae(traj_batch, last_val):
                def _get_advantages(gae_and_next_value, transition):
                    gae, next_value = gae_and_next_value
                    done, value, reward = (
                        transition.global_done,
                        transition.value,
                        transition.reward,
                    )
                    delta = reward + config["GAMMA"] * next_value * (1 - done) - value
                    gae = (
                        delta
                        + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae
                    )
                    return (gae, value), gae

                _, advantages = jax.lax.scan(
                    _get_advantages,
                    (jnp.zeros_like(last_val), last_val),
                    traj_batch,
                    reverse=True,
                    unroll=16,
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = _calculate_gae(traj_batch, last_val)

            # UPDATE NETWORK
            def _update_epoch(update_state, epoch):
                def _update_minbatch(train_state, batch_info):
                    init_hstate, traj_batch, advantages, targets, actor_mask = batch_info

                    def _loss_fn(params, init_hstate, traj_batch, gae, targets, actor_mask):
                        # RERUN NETWORK
                        inputs = (traj_batch.obs, traj_batch.done, traj_batch.agent_positions)
                        hidden = jax.tree_map(lambda h: h.squeeze(0), init_hstate)
                        swap = jax.random.bernoulli(jax.random.fold_in(rng, train_state.step), shape=traj_batch.done.shape)
                        actor_params = jax.tree_map(
                            lambda w, group: jax.lax.stop_gradient(w) if group == "classifier" else w,
                            params, labels)
                        _, pi, value, adv_pred, logits = network.apply(
                            actor_params, hidden, inputs, return_auxiliary=True, order_swap=swap
                        )
                        log_prob = pi.log_prob(traj_batch.action)
                        mask_sum = jnp.maximum(actor_mask.sum(), 1.0)

                        # CALCULATE VALUE LOSS
                        value_pred_clipped = traj_batch.value + (
                            value - traj_batch.value
                        ).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                        value_losses = jnp.square(value - targets)
                        value_losses_clipped = jnp.square(value_pred_clipped - targets)
                        value_loss = 0.5 * jnp.maximum(
                            value_losses, value_losses_clipped
                        ).mean()

                        # CALCULATE ACTOR LOSS
                        logratio = log_prob - traj_batch.log_prob
                        ratio = jnp.exp(logratio)
                        gae = (gae - gae.mean()) / (gae.std() + 1e-8)
                        loss_actor1 = ratio * gae
                        loss_actor2 = (
                            jnp.clip(
                                ratio,
                                1.0 - config["CLIP_EPS"],
                                1.0 + config["CLIP_EPS"],
                            )
                            * gae
                        )
                        loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
                        loss_actor = loss_actor.mean()
                        entropy = pi.entropy().mean()

                        # debug
                        approx_kl = ((ratio - 1) - logratio).mean()
                        clip_frac = jnp.mean(jnp.abs(ratio - 1) > config["CLIP_EPS"])

                        total_loss = (
                            loss_actor
                            + config["VF_COEF"] * value_loss
                            - config["ENT_COEF"] * entropy
                        )
                        predicted = jnp.take_along_axis(adv_pred, traj_batch.action[..., None], axis=-1)[..., 0]
                        adv_loss = (actor_mask * jnp.square(predicted - gae)).sum() / (2 * mask_sum)
                        pair_mask = actor_mask[:-1] * (~traj_batch.done[1:])
                        def order_loss(scores, labels):
                            errors = optax.sigmoid_binary_cross_entropy(scores[:-1], labels[:-1])
                            return (pair_mask * errors).sum() / jnp.maximum(pair_mask.sum(), 1)
                        *_, classifier = network.apply(params, hidden, inputs, True, swap, True)
                        total_loss += (config["DAAC_ADV_COEF"] * adv_loss
                                       + config["IDAAC_ORDER_COEF"] * order_loss(logits, jnp.full_like(logits, 0.5))
                                       + order_loss(classifier, swap.astype(logits.dtype)))
                        return total_loss, (value_loss, loss_actor, entropy, ratio, approx_kl, clip_frac)

                    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                    total_loss, grads = grad_fn(
                        train_state.params, init_hstate, traj_batch, advantages, targets, actor_mask
                    )
                    train_state = train_state.apply_gradients(grads=grads)
                    return train_state, total_loss

                (
                    train_state,
                    init_hstate,
                    traj_batch,
                    advantages,
                    targets,
                    actor_mask,
                    rng,
                ) = update_state
                rng, _rng = jax.random.split(rng)

                init_hstate = jax.tree_map(lambda x: jnp.reshape(x, (1, config["NUM_ACTORS"], -1)), init_hstate)
                batch = (
                    init_hstate,
                    traj_batch,
                    advantages.squeeze(),
                    targets.squeeze(),
                    actor_mask,
                )
                permutation = jax.random.permutation(_rng, config["NUM_ACTORS"])

                shuffled_batch = jax.tree_util.tree_map(
                    lambda x: jnp.take(x, permutation, axis=1), batch
                )

                minibatches = jax.tree_util.tree_map(
                    lambda x: jnp.swapaxes(
                        jnp.reshape(
                            x,
                            [x.shape[0], config["NUM_MINIBATCHES"], -1]
                            + list(x.shape[2:]),
                        ),
                        1,
                        0,
                    ),
                    shuffled_batch,
                )

                log_gsnr(config, update_steps + 1, epoch, network, train_state.params, minibatches)
                train_state, total_loss = jax.lax.scan(
                    _update_minbatch, train_state, minibatches
                )
                update_state = (
                    train_state,
                    jax.tree_map(lambda x: x.squeeze(), init_hstate),
                    traj_batch,
                    advantages,
                    targets,
                    actor_mask,
                    rng,
                )
                return update_state, total_loss

            update_state = (
                train_state,
                initial_hstate,
                traj_batch,
                advantages,
                targets,
                actor_mask,
                rng,
            )
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, jnp.arange(config["UPDATE_EPOCHS"]), config["UPDATE_EPOCHS"]
            )
            train_state = update_state[0]
            metric = traj_batch.info
            metric = jax.tree_map(
                lambda x: x.reshape(
                    (config["NUM_STEPS"], config["NUM_ENVS"], env.num_agents)
                ),
                traj_batch.info,
            )
            ratio_0 = loss_info[1][3].at[0,0].get().mean()
            loss_info = jax.tree_map(lambda x: x.mean(), loss_info)
            metric["loss"] = {
                "total_loss": loss_info[0],
                "value_loss": loss_info[1][0],
                "actor_loss": loss_info[1][1],
                "entropy": loss_info[1][2],
                "ratio": loss_info[1][3],
                "ratio_0": ratio_0,
                "approx_kl": loss_info[1][4],
                "clip_frac": loss_info[1][5],
            }
            rng = update_state[-1]

            def callback(metric):
                wandb.log(
                    {
                        # the metrics have an agent dimension, but this is identical
                        # for all agents so index into the 0th item of that dimension.
                        "returns": metric["returns"],
                        "env_step": metric["update_steps"]
                        * config["NUM_ENVS"]
                        * config["NUM_STEPS"],
                        **metric["loss"],
                    }
                )
            completed = metric["returned_episode"][:, :, 0]
            returns = metric["returned_episode_returns"][:, :, 0]
            best, score = best_checkpoint.update(
                best, train_state.params, update_steps, returns, completed
            )
            if config["WANDB_MODE"] != "disabled":
                jax.debug.callback(callback, {
                    "returns": score,
                    "update_steps": update_steps,
                    "loss": metric["loss"],
                })
            update_steps = update_steps + 1
            runner_state = (train_state, env_state, last_obs, last_done, hstate, rng)
            if checkpoint is not None:
                checkpoint.maybe_save(update_steps, runner_state)
            return (runner_state, update_steps, best), None

        rng, _rng = jax.random.split(rng)
        runner_state = (
            train_state,
            env_state,
            obsv,
            jnp.zeros((config["NUM_ACTORS"]), dtype=bool),
            init_hstate,
            _rng,
        )
        if resume is not None:
            params, opt_state, tx_step, rest = resume
            # Restored Adam counters already include the completed updates.
            train_state = train_state.replace(params=params, opt_state=opt_state, step=tx_step)
            runner_state = (train_state, *rest)
            update_step = start
        remaining = int(config["NUM_UPDATES"]) - start
        runner_state, _ = jax.lax.scan(
            _update_step, (runner_state, update_step, best_checkpoint.initial_best),
            jnp.arange(remaining), remaining
        )
        return {"runner_state": runner_state[:2]}

    return train


@hydra.main(version_base=None, config_path="repro_config", config_name="fcp_idaac")
def main(config):
    config = OmegaConf.to_container(config)
    layout = config["ENV_KWARGS"]["layout"]
    if config["ENV_KWARGS"]["random_reset"]:
        raise ValueError("Single-layout FCP requires random_reset=False")
    seed = config["SEED"]
    output = Path(config["FCP_OUTPUT_DIR"] or f"ckpts/fcp_idaac/{layout}/seed{seed}")
    output.mkdir(parents=True, exist_ok=True)
    config["filepath"] = str(output)
    pool = Path(config["FCP_filepath"]) / layout
    partners = []
    for stage in ("init", "final", "mid"):
        for partner_seed in config["FCP_POOL_SEEDS"]:
            filename = f"seed{partner_seed}_{stage}.pkl"
            directory = pool / f"seed{partner_seed}"
            path = directory / "fcp_pool" / filename
            if not path.exists():
                path = directory / filename
            with path.open("rb") as stream:
                partners.append(pickle.load(stream)["params"])
    params = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *partners)
    wandb.init(project=config["PROJECT"], mode=config["WANDB_MODE"], config=config,
               name=f"FCP_IDAAC_{layout}_{seed}")
    mid = RollingCheckpoint(config, "fcp")
    resume = mid.load(config["RESUME"])
    train = jax.jit(make_train(config, checkpoint=mid))
    result = train(jax.random.PRNGKey(seed), params, num_stacked_params=len(partners), resume=resume)
    runner, updates = result["runner_state"]
    checkpoint = output / f"seed{seed}_ckpt0_fcp_improved_updates{int(updates)}.pkl"
    temporary = checkpoint.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        pickle.dump({"params": runner[0].params, "key": runner[-1], "update_steps": int(updates)}, stream)
    temporary.replace(checkpoint)
    print(f"Saved {checkpoint}")


if __name__ == "__main__":
    main()
