"""Compare a single-layout IDAAC ego and IPPO ego against the same frozen IPPO runs."""
import argparse
import csv
from itertools import combinations
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxmarl
from omegaconf import OmegaConf

from baselines.CEC.actor_networks import ActorCriticRNN, ScannedRNN
from jaxmarl.environments.overcooked import overcooked_layouts
from baselines.CEC.idaac_network import ActorCriticRNN as IDAACEgo


def load_params(path):
    with path.open("rb") as stream:
        return pickle.load(stream)["params"]


def evaluator(config, env, idaac, episodes, partner_idaac=False):
    actions = env.action_space("agent_0").n
    ego = (IDAACEgo if idaac else ActorCriticRNN)(actions, config=config)
    partner = (IDAACEgo if partner_idaac else ActorCriticRNN)(actions, config=config)
    hidden_size = config["GRU_HIDDEN_DIM"]
    done = jnp.zeros((1, episodes), bool)

    @jax.jit
    def evaluate(ego_params, partner_params, seat, key):
        key, reset_key = jax.random.split(key)
        obs, state = jax.vmap(env.reset)(jax.random.split(reset_key, episodes))
        h = (IDAACEgo if idaac else ScannedRNN).initialize_carry(episodes, hidden_size)
        p = (IDAACEgo if partner_idaac else ScannedRNN).initialize_carry(episodes, hidden_size)

        def step(carry, _):
            obs, state, h, p, key, active = carry
            key, a, b, step_key = jax.random.split(key, 4)
            first, second = (obs[name].reshape(1, episodes, -1) for name in env.agents)
            ego_obs = jnp.where(seat == 0, first, second)
            partner_obs = jnp.where(seat == 0, second, first)
            h, pi, *_ = ego.apply(ego_params, h, (ego_obs, done, None))
            p, other_pi, *_ = partner.apply(partner_params, p, (partner_obs, done, None))
            x, y = pi.sample(seed=a)[0], other_pi.sample(seed=b)[0]
            act = {"agent_0": jnp.where(seat == 0, x, y), "agent_1": jnp.where(seat == 0, y, x)}
            obs, state, rewards, ends, _ = jax.vmap(env.step)(
                jax.random.split(step_key, episodes), state, act)
            return (obs, state, h, p, key, active & ~ends["__all__"]), active * rewards["agent_0"]

        _, rewards = jax.lax.scan(step, (obs, state, h, p, key, jnp.ones(episodes, bool)),
                                  None, length=config["ENV_KWARGS"]["max_steps"])
        return rewards.sum(axis=0).mean()

    return evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", default="cramped_room_9")
    parser.add_argument("--models", type=Path, default=Path("/mnt/nas/wonsang/crossenv_ued/models/ICRL"))
    parser.add_argument("--ego-seed", type=int, default=0)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--idaac", type=Path)
    mode.add_argument("--idaac-population", type=Path,
                      help="Root containing <layout>/seedN final checkpoints. Compare within-method XP for seeds 0,1,2.")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--partner-seeds", nargs="+", type=int, default=list(range(6)))
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--eval-seed", type=int, default=0)
    args = parser.parse_args()
    seeds = sorted(set(args.partner_seeds) - {args.ego_seed})
    if not seeds or args.episodes < 1:
        parser.error("Need a distinct partner seed and at least one episode")
    config = OmegaConf.to_container(OmegaConf.load(Path(__file__).with_name("repro_config") / "ippo_final_baseline.yaml"))
    config["IDAAC_USE_NONLINEAR_CLF"] = False
    config["layout_name"] = args.layout
    config["ENV_KWARGS"]["layout"] = overcooked_layouts[args.layout]
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])

    def ippo_path(seed):
        return args.models / "IPPO" / args.layout / f"seed{seed}" / f"seed{seed}_best.pkl"

    def final_path(root, seed):
        if root == args.idaac_population:
            return root / args.layout / f"seed{seed}" / f"seed{seed}_ckpt0_ippo_idaac_updates366210.pkl"
        return root / args.layout / f"seed{seed}" / "fcp_pool" / f"seed{seed}_final.pkl"

    if args.idaac_population:
        writer = csv.writer(sys.stdout)
        writer.writerow(["layout", "agent_0_seed", "agent_1_seed", "ippo_ippo", "idaac_idaac", "delta"])
        ippo_pool = [load_params(final_path(args.models / "IPPO", i)) for i in range(3)]
        idaac_pool = [load_params(final_path(args.idaac_population, i)) for i in range(3)]
        baseline_eval = evaluator(config, env, False, args.episodes)
        idaac_eval = evaluator(config, env, True, args.episodes, partner_idaac=True)
        for pair_id, (i, j) in enumerate(combinations(range(3), 2)):
            for seat in range(2):
                key = jax.random.fold_in(jax.random.PRNGKey(args.eval_seed), 2 * pair_id + seat)
                baseline = float(baseline_eval(ippo_pool[i], ippo_pool[j], seat, key))
                score = float(idaac_eval(idaac_pool[i], idaac_pool[j], seat, key))
                first, second = (i, j) if seat == 0 else (j, i)
                writer.writerow([args.layout, first, second, baseline, score, score - baseline])
        return

    ippo = load_params(args.baseline or final_path(args.models / "IPPO", args.ego_seed))
    idaac = load_params(args.idaac)
    evaluate_ippo, evaluate_idaac = (evaluator(config, env, flag, args.episodes) for flag in (False, True))
    writer = csv.writer(sys.stdout)
    writer.writerow(["layout", "ego_seed", "partner_seed", "ego_seat", "ippo_xp", "idaac_xp", "delta"])
    for seed in seeds:
        partner = load_params(ippo_path(seed))
        for seat in range(2):
            key = jax.random.fold_in(jax.random.PRNGKey(args.eval_seed), 2 * seed + seat)
            baseline = float(evaluate_ippo(ippo, partner, seat, key))
            score = float(evaluate_idaac(idaac, partner, seat, key))
            writer.writerow([args.layout, args.ego_seed, seed, seat, baseline, score, score - baseline])


if __name__ == "__main__":
    main()
