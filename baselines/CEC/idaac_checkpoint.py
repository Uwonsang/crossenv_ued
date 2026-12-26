"""Rolling single-layout IDAAC checkpoints at completed update boundaries."""
import copy
import os
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


class RollingCheckpoint:
    def __init__(self, config, algorithm):
        self.path = (Path(config["filepath"]) / f"seed{config['SEED']}_mid_ckpts"
                     / "resume_ckpt.pkl")
        self.total = int(config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"])
        self.interval = config["SAVE_INTERVAL"]
        if self.interval is None:
            self.interval = max(1, self.total // 100)
        if self.interval < 0:
            raise ValueError("SAVE_INTERVAL must be nonnegative")
        ignored = {"filepath", "GSNR_INTERVAL", "SAVE_INTERVAL", "RESUME", "WANDB_MODE", "PROJECT",
                   "IPPO_OUTPUT_DIR", "E3T_OUTPUT_DIR", "FCP_OUTPUT_DIR"}
        self.signature = (algorithm, {k: copy.deepcopy(v) for k, v in config.items() if k not in ignored})
        self.start = 0

    def load(self, enabled):
        if not enabled or not self.path.exists():
            return None
        with self.path.open("rb") as stream:
            data = pickle.load(stream)
        if data["signature"] != self.signature:
            raise ValueError(f"Incompatible run settings for {self.path}")
        self.start = int(data["final_update_step"])
        if not 0 < self.start < self.total:
            raise ValueError(f"Invalid update number in {self.path}")
        print(f"Resuming {self.path} at {self.start}/{self.total}", flush=True)
        return data["params"], data["opt_state"], data["tx_step"], data["runner_state"]

    def _write(self, step, params, opt_state, tx_step, runner):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        payload = dict(params=params, opt_state=opt_state, tx_step=tx_step,
                       final_update_step=int(step), runner_state=runner)
        with temp.open("wb") as stream:
            pickle.dump(dict(signature=self.signature, **jax.tree_util.tree_map(np.asarray, payload)),
                        stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(self.path)
        print(f"Saved resume checkpoint {int(step)}/{self.total}", flush=True)

    def maybe_save(self, step, runner):
        if not self.interval:
            return
        state, *rest = runner
        jax.lax.cond(
            (step % self.interval == 0) & (step < self.total),
            lambda: jax.experimental.io_callback(
                self._write, None, step, state.params, state.opt_state, state.step,
                tuple(rest), ordered=True),
            lambda: None,
        )


class BestCheckpoint:
    """Keep the highest completed-episode mean, independent of rolling saves."""

    def __init__(self, config, start):
        self.path = Path(config["filepath"]) / f"seed{config['SEED']}_best.pkl"
        self.initial_best = float("-inf")
        if start and self.path.is_file():
            with self.path.open("rb") as stream:
                self.initial_best = float(pickle.load(stream)["returns"])

    def _write(self, params, score, step):
        temporary = self.path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            pickle.dump({"params": jax.device_get(params), "returns": float(score),
                         "update_steps": int(step)}, stream)
        temporary.replace(self.path)

    def update(self, best, params, step, returns, completed):
        count = completed.sum()
        score = (returns * completed).sum() / jnp.maximum(count, 1)
        improved = (count > 0) & (score > best)
        jax.lax.cond(
            improved,
            lambda: jax.experimental.io_callback(
                self._write, None, params, score, step, ordered=True),
            lambda: None,
        )
        return jnp.where(improved, score, best), score
