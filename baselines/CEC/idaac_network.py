"""Shared IDAAC network for single-layout FCP and E3T (optional partner prediction)."""
import functools
from typing import Dict, Sequence

import distrax
import flax.linen as nn
from flax.linen.initializers import constant, orthogonal
import jax
import jax.numpy as jnp
import numpy as np

class ScannedRNN(nn.Module):
    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        """Applies the module."""
        lstm_state = carry
        ins, resets = x
        
        # Reset LSTM state on episode boundaries
        lstm_state = jax.tree.map(
            lambda x: jnp.where(resets[:, np.newaxis], jnp.zeros_like(x), x),
            lstm_state
        )
        
        new_lstm_state, y = nn.OptimizedLSTMCell(features=ins.shape[-1])(lstm_state, ins)
        return new_lstm_state, y

    @staticmethod
    def initialize_carry(batch_size, hidden_size):
        return nn.OptimizedLSTMCell(features=hidden_size).initialize_carry(
            jax.random.PRNGKey(0), (batch_size, hidden_size)
        )


class RecurrentFeatureTrunk(nn.Module):
    """CNN/Dense/RNN feature path used independently by actor and critic."""

    config: Dict
    role: str

    @nn.compact
    def __call__(self, hidden, obs, dones):
        time_size, actor_size, _ = obs.shape

        if self.config["CONV_NET"]:
            if self.config["ENV_NAME"] == "overcooked":
                reshaped_obs = obs.reshape(-1, 9,9,26)
            else:
                reshaped_obs = obs.reshape(-1, 5,5,4)

            embedding = nn.Conv(
                features=64,
                kernel_size=(2, 2),
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
                name="conv_0",
            )(reshaped_obs)
            embedding = nn.relu(embedding)

            embedding = nn.Conv(
                features=32,
                kernel_size=(2, 2),
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
                name="conv_1",
            )(embedding)
            embedding = nn.relu(embedding)
            embedding = embedding.reshape((time_size, actor_size, -1))
        else:
            embedding = obs

        embedding = nn.Dense(
            self.config["FC_DIM_SIZE"] * 2,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="dense_0",
        )(embedding)
        embedding = nn.relu(embedding)

        embedding = nn.Dense(
            self.config["FC_DIM_SIZE"] * 2,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name="dense_1",
        )(embedding)
        embedding = nn.relu(embedding)

        if self.config["LSTM"]:
            hidden, embedding = ScannedRNN(name="recurrent")(
                hidden, (embedding, dones)
            )
        else:
            embedding = nn.Dense(
                self.config["GRU_HIDDEN_DIM"],
                kernel_init=orthogonal(2),
                bias_init=constant(0.0),
                name="recurrent_dense",
            )(embedding)
            embedding = nn.relu(embedding)

        embedding = embedding.reshape((time_size, actor_size, -1))
        return hidden, embedding


class ActorCriticRNN(nn.Module):
    action_dim: Sequence[int]
    config: Dict

    @staticmethod
    def initialize_carry(batch_size, hidden_size):
        actor_hidden = ScannedRNN.initialize_carry(batch_size, hidden_size)
        critic_hidden = ScannedRNN.initialize_carry(batch_size, hidden_size)
        return actor_hidden, critic_hidden

    @nn.compact
    def __call__(self, hidden, x, return_auxiliary=False,
        order_swap=None,
        detach_order_features=False,
    ):
        obs, dones, agent_positions = x
        actor_hidden, critic_hidden = hidden

        actor_hidden, actor_embedding = RecurrentFeatureTrunk(
            config=self.config,
            role="actor",
            name="actor_trunk",
        )(actor_hidden, obs, dones)
        critic_hidden, critic_embedding = RecurrentFeatureTrunk(
            config=self.config,
            role="critic",
            name="critic_trunk",
        )(critic_hidden, obs, dones)

        if self.config.get("E3T_MOA", False):
            prediction = actor_embedding
            for i in range(4):
                prediction = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), name=f"moa_{i}")(prediction)
                prediction = nn.tanh(prediction) if i == 3 else nn.leaky_relu(prediction)
            prediction = nn.Dense(self.action_dim, kernel_init=orthogonal(np.sqrt(2)), name="moa_output")(prediction)
            prediction /= jnp.sqrt(jnp.sum(prediction**2, axis=-1, keepdims=True) + 1e-10)
            actor_embedding = jnp.concatenate([actor_embedding, prediction], axis=-1)

        actor_mean = nn.Dense(
            self.config["GRU_HIDDEN_DIM"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
            name="actor_hidden_0",
        )(actor_embedding)
        actor_mean = nn.relu(actor_mean)

        actor_mean = nn.Dense(
            self.config["GRU_HIDDEN_DIM"] * 3 // 4,
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
            name="actor_hidden_1",
        )(actor_mean)
        actor_mean = nn.relu(actor_mean)

        actor_mean = nn.Dense(
            self.config["GRU_HIDDEN_DIM"] // 2,
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
            name="actor_hidden_2",
        )(actor_mean)
        actor_mean = nn.relu(actor_mean)

        if self.config["ENV_NAME"] == "overcooked":
            actor_mean = nn.Dense(
                self.config["GRU_HIDDEN_DIM"] // 4,
                kernel_init=orthogonal(2),
                bias_init=constant(0.0),
                name="actor_hidden_3",
            )(actor_mean)
            actor_mean = nn.relu(actor_mean)

        actor_logits = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
            name="actor_output",
        )(actor_mean)
        pi = distrax.Categorical(logits=actor_logits)

        # DAAC auxiliary task: predict the normalized GAE for every action from
        # policy features. Only the prediction for the sampled action is trained.
        advantage_predictions = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
            name="advantage_output",
        )(actor_mean)

        # IDAAC temporal-order adversary. Recurrent representations are paired
        # with the next timestep; pairs crossing episode boundaries are masked
        # by the loss function.
        next_actor_mean = jnp.roll(actor_mean, shift=-1, axis=0)
        if order_swap is None:
            order_swap = jnp.zeros(actor_mean.shape[:2], dtype=bool)
        first_features = jnp.where(
            order_swap[..., None], next_actor_mean, actor_mean
        )
        second_features = jnp.where(
            order_swap[..., None], actor_mean, next_actor_mean
        )
        order_features = jnp.concatenate(
            (first_features, second_features), axis=-1
        )
        if detach_order_features:
            order_features = jax.lax.stop_gradient(order_features)
        if self.config["IDAAC_USE_NONLINEAR_CLF"]:
            order_features = nn.Dense(
                self.config["IDAAC_CLF_HIDDEN_SIZE"],
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
                name="order_classifier_hidden",
            )(order_features)
            order_features = nn.relu(order_features)
        order_logits = nn.Dense(
            1,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
            name="order_classifier_output",
        )(order_features).squeeze(-1)

        critic = nn.Dense(
            self.config["FC_DIM_SIZE"] * 2,
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
            name="critic_hidden_0",
        )(critic_embedding)
        critic = nn.relu(critic)

        critic = nn.Dense(
            self.config["FC_DIM_SIZE"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
            name="critic_hidden_1",
        )(critic)
        critic = nn.relu(critic)

        if self.config["ENV_NAME"] == "overcooked":
            critic = nn.Dense(
                self.config["FC_DIM_SIZE"] * 3 // 4,
                kernel_init=orthogonal(2),
                bias_init=constant(0.0),
                name="critic_hidden_2",
            )(critic)
            critic = nn.relu(critic)

            critic = nn.Dense(
                self.config["FC_DIM_SIZE"] // 2,
                kernel_init=orthogonal(2),
                bias_init=constant(0.0),
                name="critic_hidden_3",
            )(critic)
            critic = nn.relu(critic)

        critic = nn.Dense(
            1,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
            name="critic_output",
        )(critic)

        outputs = ((actor_hidden, critic_hidden), pi, jnp.squeeze(critic, axis=-1))
        if return_auxiliary:
            if self.config.get("E3T_MOA", False):
                outputs += (distrax.Categorical(logits=prediction),)
            return outputs + (advantage_predictions, order_logits)
        return outputs
