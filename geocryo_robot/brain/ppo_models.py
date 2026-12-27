"""
GeoCryo-Dig PPO Policy Architectures
====================================
Defines (actor and critic never share parameters, in both architectures):
  1. RecurrentActorCritic: separate 2-layer GRU (hidden 64) trunks for actor and critic + tanh MLP heads.
     Used by both the recurrent PPO and the CBF-in-the-loop recurrent PPO families.
  2. NonRecurrentActorCritic: separate Markovian MLP trunks (obs -> 64 -> 64, tanh) + linear heads.

Recurrent training uses truncated BPTT: ``evaluate_sequence`` re-runs the GRU over stored chunks of
``seq_len`` steps starting from the (detached) hidden state recorded at the chunk start during the
rollout, and zeroes the hidden state between step t and t+1 wherever ``done[t] = 1`` -- exactly the
masking applied by ``mask_hidden`` during rollout collection.

Initialisation (identical conventions for both architectures): orthogonal weights / zero biases, gain sqrt(2)
for hidden layers, 0.01 for the actor mean output, 1.0 for the value output; every GRU gate block orthogonal;
state-independent log_std initialised to 0.0 (standard PPO).
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.distributions import Normal

LOG_STD_MIN, LOG_STD_MAX = -2.5, 0.5
DEFAULT_INIT_LOG_STD = 0.0          # standard PPO initialisation (sigma = 1 in normalised action units)


def _ortho_linear(layer: nn.Linear, gain: float) -> nn.Linear:
    """Orthogonal weight / zero bias init (standard PPO practice, Engstrom et al. 2020; CleanRL)."""
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


def init_gru_(gru: nn.GRU) -> None:
    """Orthogonal init of every GRU gate block (input->hidden and hidden->hidden, r/z/n separately) and zero
    biases. Orthogonal recurrent matrices keep the hidden-state Jacobian well conditioned over the BPTT chunk;
    PyTorch's default U(-1/sqrt(H), 1/sqrt(H)) init does not."""
    H = gru.hidden_size
    for name, p in gru.named_parameters():
        if name.startswith("weight"):
            for k in range(3):
                nn.init.orthogonal_(p.data[k * H:(k + 1) * H])
        elif name.startswith("bias"):
            nn.init.zeros_(p.data)


def mask_hidden(hx: Optional[torch.Tensor], done: torch.Tensor) -> Optional[torch.Tensor]:
    """Zero the GRU hidden state [layers, B, H] of every env whose episode ended (done [B] in {0, 1})."""
    if hx is None:
        return None
    return hx * (1.0 - done.to(hx.dtype)).view(1, -1, 1)


class RecurrentActorCritic(nn.Module):
    """
    Recurrent PPO actor-critic with SEPARATE 2-layer GRU trunks for the actor and the critic (no shared
    features: value-loss gradients cannot reshape the actor's latent state, e.g. on Regime-2 thermal cliffs).

    Hidden state: one tensor [2 (layers), batch, 2 * hidden_dim] = concat(actor GRU state, critic GRU state)
    along the feature axis, so rollout storage, episode-boundary masking (``mask_hidden``) and BPTT chunking
    treat it exactly like a single GRU state.
    """
    is_recurrent = True

    def __init__(self, obs_dim: int = 8, act_dim: int = 2, hidden_dim: int = 64,
                 init_log_std: float = DEFAULT_INIT_LOG_STD):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim
        self.num_layers = 2

        self.gru = nn.GRU(input_size=obs_dim, hidden_size=hidden_dim, num_layers=2, batch_first=True)          # actor
        self.critic_gru = nn.GRU(input_size=obs_dim, hidden_size=hidden_dim, num_layers=2, batch_first=True)   # critic

        self.actor_mean = nn.Sequential(nn.Linear(hidden_dim, 32), nn.Tanh(), nn.Linear(32, act_dim))
        self.actor_logstd = nn.Parameter(torch.full((act_dim,), float(init_log_std)))
        self.critic = nn.Sequential(nn.Linear(hidden_dim, 32), nn.Tanh(), nn.Linear(32, 1))

        init_gru_(self.gru)
        init_gru_(self.critic_gru)
        _ortho_linear(self.actor_mean[0], 2 ** 0.5)
        _ortho_linear(self.actor_mean[-1], 0.01)
        _ortho_linear(self.critic[0], 2 ** 0.5)
        _ortho_linear(self.critic[-1], 1.0)

    def initial_state(self, batch: int, device=None) -> torch.Tensor:
        return torch.zeros(self.num_layers, batch, 2 * self.hidden_dim, device=device)

    def _split(self, hx):
        if hx is None:
            return None, None
        H = self.hidden_dim
        return hx[..., :H].contiguous(), hx[..., H:].contiguous()

    def _dist(self, feat):
        mean = self.actor_mean(feat)
        std = torch.exp(torch.clamp(self.actor_logstd, min=LOG_STD_MIN, max=LOG_STD_MAX))
        return Normal(mean, std.expand_as(mean))

    def _step(self, x, hx):
        """x [B, 1, obs]; returns actor feature [B, H], critic feature [B, H], new combined state."""
        ha, hc = self._split(hx)
        out_a, ha = self.gru(x, ha)
        out_c, hc = self.critic_gru(x, hc)
        return out_a[:, -1, :], out_c[:, -1, :], torch.cat([ha, hc], dim=-1)

    def forward_step(
        self,
        x: torch.Tensor,                    # [batch, 1, obs_dim] or [batch, obs_dim]
        hx: Optional[torch.Tensor] = None,  # [2, batch, 2 * hidden_dim]
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step execution for online control.

        deterministic=True returns the Gaussian mean (benchmark evaluation);
        False samples from the policy (PPO rollouts).
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)
        feat_a, feat_c, hx = self._step(x, hx)
        dist = self._dist(feat_a)
        action = dist.mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        value = self.critic(feat_c).squeeze(-1)
        return action, log_prob, value, hx

    def evaluate_sequence(
        self,
        obs_seq: torch.Tensor,         # [N, L, obs_dim]
        actions_seq: torch.Tensor,     # [N, L, act_dim]
        h0: torch.Tensor,              # [2, N, 2 * hidden_dim] state at the chunk start (detached)
        dones_seq: torch.Tensor,       # [N, L]; dones_seq[:, t] = 1 -> hidden zeroed between t and t+1
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Truncated-BPTT re-evaluation of a chunk of L steps (gradients flow through both GRUs' hidden
        states inside the chunk). Returns log_prob [N, L], value [N, L], entropy [N, L]."""
        N, L, _ = obs_seq.shape
        h = h0
        fa, fc = [], []
        for t in range(L):
            if t > 0:
                h = mask_hidden(h, dones_seq[:, t - 1])
            a_t, c_t, h = self._step(obs_seq[:, t:t + 1, :], h)
            fa.append(a_t)
            fc.append(c_t)
        feat_a, feat_c = torch.stack(fa, dim=1), torch.stack(fc, dim=1)   # [N, L, H]
        dist = self._dist(feat_a)
        log_prob = dist.log_prob(actions_seq).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(feat_c).squeeze(-1)
        return log_prob, value, entropy

    def evaluate_actions(
        self,
        x_seq: torch.Tensor,           # [batch, seq_len, obs_dim] or [batch, obs_dim]
        actions: torch.Tensor,         # [batch, act_dim]
        hx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Last-step evaluation of an (unmasked) sequence (kept for backward compatibility)."""
        if x_seq.dim() == 2:
            x_seq = x_seq.unsqueeze(1)
        ha, hc = self._split(hx)
        out_a, _ = self.gru(x_seq, ha)
        out_c, _ = self.critic_gru(x_seq, hc)
        dist = self._dist(out_a[:, -1, :])
        return (dist.log_prob(actions).sum(dim=-1), self.critic(out_c[:, -1, :]).squeeze(-1),
                dist.entropy().sum(dim=-1))


class NonRecurrentActorCritic(nn.Module):
    """
    Markovian parameter-blind actor-critic (no recurrence / latent memory) with SEPARATE actor and critic
    trunks (obs -> 64 -> 64, tanh, each), the same actor/critic separation as the recurrent model.
    """
    is_recurrent = False

    def __init__(self, obs_dim: int = 8, act_dim: int = 2, hidden_dim: int = 64,
                 init_log_std: float = DEFAULT_INIT_LOG_STD):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim

        self.actor_body = nn.Sequential(nn.Linear(obs_dim, hidden_dim), nn.Tanh(),
                                        nn.Linear(hidden_dim, hidden_dim), nn.Tanh())
        self.critic_body = nn.Sequential(nn.Linear(obs_dim, hidden_dim), nn.Tanh(),
                                         nn.Linear(hidden_dim, hidden_dim), nn.Tanh())
        self.actor_mean = nn.Linear(hidden_dim, act_dim)
        self.actor_logstd = nn.Parameter(torch.full((act_dim,), float(init_log_std)))
        self.critic = nn.Linear(hidden_dim, 1)
        for body in (self.actor_body, self.critic_body):
            _ortho_linear(body[0], 2 ** 0.5)
            _ortho_linear(body[2], 2 ** 0.5)
        _ortho_linear(self.actor_mean, 0.01)
        _ortho_linear(self.critic, 1.0)

    def initial_state(self, batch: int, device=None):
        return None

    def _dist(self, feat):
        mean = self.actor_mean(feat)
        std = torch.exp(torch.clamp(self.actor_logstd, min=LOG_STD_MIN, max=LOG_STD_MAX))
        return Normal(mean, std.expand_as(mean))

    def forward_step(
        self,
        x: torch.Tensor,
        hx: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if x.dim() == 3:
            x = x[:, -1, :]
        dist = self._dist(self.actor_body(x))
        action = dist.mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        value = self.critic(self.critic_body(x)).squeeze(-1)
        return action, log_prob, value, None

    def evaluate_actions(
        self,
        x_seq: torch.Tensor,
        actions: torch.Tensor,
        hx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x_seq.dim() == 3:
            x_seq = x_seq[:, -1, :]
        dist = self._dist(self.actor_body(x_seq))
        return (dist.log_prob(actions).sum(dim=-1), self.critic(self.critic_body(x_seq)).squeeze(-1),
                dist.entropy().sum(dim=-1))


POLICY_CLASSES = {
    "recurrent_ppo": RecurrentActorCritic,
    "cbf_rppo": RecurrentActorCritic,
    "mlp_ppo": NonRecurrentActorCritic,
}


def build_policy(policy_type: str, obs_dim: int, act_dim: int, init_log_std: float = DEFAULT_INIT_LOG_STD) -> nn.Module:
    return POLICY_CLASSES[policy_type](obs_dim=obs_dim, act_dim=act_dim, init_log_std=init_log_std)


def load_policy_checkpoint(path: str, device="cpu"):
    """Load a policy checkpoint dict {"state_dict", "metadata"}; returns (model in eval mode, metadata)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if not (isinstance(ckpt, dict) and "state_dict" in ckpt and "metadata" in ckpt):
        raise ValueError(f"{path}: not a policy checkpoint dict (expected keys 'state_dict', 'metadata')")
    meta = ckpt["metadata"]
    model = build_policy(meta["policy_type"], meta["obs_dim"], meta["action_dim"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, meta
