"""Public twin-Q ensemble with checkpointed batch renormalization."""

import torch
from torch import nn

from dp_modified.backbones.batch_renorm import BatchRenorm
from dp_modified.rl.critics.base import ActionCritic, ActionCriticInput, ActionCriticOutput


class CrossQFlowCritic(ActionCritic):
    """Twin primitive-action Q networks for joint current/next-state calls."""

    def __init__(self, observation_dim: int, action_dim: int, hidden_dims: tuple[int, ...]) -> None:
        """Construct two independent networks.

        Args:
            observation_dim: Global state width D.
            action_dim: Primitive action width Da.
            hidden_dims: Ordered hidden MLP widths shared by both networks.

        Returns:
            An initialized twin critic with checkpointed running statistics.
        """
        super().__init__()
        networks: list[nn.Sequential] = []
        for _ in range(2):
            width = observation_dim + action_dim
            layers: list[nn.Module] = [BatchRenorm(width)]
            for hidden in hidden_dims:
                layers.extend((nn.Linear(width, hidden), nn.ReLU(), BatchRenorm(hidden)))
                width = hidden
            layers.append(nn.Linear(width, 1))
            networks.append(nn.Sequential(*layers))
        self.networks = nn.ModuleList(networks)

    def forward(self, inputs: ActionCriticInput) -> ActionCriticOutput:
        """Evaluate the twin ensemble.

        Args:
            inputs: Float32 global_cond state (B,D) and action (B,1,Da),
                with B optionally containing concatenated current/next rows.

        Returns:
            Float32 values (2,B), one row per independent Q network.
        """
        observation = inputs.condition.global_cond
        if observation is None:
            raise ValueError("CrossQ requires a global observation condition.")
        values = torch.cat((observation, inputs.action.flatten(1)), dim=-1)
        return ActionCriticOutput(values=torch.stack([network(values).squeeze(-1) for network in self.networks]))
