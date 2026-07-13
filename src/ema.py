"""Exponential moving average of model parameters.

Ported from https://github.com/fadel/pytorch_ema via OFTSR/models/ema.py.
Only trainable parameters (``requires_grad=True``) are tracked.

Usage
-----
>>> ema = ExponentialMovingAverage(model.parameters(), decay=0.9999)
>>> # training loop
>>> optimizer.step()
>>> ema.update(model.parameters())
>>> # before validation / checkpointing
>>> ema.store(model.parameters())
>>> ema.copy_to(model.parameters())
>>> validate(model)
>>> ema.restore(model.parameters())
"""

import torch

class ExponentialMovingAverage:
    def __init__(self, parameters, decay: float, use_num_updates: bool = True):
        if not 0.0 <= decay <= 1.0:
            raise ValueError("decay must be in [0, 1]")
        self.decay = decay
        self.num_updates = 0 if use_num_updates else None
        self.shadow_params = [
            p.clone().detach() for p in parameters if p.requires_grad
        ]
        self.collected_params = []

    def update(self, parameters):
        """Call after each ``optimizer.step()``."""
        decay = self.decay
        if self.num_updates is not None:
            self.num_updates += 1
            decay = min(decay, (1 + self.num_updates) / (10 + self.num_updates))
        one_minus_decay = 1.0 - decay
        with torch.no_grad():
            parameters = [p for p in parameters if p.requires_grad]
            for s, p in zip(self.shadow_params, parameters):
                s.sub_(one_minus_decay * (s - p))

    def copy_to(self, parameters):
        """Overwrite ``parameters`` with the EMA values."""
        parameters = [p for p in parameters if p.requires_grad]
        for s, p in zip(self.shadow_params, parameters):
            p.data.copy_(s.data)

    def store(self, parameters):
        """Snapshot the current (online) parameters for a later restore."""
        self.collected_params = [p.clone() for p in parameters if p.requires_grad]

    def restore(self, parameters):
        """Restore parameters from the last ``store`` call."""
        parameters = [p for p in parameters if p.requires_grad]
        for c, p in zip(self.collected_params, parameters):
            p.data.copy_(c.data)

    def state_dict(self):
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow_params": self.shadow_params,
        }

    def load_state_dict(self, state_dict):
        self.decay = state_dict["decay"]
        self.num_updates = state_dict["num_updates"]
        self.shadow_params = state_dict["shadow_params"]

    def to(self, device):
        self.shadow_params = [s.to(device) for s in self.shadow_params]
        if self.collected_params:
            self.collected_params = [c.to(device) for c in self.collected_params]
        return self
