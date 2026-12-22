"""One direct response-to-score connection for the Inkling critic ablation."""

import torch
from particle_sliders.audio import AudioResponseCritic
from torch.nn import functional as F


class ResponseSkipCritic(AudioResponseCritic):
    def __init__(self, width, condition_width):
        super().__init__(width, condition_width)
        self.shortcut_weight = torch.nn.Parameter(torch.zeros(1, width))

    def forward(self, response, condition):
        direct = F.linear(response, self.shortcut_weight).squeeze(-1)
        return super().forward(response, condition) + direct
