# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""Compact PyTorch neural LLR demapper benchmarked against classical APP."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from sionna_link_lab.theory import bits_per_symbol

_NEURAL_LOCK = threading.Lock()


@dataclass(frozen=True)
class DemapperComparisonPoint:
    ebno_db: float
    classical_ber: float
    neural_ber: float


@dataclass(frozen=True)
class NeuralDemapperResult:
    modulation: str
    parameter_count: int
    train_seconds: float
    points: list[DemapperComparisonPoint]


def benchmark_neural_demapper(
    modulation: str = "qpsk",
    ebno_db_values: list[float] | None = None,
    train_steps: int = 200,
    train_batch_size: int = 1024,
    eval_bits: int = 60_000,
    hidden_dim: int = 64,
    seed: int = 42,
) -> NeuralDemapperResult:
    """Train a tiny MLP LLR demapper on AWGN and compare BER to exact APP."""
    import torch
    import torch.nn as nn
    from sionna.phy import config
    from sionna.phy.channel import AWGN
    from sionna.phy.mapping import BinarySource, Demapper, Mapper
    from sionna.phy.utils import ebnodb2no

    ebno_list = ebno_db_values if ebno_db_values is not None else [0.0, 2.0, 4.0, 6.0]
    k = bits_per_symbol(modulation)
    if eval_bits % k != 0:
        raise ValueError(f"eval_bits ({eval_bits}) must be a multiple of {k}.")
    device = "cpu"

    class NeuralDemapper(nn.Module):
        def __init__(self, out_bits: int, width: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(3, width),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, out_bits),
            )

        def forward(self, y: torch.Tensor, no_val: torch.Tensor) -> torch.Tensor:
            no_feat = torch.log10(torch.clamp(no_val, min=1e-6)).expand_as(y.real)
            feats = torch.stack([y.real, y.imag, no_feat], dim=-1)
            return self.net(feats)

    with _NEURAL_LOCK:
        torch.manual_seed(seed)
        config.device = device
        config.seed = seed

        source = BinarySource(device=device)
        mapper = Mapper("qam", k, device=device)
        channel = AWGN(device=device)
        classical = Demapper("app", "qam", k, hard_out=True, device=device)

        model = NeuralDemapper(k, hidden_dim).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
        loss_fn = nn.BCEWithLogitsLoss()

        t_train = time.perf_counter()
        model.train()
        for _ in range(train_steps):
            bits = source([train_batch_size, k])
            syms = mapper(bits).squeeze(-1)
            ebno_db = float(torch.empty(1).uniform_(-2.0, 10.0).item())
            no = ebnodb2no(ebno_db, k, 1.0, device=device)
            y = channel(syms, no)
            logits = model(y, no)
            loss = loss_fn(logits, bits.float())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        train_seconds = round(time.perf_counter() - t_train, 4)

        model.eval()
        eval_bits_t = source([1, eval_bits])
        eval_syms = mapper(eval_bits_t)
        points: list[DemapperComparisonPoint] = []
        with torch.no_grad():
            for ebno_db in ebno_list:
                no = ebnodb2no(ebno_db, k, 1.0, device=device)
                y = channel(eval_syms, no)
                cls_dec = classical(y, no)
                cls_ber = float((eval_bits_t != cls_dec).float().mean().item())

                logits = model(y.reshape(-1), no)
                nn_dec = (logits > 0).to(eval_bits_t.dtype).reshape(eval_bits_t.shape)
                nn_ber = float((eval_bits_t != nn_dec).float().mean().item())
                points.append(
                    DemapperComparisonPoint(
                        ebno_db=float(ebno_db),
                        classical_ber=cls_ber,
                        neural_ber=nn_ber,
                    )
                )

    param_count = sum(p.numel() for p in model.parameters())
    return NeuralDemapperResult(
        modulation=modulation.lower(),
        parameter_count=param_count,
        train_seconds=train_seconds,
        points=points,
    )
