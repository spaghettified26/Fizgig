"""The vendor's 8-step adapter on the resident int8 build is on the card when the render starts.

The trainer parks a preview speed LoRA on the host between preview rounds and re-homes it before
rendering, taking the device from the DiT's first parameter. U1.6's block weights are ConvRot
buffers, so on the int8 build the first thing the parameter list holds is the parked adapter
itself, on the host: the render runs on the card, the adapter never moves, and the first preview
of every epoch dies in ``F.linear`` with the adapter still on the host (measured on the published
file with the vendor's adapter loaded — first parameter ``cpu``, render ``cuda:0``, epoch 0, step
0). The driver now homes the adapter on the device it renders on, from its own ``_compute_device``.
"""
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simgpu import simulated_gpu  # noqa: E402

from fizgig.families.lora import LoRALinear  # noqa: E402
from fizgig.families.registry import get  # noqa: E402
from fizgig.families.train import SPEED  # noqa: E402

IN, OUT, RANK = 8, 8, 4


class ResidentInt8(nn.Module):
    """A block Linear as the int8 build holds it: the codes in a buffer, no parameter at all."""

    def __init__(self, in_features=IN, out_features=OUT):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("qdata", torch.zeros(out_features, in_features, dtype=torch.uint8))

    def forward(self, x):
        raise AssertionError("the toy never runs its base")


def dit_with_parked_turbo():
    """Block 0's q_proj carrying the Turbo adapter parked on the host, with a dense part behind it.

    The two things that make the run's shape: the codes are on the card as buffers and the patch
    embed is on the card as a parameter, so the parameter list leads with the adapter on the host.
    """
    dit = nn.Module()
    dit.q_proj = LoRALinear(ResidentInt8().to("cuda:0"))
    dit.q_proj.add(SPEED, RANK, alpha=RANK, trainable=False)
    dit.patch_embed = nn.Linear(3, IN).to("cuda:0")
    dit.q_proj.adapters[SPEED].to("cpu")
    return dit


def test_the_parked_adapter_leads_the_parameter_list_from_the_host():
    with simulated_gpu():
        dit = dit_with_parked_turbo()
        assert next(iter(dit.parameters())).device.type == "cpu"
        assert next(iter(dit.patch_embed.parameters())).device.type == "cuda"


def test_the_driver_homes_the_parked_adapter_on_the_render_device():
    with simulated_gpu():
        dit = dit_with_parked_turbo()
        get("sensenova_u16").load_driver()._home_speed_lora(dit, torch.device("cuda:0"))
        assert {p.device.type for p in dit.q_proj.adapters[SPEED].parameters()} == {"cuda"}


def test_generate_homes_the_adapter_before_the_first_forward():
    with simulated_gpu():
        dit = dit_with_parked_turbo()
        seen = []

        def forward(xt, timesteps, **cond):
            seen.append(next(iter(dit.q_proj.adapters[SPEED].parameters())).device.type)
            return torch.zeros_like(xt)

        dit.forward = forward
        out = get("sensenova_u16").load_driver().generate(dit, {}, 32, 32, steps=1, seed=0)
        assert seen == ["cuda"]
        assert out.device.type == "cuda"


def test_a_run_with_no_speed_adapter_is_left_alone():
    with simulated_gpu():
        dit = nn.Module()
        dit.q_proj = LoRALinear(ResidentInt8().to("cuda:0"))
        dit.q_proj.add("epoch_lora", RANK, alpha=RANK, trainable=True)
        before = {p.device.type for p in dit.parameters()}
        get("sensenova_u16").load_driver()._home_speed_lora(dit, torch.device("cuda:0"))
        assert {p.device.type for p in dit.parameters()} == before
