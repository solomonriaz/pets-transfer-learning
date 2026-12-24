"""Needs no downloads: a small ResNet with random weights stands in for the big one."""

import pytest
import torch
from torchvision import models

import train


@pytest.mark.parametrize("freeze", [True, False])
def test_only_a_frozen_network_keeps_everything_but_its_head(monkeypatch, freeze):
    monkeypatch.setattr(train.models, "resnet50", lambda weights: models.resnet18())
    train.seed_all(0)
    net = train.resnet(6, freeze)
    before = {name: value.clone() for name, value in net.state_dict().items()}
    batches = [(torch.randn(6, 3, 32, 32), torch.arange(6)) for _ in range(2)]
    train.fit(net, batches, batches, "cpu", epochs=2, lr_head=1e-2)
    changed = {name for name, value in net.state_dict().items() if not torch.equal(value, before[name])}
    assert "fc.weight" in changed
    assert (changed <= {"fc.weight", "fc.bias"}) == freeze
