# coding: utf-8
import torch
import torch.nn.functional as F


def prototype_align_loss(z_proto: torch.Tensor, target_proto: torch.Tensor) -> torch.Tensor:
    z_proto = F.normalize(z_proto, dim=-1)
    target_proto = F.normalize(target_proto, dim=-1)
    return (1.0 - torch.sum(z_proto * target_proto, dim=-1)).mean()


def _smoke_test():
    z = torch.randn(4, 8)
    target = torch.randn(4, 8)
    loss = prototype_align_loss(z, target)
    assert loss.dim() == 0
    assert torch.isfinite(loss)
    print("prototype_align smoke test passed")


if __name__ == "__main__":
    _smoke_test()
