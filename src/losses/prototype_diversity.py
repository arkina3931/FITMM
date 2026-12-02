# coding: utf-8
import torch
import torch.nn.functional as F


def slot_diversity_loss(z_slots: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    if z_slots.dim() != 3:
        raise ValueError(f"z_slots must have shape [B, K, D], got {tuple(z_slots.shape)}")
    num_slots = z_slots.size(1)
    if num_slots <= 1:
        return z_slots.new_zeros(())

    z = F.normalize(z_slots, dim=-1)
    sim = torch.matmul(z, z.transpose(1, 2))
    eye = torch.eye(num_slots, device=z_slots.device, dtype=torch.bool).unsqueeze(0)
    off_diag = sim.masked_select(~eye)
    return F.relu(off_diag - float(margin)).mean()


def slot_offdiag_similarity(z_slots: torch.Tensor) -> torch.Tensor:
    if z_slots.dim() != 3:
        raise ValueError(f"z_slots must have shape [B, K, D], got {tuple(z_slots.shape)}")
    num_slots = z_slots.size(1)
    if num_slots <= 1:
        return z_slots.new_zeros(())

    z = F.normalize(z_slots, dim=-1)
    sim = torch.matmul(z, z.transpose(1, 2))
    eye = torch.eye(num_slots, device=z_slots.device, dtype=torch.bool).unsqueeze(0)
    return sim.masked_select(~eye).mean()


def _smoke_test():
    z = torch.randn(4, 3, 8)
    loss = slot_diversity_loss(z)
    sim = slot_offdiag_similarity(z)
    assert loss.dim() == 0 and torch.isfinite(loss)
    assert sim.dim() == 0 and torch.isfinite(sim)
    print("prototype_diversity smoke test passed")


if __name__ == "__main__":
    _smoke_test()
