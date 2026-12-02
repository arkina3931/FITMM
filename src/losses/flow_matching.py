# coding: utf-8
import torch
import torch.nn.functional as F


def flow_matching_loss(
    pred_velocity: torch.Tensor,
    target_velocity: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    loss = F.mse_loss(pred_velocity, target_velocity, reduction="none").mean(dim=-1)
    if reduction == "none":
        return loss
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    raise ValueError(f"Unsupported flow matching reduction: {reduction}")


def flow_matching_mse_loss(
    pred_velocity: torch.Tensor,
    target_velocity: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    return flow_matching_loss(pred_velocity, target_velocity, reduction=reduction)


def _smoke_test():
    pred = torch.randn(4, 8)
    target = torch.randn(4, 8)
    loss = flow_matching_loss(pred, target)
    loss_none = flow_matching_loss(pred, target, reduction="none")
    assert loss.dim() == 0
    assert loss_none.shape == (4,)
    assert torch.isfinite(loss)
    assert torch.isfinite(loss_none).all()
    print("flow_matching smoke test passed")


if __name__ == "__main__":
    _smoke_test()
