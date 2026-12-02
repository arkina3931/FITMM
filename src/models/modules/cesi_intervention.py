"""Projected ascent in detached, learned sensitive spectral directions."""
import torch


class SpectralIntervention:
    def __init__(self, steps=2, step_size=.1):
        if int(steps) != steps or steps < 1 or step_size <= 0:
            raise ValueError("CESIRec attack steps and step_size must be positive")
        self.steps, self.step_size = int(steps), float(step_size)

    def maximize(self, hidden, sensitive, radius, objective):
        """Inputs [M,N,D], [M,3,N,D]; objective(delta) returns scalar risk.

        autograd.grad targets alpha only. Model parameter gradients are untouched.
        The best candidate includes the identity intervention, so reported gain
        is nonnegative even when a random start is worse than the factual view.
        """
        if radius < 0:
            raise ValueError("CESIRec attack radius must be nonnegative")
        hidden, sensitive = hidden.detach(), sensitive.detach()
        zero = torch.zeros_like(hidden)
        if radius == 0:
            return zero, {"gain": 0., "relative_norm": 0.}
        budget = float(radius) * hidden.flatten(1).norm(dim=1)

        def perturb(alpha):
            delta = torch.einsum("mb,mbnd->mnd", alpha, sensitive)
            scale = (budget / delta.flatten(1).norm(dim=1).clamp_min(1e-12)).clamp_max(1.)
            return delta * scale[:, None, None]

        with torch.enable_grad():
            baseline = objective(zero).detach()
            best_value, best_delta = baseline, zero
            alpha = hidden.new_empty(sensitive.shape[:2]).uniform_(-radius, radius).requires_grad_()
            for step in range(self.steps + 1):
                delta = perturb(alpha)
                risk = objective(delta)
                if risk.detach() > best_value:
                    best_value, best_delta = risk.detach(), delta.detach()
                if step < self.steps:
                    gradient, = torch.autograd.grad(risk, alpha)
                    alpha = (alpha + self.step_size * gradient.sign()).clamp(-radius, radius).detach().requires_grad_()
        ratio = best_delta.flatten(1).norm(dim=1) / hidden.flatten(1).norm(dim=1).clamp_min(1e-12)
        return best_delta, {"gain": float(best_value - baseline), "relative_norm": float(ratio.max())}
