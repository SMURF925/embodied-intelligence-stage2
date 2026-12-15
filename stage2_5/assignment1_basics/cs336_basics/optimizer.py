import torch

class AdamW(torch.optim.Optimizer):
    def __init__(
            self,
            params,
            lr = 1e-3,
            betas = (0.9,0.999),
            eps = 1e-8,
            weight_decay = 0.01
            ):

        self.defaults = dict(lr = lr,betas = betas,eps = eps , weight_decay =weight_decay)

        super().__init__(params=params,defaults=self.defaults)

    def step(self ):
        for group in self.param_groups:
            lr = group["lr"]
            betas1,betas2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                grad = p.grad
                state["step"] += 1
                state["exp_avg"] = betas1 * state["exp_avg"] + (1 - betas1) * grad
                state["exp_avg_sq"] = (
                    betas2 * state["exp_avg_sq"] + (1 - betas2) * (grad * grad)
                )
                m_hat = state["exp_avg"] / (1-betas1**state["step"])
                v_hat = state["exp_avg_sq"] / (1-betas2**state["step"])
                with torch.no_grad():
                    p -= lr * weight_decay*p
                    p -= lr * m_hat / (torch.sqrt(v_hat)+eps)

        return
