import numpy as np
from torch.optim.optimizer import Optimizer
from torch.optim.lr_scheduler import LambdaLR

def get_coswarm_expon_scheduler(
    optimizer: Optimizer,
    lr_mult: float,
    max_step: int,
    delay_mult: float,
    delay_step: int
) -> LambdaLR:
    def helper(step: int) -> float:
        if step < 0:
            # Disable this parameter
            return 0.0
        if delay_step > 0:
            # A kind of reverse cosine decay.
            delay_rate = delay_mult + (1 - delay_mult) * np.sin(
                0.5 * np.pi * np.clip(step / delay_step, 0, 1)
            )
        else:
            delay_rate = 1.0
        return delay_rate * (lr_mult ** np.clip(step / max_step, 0, 1))

    return LambdaLR(optimizer=optimizer, lr_lambda=helper)
