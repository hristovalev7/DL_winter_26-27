import matplotlib.pyplot as plt
import torch

from dl_lib.optim.optimizers import AdamW


def main():
    p_big = torch.tensor([1.0], requires_grad=True)
    p_small = torch.tensor([1.0], requires_grad=True)

    adam_w_big_x_steps_pairs = [(p_big[0].item(), 0)]
    adam_w_big = AdamW([p_big], 0.1, weight_decay=0.1)
    adam_w_big.v[0].fill_(10)

    adam_w_small_x_steps_pairs = [(p_small[0].item(), 0)]
    adam_w_small = AdamW([p_small], 0.1, weight_decay=0.1)
    adam_w_small.v[0].fill_(0.1)

    for i in range(1, 100):
        p_big.grad = torch.zeros_like(p_big)
        adam_w_big.step()
        adam_w_big_x_steps_pairs.append((p_big[0].item(), i))

        p_small.grad = torch.zeros_like(p_small)
        adam_w_small.step()
        adam_w_small_x_steps_pairs.append((p_small[0].item(), i))

    adam_w_big_xs = [x for (x, _) in adam_w_big_x_steps_pairs]
    adam_w_big_steps = [step for (_, step) in adam_w_big_x_steps_pairs]

    adam_w_small_xs = [x for (x, _) in adam_w_small_x_steps_pairs]
    adam_w_small_steps = [step for (_, step) in adam_w_small_x_steps_pairs]

    print(f"AdamW (large gradient history) {adam_w_big_xs[-1]}")
    print(f"AdamW (small gradient history) {adam_w_small_xs[-1]}")

    plt.plot(
        adam_w_big_steps,
        adam_w_big_xs,
        label="AdamW (large gradient history)",
        color="red",
    )
    plt.plot(
        adam_w_small_steps,
        adam_w_small_xs,
        linestyle="--",
        label="AdamW (small gradient history)",
        color="cyan",
    )
    plt.xlabel("step")
    plt.ylabel("p")
    plt.legend()
    plt.show()
