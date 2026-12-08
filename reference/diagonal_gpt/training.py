import math


def learning_rate(tokens_after_update, cfg):
    if tokens_after_update <= cfg["warmup_tokens"]:
        return cfg["peak_lr"] * tokens_after_update / cfg["warmup_tokens"]
    fraction = min(1., (tokens_after_update - cfg["warmup_tokens"]) /
                   (cfg["target_tokens"] - cfg["warmup_tokens"]))
    return cfg["min_lr"] + (cfg["peak_lr"] - cfg["min_lr"]) * (1 + math.cos(math.pi * fraction)) / 2
