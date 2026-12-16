"""Fixed-policy update ablations. No imports of GPU dependencies at CLI startup."""

UPDATES = ("original", "skip", "fused", "combined")
PRODUCT_CALLS = 20


def parse_rounds(value):
    if value is None:
        return ()
    parts = [s.strip() for s in value.split(",")]
    if not all(s.isascii() and s.isdecimal() for s in parts):
        raise ValueError("--fixed-rounds needs comma-separated positive integers")
    rounds = tuple(map(int, parts))
    if min(rounds) < 1 or len(set(rounds)) != len(rounds):
        raise ValueError("--fixed-rounds needs distinct positive integers")
    return rounds


def parse_updates(value):
    names = tuple(s.strip() for s in value.split(","))
    if len(names) != len(set(names)) or not set(names) <= set(UPDATES) or "original" not in names:
        raise ValueError("--rank-updates needs original and unique names from " + ",".join(UPDATES))
    return names


def ablation_cases(precisions, algorithms, updates, scale, dangling_count):
    """Skip only exact duplicate runs. Nonempty dangling sets always use the full mass."""
    resolved = dict(original="original", fused="fused",
                    skip="original" if dangling_count else "skip",
                    combined="fused" if dangling_count else "combined")
    return [(p, a, u, s) for u in dict.fromkeys(resolved[x] for x in updates)
            for s in (1.0, scale) for p in precisions if p != "fp64" or s == 1
            for a in algorithms]


class Update:
    """One fixed precision. The runner prepares and warms this object before timing."""

    def __init__(self, variant, mode, dangling, config, *, dangling_count):
        import torch
        if variant not in UPDATES[1:]:
            raise ValueError("unknown optimized update")
        self.skip = variant in ("skip", "combined")
        if self.skip and dangling_count:
            raise ValueError("cannot omit dangling mass on a graph with sinks")
        self.mode = mode
        if mode.spec.reduction_policy != "state":
            raise ValueError("ablation update requires the original state reduction policy")
        self.dangling = dangling
        self.alpha = config.alpha
        self.offset = config.scale * (1.0 - config.alpha)
        self.fuse = variant in ("fused", "combined")
        self.static_bias = None
        if self.skip:
            self.static_bias = torch.full(mode.rhs.shape[1:], self.offset,
                                          dtype=mode.personalization.dtype, device=mode.rhs.device)
        if self.fuse:
            if not mode.rhs.is_cuda:
                raise ValueError("Triton fusion requires a CUDA or HIP torch device")
            from .triton_update import launch
            self.launch = launch

    def step(self, state, next_state, first):
        mode = self.mode
        # A fused step has already encoded the next input. Reset on each new solve.
        if first or not self.fuse:
            mode.rhs.copy_(state)
        if mode.product.apply(mode.rhs, out=mode.out) is not mode.out:
            raise RuntimeError("SparseProduct.apply must return the supplied out tensor")
        bias = self.static_bias
        if bias is None:
            mass = state[self.dangling].sum(dim=0, dtype=state.dtype)
            bias = self.alpha * mass + self.offset
        if self.fuse:
            self.launch(mode.out, mode.personalization, bias, next_state, mode.rhs, self.alpha)
        else:
            next_state.copy_(mode.out)
            next_state.mul_(self.alpha)
            next_state.add_(mode.personalization * bias)
