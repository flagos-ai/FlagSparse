"""Fixed-policy update ablations. No imports of GPU dependencies at CLI startup."""

UPDATES = ("original", "skip", "fused", "combined")
DELAYED = ("late", "stream_late")
STREAM = ("stream", "stream_late")
STUDY_UPDATES = ("original", "skip", "combined", "stream", "late", "stream_late")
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
    choices = (*UPDATES, "stream", *DELAYED)
    if len(names) != len(set(names)) or not set(names) <= set(choices) or "original" not in names:
        raise ValueError("--rank-updates needs original and unique names from " + ",".join(choices))
    return names


def ablation_cases(precisions, algorithms, updates, scale, dangling_count, *, study=False):
    """Collapse duplicate updates. In study mode keep just the original FP32/64 at scale 1."""
    resolved = dict(original="original", fused="fused", stream="stream", late="late", stream_late="stream_late",
                    skip="original" if dangling_count else "skip",
                    combined="fused" if dangling_count else "combined")
    return [(p, a, u, s) for u in dict.fromkeys(resolved[x] for x in updates)
            for s in (1.0, scale) for p in precisions if p != "fp64" or s == 1
            # The study reuses previous scaling evidence. Keep unscaled FP32/64 controls.
            if not study or s == scale or (u == "original" and p in ("fp32", "fp64"))
            for a in algorithms]


def _device_update(rhs):
    if not rhs.is_cuda:
        raise ValueError("Triton fusion requires a CUDA or HIP torch device")
    from .triton_update import launch
    return launch


class Update:
    """One fixed precision. The runner prepares and warms this object before timing."""

    def __init__(self, variant, mode, dangling, config, *, dangling_count):
        import torch
        if variant not in (*UPDATES[1:], *STREAM):
            raise ValueError("unknown optimized update")
        self.stream = variant in STREAM
        self.skip = variant in ("skip", "combined") or (self.stream and not dangling_count)
        self.direct = self.stream and mode.rhs.dtype == mode.personalization.dtype
        self.skipped_state_writes = 0
        self.sinks = dangling.nonzero().flatten() if self.stream and dangling_count else None
        if self.skip and dangling_count:
            raise ValueError("cannot omit dangling mass on a graph with sinks")
        self.mode = mode
        if mode.spec.reduction_policy != "state":
            raise ValueError("ablation update requires the original state reduction policy")
        self.dangling = dangling
        self.alpha = config.alpha
        self.offset = config.scale * (1.0 - config.alpha)
        self.fuse = variant in ("fused", "combined") or self.stream
        self.static_bias = None
        if self.skip:
            self.static_bias = torch.full(mode.rhs.shape[1:], self.offset,
                                          dtype=mode.personalization.dtype, device=mode.rhs.device)
        if self.fuse:
            self.launch = _device_update(mode.rhs)

    def step(self, state, next_state, first, *, need_state=True):
        mode = self.mode
        # A fused step has already encoded the next input. Reset on each new solve.
        if first:
            self.skipped_state_writes = 0
        if not self.direct and (first or not self.fuse):
            mode.rhs.copy_(state)
        if mode.product.apply(state if self.direct else mode.rhs, out=mode.out) is not mode.out:
            raise RuntimeError("SparseProduct.apply must return the supplied out tensor")
        bias = self.static_bias
        if bias is None:
            values = state.index_select(0, self.sinks) if self.stream else state[self.dangling]
            mass = values.sum(dim=0, dtype=state.dtype)
            bias = self.alpha * mass + self.offset
        if self.stream:
            # Without sinks only the rounded RHS is live between observations.
            # The final/checkpoint state is always computed directly from the product.
            write = self.direct or not self.skip or need_state
            self.skipped_state_writes += int(not write)
            self.launch(mode.out, mode.personalization, bias, next_state, mode.rhs,
                        self.alpha, write_state=write, write_rhs=not self.direct)
        elif self.fuse:
            self.launch(mode.out, mode.personalization, bias, next_state, mode.rhs, self.alpha)
        else:
            next_state.copy_(mode.out)
            next_state.mul_(self.alpha)
            next_state.add_(mode.personalization * bias)
