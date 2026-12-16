"""Synthetic routing shared by the standalone expert benchmarks."""


def make_routing(mode, tokens, experts, topk, rank, size, device, generator):
    import torch

    if mode == "random":
        logits = torch.randn((tokens, experts), device=device, generator=generator)
        scores, routes = logits.topk(topk, dim=1)
        return routes.to(torch.int32).contiguous(), scores.softmax(dim=1).contiguous()
    # Same cyclic permutation as imaginaire4 MR !17935: exactly equal expert loads.
    if size * tokens * topk % experts:
        raise ValueError("Balanced routing requires EP * tokens * topk divisible by experts")
    permutation = torch.randperm(experts, generator=torch.Generator().manual_seed(1234)).to(device)
    token = rank * tokens + torch.arange(tokens, device=device)
    slots = (token[:, None] * topk + torch.arange(topk, device=device)[None, :]) % experts
    routes = permutation[slots].to(torch.int32).contiguous()
    scores = torch.rand(tokens, topk, generator=torch.Generator().manual_seed(rank)).to(device)
    return routes, (scores / scores.sum(-1, keepdim=True)).contiguous()
