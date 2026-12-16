"""Capture a warmed-up forward/backward pair for a launch-overhead diagnostic."""

import moe_profile


def capture_pair(forward, backward, warmup, combined=False, result_tensors=None, profile=False):
    import torch
    import torch.distributed as dist

    reference_output = forward()
    reference_gradients = backward(reference_output)

    # TE gradients may wrap packed storage; compare their actual rowwise data.
    def tensor(value):
        return getattr(value, "rowwise_data", value)

    if result_tensors is None:
        result_tensors = lambda output, gradients: (output, *gradients)
    reference = [tensor(value).detach().clone() for value in result_tensors(reference_output, reference_gradients)]
    del reference_output, reference_gradients
    dist.barrier()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    fwd_graph = torch.cuda.CUDAGraph()
    bwd_graph = None if combined else torch.cuda.CUDAGraph()
    if combined:
        with moe_profile.capture_annotations(profile), torch.cuda.graph(fwd_graph, stream=stream):
            output = forward()
            gradients = backward(output)
    else:
        with moe_profile.capture_annotations(profile), torch.cuda.graph(fwd_graph, stream=stream):
            output = forward()
        # Execute the forward's planner/communication updates before recording backward.
        fwd_graph.replay()
        torch.cuda.synchronize()
        with moe_profile.capture_annotations(profile), torch.cuda.graph(bwd_graph, stream=stream):
            gradients = backward(output)

    @moe_profile.stage("moe/pair")
    def replay():
        fwd_graph.replay()
        if bwd_graph is not None:
            bwd_graph.replay()
        return output, gradients

    if combined:
        replay()
    else:
        # The matching forward was already replayed before backward capture.
        bwd_graph.replay()
    torch.cuda.synchronize()
    for actual, expected in zip(result_tensors(output, gradients), reference):
        torch.testing.assert_close(tensor(actual), expected, rtol=0.03, atol=0.03)
    # Repeated replay also checks that mutable routing/activation state is reusable.
    for _ in range(5):
        replay()
    torch.cuda.synchronize()
    for actual, expected in zip(result_tensors(output, gradients), reference):
        torch.testing.assert_close(tensor(actual), expected, rtol=0.03, atol=0.03)
    del reference
    for _ in range(warmup):
        replay()
    torch.cuda.synchronize()
    dist.barrier()
    print(f"Rank {dist.get_rank()}: CUDA graph output and all gradients match eager", flush=True)

    @moe_profile.stage("moe/forward")
    def graph_forward():
        fwd_graph.replay()
        return output

    @moe_profile.stage("moe/backward")
    def graph_backward(_output):
        bwd_graph.replay()
        return gradients

    def close_graphs():
        torch.cuda.synchronize()
        # NCCL communicators can wait for captured graph references at destruction.
        if bwd_graph is not None:
            bwd_graph.reset()
        fwd_graph.reset()

    return graph_forward, graph_backward, close_graphs, replay if combined else None
