"""Autograd around HybridEP dispatch/combine, with TE grouped expert computation."""

import torch
from deep_ep import HybridEPBuffer
from moe_profile import stage
from transformer_engine.pytorch import ops
from transformer_engine.pytorch.ops.basic.grouped_linear import is_op_fuser_grouped_tensor_path_supported
from transformer_engine.pytorch.tensor import GroupedTensor


class Dispatch(torch.autograd.Function):
    @staticmethod
    @stage("moe/dispatch")
    def forward(ctx, x, scores, routes, buffer, capacity, padding, fused, num_experts, cpu_sync):
        recv, probs, _, counts, handle = buffer.dispatch_with_permute(
            hidden=x,
            topk_idx=routes,
            topk_weights=scores,
            num_of_experts=num_experts,
            num_permuted_tokens=None if cpu_sync else capacity,
            pad_multiple=padding,
            non_blocking=not cpu_sync,
            fuse_permute_dispatch=fused,
        )
        ctx.buffer, ctx.handle, ctx.routes = buffer, handle, routes
        ctx.padding, ctx.fused, ctx.non_blocking = padding, fused, not cpu_sync
        return recv, probs, counts, handle

    @staticmethod
    @stage("moe/combine_grad")
    def backward(ctx, dx, dscores, _counts, _handle):
        dx, dense_dscores = ctx.buffer.combine_with_unpermute(
            hidden=dx.contiguous(),
            probs=dscores.contiguous(),
            handle=ctx.handle,
            pad_multiple=ctx.padding,
            fuse_unpermute_combine=ctx.fused,
            non_blocking=ctx.non_blocking,
        )
        return dx, dense_dscores.gather(1, ctx.routes.long()), None, None, None, None, None, None, None


class Combine(torch.autograd.Function):
    @staticmethod
    @stage("moe/combine")
    def forward(ctx, x, buffer, handle, capacity, padding, fused, non_blocking):
        y, _ = buffer.combine_with_unpermute(
            hidden=x,
            handle=handle,
            pad_multiple=padding,
            fuse_unpermute_combine=fused,
            non_blocking=non_blocking,
        )
        ctx.buffer, ctx.handle = buffer, handle
        ctx.capacity, ctx.padding, ctx.fused = capacity, padding, fused
        ctx.non_blocking = non_blocking
        return y

    @staticmethod
    @stage("moe/dispatch_grad")
    def backward(ctx, dy):
        dx, _, _, _, _ = ctx.buffer.dispatch_with_permute(
            hidden=dy.contiguous(),
            handle=ctx.handle,
            num_permuted_tokens=ctx.capacity,
            pad_multiple=ctx.padding,
            non_blocking=ctx.non_blocking,
            fuse_permute_dispatch=ctx.fused,
        )
        return dx, None, None, None, None, None, None


class HybridExperts:
    def __init__(self, group, tokens, w13, w2, capacity, comm_sms=48, preprocessing_sms=32, cpu_sync=False):
        if not is_op_fuser_grouped_tensor_path_supported(None, torch.bfloat16):
            raise RuntimeError("TE's GPU-count grouped GEMM path is unavailable")
        experts, _, hidden = w13.shape
        intermediate = w2.shape[-1]
        self.experts, self.capacity, self.padding, self.fused = experts, capacity, 256, True
        self.cpu_sync = cpu_sync
        self.last_receive_rows = None
        self.num_experts = experts * group.size()
        self.buffer = HybridEPBuffer(
            group=group,
            hidden_dim=hidden,
            max_num_of_tokens_per_rank=tokens,
            num_local_experts=experts,
            num_sms_dispatch_api=comm_sms,
            num_sms_combine_api=comm_sms,
            num_sms_preprocessing_api=preprocessing_sms,
            enable_custom_allgather=False,
        )
        fc1 = ops.GroupedLinear(
            experts,
            hidden,
            2 * intermediate,
            bias=False,
            device="meta",
            dtype=torch.bfloat16,
            single_grouped_weight=True,
        )
        fc2 = ops.GroupedLinear(
            experts, intermediate, hidden, bias=False, device="meta", dtype=torch.bfloat16, single_grouped_weight=True
        )
        # The packed path supports EP4's 128 local experts; discrete A_list is limited to 64.
        for op, weight in ((fc1, w13), (fc2, w2)):
            packed = GroupedTensor.make_grouped_tensor_from_rowwise_data(
                num_tensors=experts,
                tensor_shape=tuple(weight.shape[1:]),
                rowwise_data=weight.detach(),
                dtype=weight.dtype,
            )
            op.register_parameter("weight", torch.nn.Parameter(packed))
            for e in range(experts):
                op.register_parameter(f"weight{e}", None)
        self.mlp = ops.Sequential(fc1, ops.ScaledSwiGLU(), fc2)
        self.expert_forward = stage("moe/te_forward")(self.mlp)
        self.weights = tuple(fc1.parameters()) + tuple(fc2.parameters())
        self.last_handle = None

    def __call__(self, x, routes, scores):
        recv, probs, counts, handle = Dispatch.apply(
            x,
            scores,
            routes,
            self.buffer,
            self.capacity,
            self.padding,
            self.fused,
            self.num_experts,
            self.cpu_sync,
        )
        self.last_handle = handle
        self.last_receive_rows = recv.shape[0]
        # Keep the same TE GPU-count GEMM path after host-sized allocation.
        counts = counts.to(device=x.device, dtype=torch.int64, non_blocking=True)
        y = self.expert_forward(recv, counts, probs, counts)
        return Combine.apply(y, self.buffer, handle, recv.shape[0], self.padding, self.fused, not self.cpu_sync)

    def check_overflow(self):
        if self.last_handle[-1].item() != 0:
            raise RuntimeError("HybridEP dropped tokens: increase receive capacity")

    def pack_weight_gradients(self, gradients):
        return tuple(g.rowwise_data.view(g.shape) if isinstance(g, GroupedTensor) else g for g in gradients)
