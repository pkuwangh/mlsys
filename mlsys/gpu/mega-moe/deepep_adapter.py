"""DeepEP v2 expanded dispatch/combine with autograd and packed TE experts."""

import deep_ep
import torch
from deep_ep import EPBuffer
from moe_profile import stage
from transformer_engine.pytorch import ops
from transformer_engine.pytorch.ops.basic.grouped_linear import is_op_fuser_grouped_tensor_path_supported
from transformer_engine.pytorch.tensor import GroupedTensor


class Dispatch(torch.autograd.Function):
    @staticmethod
    @stage("moe/dispatch")
    def forward(ctx, x, scores, routes, owner):
        recv, _, probs, handle, _ = owner.buffer.dispatch(
            x,
            topk_idx=routes,
            topk_weights=scores,
            num_experts=owner.num_experts,
            num_max_tokens_per_rank=owner.tokens,
            expert_alignment=256,
            num_sms=owner.comm_sms,
            do_cpu_sync=owner.cpu_sync,
            do_expand=True,
            do_zero_padding=True,
            async_with_compute_stream=False,
        )
        ctx.owner, ctx.handle = owner, handle
        # Expanded rows include per-expert alignment gaps; TE consumes padded counts.
        counts = ((handle.num_unaligned_recv_tokens_per_expert.to(torch.int64) + 255) // 256) * 256
        owner.last_counts = counts
        owner.last_receive_rows = recv.shape[0]
        return recv, probs, counts, handle

    @staticmethod
    @stage("moe/combine_grad")
    def backward(ctx, dx, dscores, _counts, _handle):
        dx, dscores, _ = ctx.owner.buffer.combine(
            dx.contiguous(),
            handle=ctx.handle,
            topk_weights=dscores.contiguous(),
            num_sms=ctx.owner.comm_sms,
            async_with_compute_stream=False,
        )
        return dx, dscores, None, None


class Combine(torch.autograd.Function):
    @staticmethod
    @stage("moe/combine")
    def forward(ctx, x, owner, handle):
        ctx.owner, ctx.handle = owner, handle
        out, _, _ = owner.buffer.combine(
            x,
            handle=handle,
            num_sms=owner.comm_sms,
            async_with_compute_stream=False,
        )
        return out

    @staticmethod
    @stage("moe/dispatch_grad")
    def backward(ctx, dy):
        recv, _, _, _, _ = ctx.owner.buffer.dispatch(
            dy.contiguous(),
            handle=ctx.handle,
            num_sms=ctx.owner.comm_sms,
            do_expand=True,
            do_zero_padding=True,
            async_with_compute_stream=False,
        )
        return recv, None, None


class DeepExperts:
    def __init__(self, group, tokens, w13, w2, capacity, comm_sms=48, topk=10, cpu_sync=False):
        if not is_op_fuser_grouped_tensor_path_supported(None, torch.bfloat16):
            raise RuntimeError("TE's GPU-count grouped GEMM path is unavailable")
        if deep_ep.topk_idx_t != torch.int32:
            raise RuntimeError("Build DeepEP with EP_NUM_TOPK_IDX_BITS=32")
        experts, _, hidden = w13.shape
        intermediate = w2.shape[-1]
        self.tokens, self.capacity = tokens, capacity
        self.num_experts, self.comm_sms = experts * group.size(), comm_sms
        self.cpu_sync = cpu_sync
        self.last_receive_rows = None
        self.last_counts = None
        if deep_ep.get_physical_domain_size(group)[0] != 1:
            raise RuntimeError("EP_DISABLE_GIN benchmark requires a single NVLink domain")
        self.buffer = EPBuffer(
            group,
            num_max_tokens_per_rank=tokens,
            hidden=hidden,
            num_topk=topk,
            use_fp8_dispatch=False,
            explicitly_destroy=True,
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

    def __call__(self, x, routes, scores):
        recv, probs, counts, handle = Dispatch.apply(x, scores, routes, self)
        return Combine.apply(self.expert_forward(recv, counts, probs, counts), self, handle)

    def check_overflow(self):
        total = int(self.last_counts.sum().item())
        if not 0 <= total <= self.last_receive_rows:
            raise RuntimeError(f"DeepEP padded rows {total} exceed allocated {self.last_receive_rows}")

    def pack_weight_gradients(self, gradients):
        return tuple(g.rowwise_data.view(g.shape) if isinstance(g, GroupedTensor) else g for g in gradients)

    def close(self):
        self.buffer.destroy()
        deep_ep.destroy_all_managed_nccl_comm()
