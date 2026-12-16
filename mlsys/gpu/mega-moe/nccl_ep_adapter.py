"""NCCL EP HT autograd with the same packed TE experts as the HybridEP test.

A benchmark context supports one forward/backward pair at a time. Routing memory
is allocated once, then updated inside every timed forward pass.
"""

import torch
from moe_profile import stage
from nccl import ep
from nccl.ep.interop.torch import get_nccl_comm_from_group
from transformer_engine.pytorch import ops
from transformer_engine.pytorch.ops.basic.grouped_linear import is_op_fuser_grouped_tensor_path_supported
from transformer_engine.pytorch.tensor import GroupedTensor


def stream():
    return torch.cuda.current_stream().cuda_stream


class Dispatch(torch.autograd.Function):
    @staticmethod
    @stage("moe/dispatch")
    def forward(ctx, x, scores, routes, owner):
        ctx.owner = owner
        ctx.score_shape = scores.shape
        owner.handle.update(ep.Tensor(routes), layout_info=owner.layout, stream=stream())
        # Eager sizing reads the current routing's padded row count on the CPU.
        rows = int(owner.total.item()) if owner.cpu_sync else owner.capacity
        owner.last_receive_rows = rows
        recv = x.new_empty((rows, x.shape[1]))
        probs = scores.new_empty((rows,))
        owner.handle.dispatch(
            ep.DispatchInputs(tokens=ep.Tensor(x), topk_weights=ep.Tensor(scores)),
            ep.DispatchOutputs(tokens=ep.Tensor(recv), topk_weights=ep.Tensor(probs)),
            stream=stream(),
        )
        return recv, probs

    @staticmethod
    @stage("moe/combine_grad")
    def backward(ctx, dx, dscores):
        owner = ctx.owner
        out = dx.new_empty((owner.tokens, dx.shape[1]))
        probs = dscores.new_empty(ctx.score_shape)
        owner.handle.combine(
            ep.CombineInputs(tokens=ep.Tensor(dx.contiguous()), topk_weights=ep.Tensor(dscores.contiguous())),
            ep.CombineOutputs(tokens=ep.Tensor(out), topk_weights=ep.Tensor(probs)),
            config=ep.CombineConfig(pass_direction=ep.PassDir.BWD),
            stream=stream(),
        )
        return out, probs, None, None


class Combine(torch.autograd.Function):
    @staticmethod
    @stage("moe/combine")
    def forward(ctx, x, owner):
        ctx.owner = owner
        ctx.rows = x.shape[0]
        out = x.new_empty((owner.tokens, x.shape[1]))
        owner.handle.combine(
            ep.CombineInputs(tokens=ep.Tensor(x)),
            ep.CombineOutputs(tokens=ep.Tensor(out)),
            stream=stream(),
        )
        return out

    @staticmethod
    @stage("moe/dispatch_grad")
    def backward(ctx, dy):
        owner = ctx.owner
        recv = dy.new_empty((ctx.rows, dy.shape[1]))
        owner.handle.dispatch(
            ep.DispatchInputs(tokens=ep.Tensor(dy.contiguous())),
            ep.DispatchOutputs(tokens=ep.Tensor(recv)),
            config=ep.DispatchConfig(pass_direction=ep.PassDir.BWD),
            stream=stream(),
        )
        return recv, None


class NcclExperts:
    def __init__(
        self,
        group,
        tokens,
        w13,
        w2,
        capacity,
        comm_sms=48,
        topk=10,
        cpu_sync=False,
        expert_impl="te",
        compile_experts=False,
    ):
        if expert_impl == "te" and not is_op_fuser_grouped_tensor_path_supported(None, torch.bfloat16):
            raise RuntimeError("TE's GPU-count grouped GEMM path is unavailable")
        experts, _, hidden = w13.shape
        intermediate = w2.shape[-1]
        self.tokens, self.capacity = tokens, capacity
        self.cpu_sync = cpu_sync
        self.last_receive_rows = None
        self.comm = get_nccl_comm_from_group(group)
        self.group = ep.Group.create(
            self.comm,
            ep.GroupConfig(
                algorithm=ep.Algorithm.HIGH_THROUGHPUT,
                num_experts=experts * group.size(),
                max_dispatch_tokens_per_rank=tokens,
                max_recv_tokens_per_rank=0 if cpu_sync else capacity,
                max_token_bytes=hidden * 2,
                max_num_sms=comm_sms,
                num_topk=topk,
                overflow_policy=ep.OverflowPolicy.TRAP,
            ),
        )
        self.counts = torch.empty(experts, device=w13.device, dtype=torch.int64)
        self.total = torch.empty(1, device=w13.device, dtype=torch.int64)
        self.layout = ep.LayoutInfo(expert_counters=ep.Tensor(self.counts), recv_total_counter=ep.Tensor(self.total))
        self.handle = self.group.init_handle(
            ep.Layout.EXPERT_MAJOR,
            num_topk=topk,
            config=ep.HandleConfig(dispatch_output_per_expert_alignment=256),
        )
        self.expert_impl = expert_impl
        if expert_impl == "torch":
            from torch_experts import TorchExperts

            self.mlp = TorchExperts(w13, w2)
            self.weights = tuple(self.mlp.parameters())
            compute = torch.compile(self.mlp, dynamic=True, fullgraph=True) if compile_experts else self.mlp
            self.expert_forward = stage("moe/torch_forward")(compute)
            return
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
        recv, probs = Dispatch.apply(x, scores, routes, self)
        if self.expert_impl == "torch":
            output = self.expert_forward(recv, self.counts, probs)
        else:
            output = self.expert_forward(recv, self.counts, probs, self.counts)
        return Combine.apply(output, self)

    def check_overflow(self):
        total = self.total.item()
        if total < 0 or (not self.cpu_sync and total > self.capacity):
            raise RuntimeError(f"NCCL EP receive rows {total} exceed capacity {self.capacity}")

    def pack_weight_gradients(self, gradients):
        return tuple(g.rowwise_data.view(g.shape) if isinstance(g, GroupedTensor) else g for g in gradients)

    def close(self):
        self.handle.destroy()
        self.group.destroy()
        self.comm.destroy()
