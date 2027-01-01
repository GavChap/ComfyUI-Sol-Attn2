import logging
import math
import os
import shutil
from pathlib import Path

import torch

import comfy.model_management
import comfy.ops
from comfy_api.latest import ComfyExtension, io

try:
    import sol_attn2
except ModuleNotFoundError as exc:
    if exc.name != "sol_attn2":
        raise
    sol_attn2 = None


def make_override(previous, beta, min_tokens, dense):
    reported = False

    def override(func, q, k, v, heads, mask=None, attn_precision=None,
                 skip_reshape=False, skip_output_reshape=False, **kwargs):
        nonlocal reported

        def fallback():
            args = (q, k, v, heads)
            kw = dict(mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape,
                      skip_output_reshape=skip_output_reshape, **kwargs)
            return func(*args, **kw) if previous is None else previous(func, *args, **kw)

        if (mask is not None or q.device.type != "cuda" or torch.version.hip
                or comfy.model_management.in_training or kwargs.get("is_causal")
                or kwargs.get("low_precision_attention") is False
                or q.shape != k.shape or q.shape != v.shape
                or q.dtype not in (torch.bfloat16, torch.float16)
                or q.dtype != k.dtype or q.dtype != v.dtype
                or q.device != k.device or q.device != v.device):
            return fallback()

        batch = q.shape[0]
        tokens = q.shape[2 if skip_reshape else 1]
        expected = (batch, heads, tokens, 128) if skip_reshape else (batch, tokens, heads * 128)
        scale = kwargs.get("scale")
        if (q.shape != expected or tokens < min_tokens
                or (scale is not None and not math.isclose(scale, 128 ** -0.5, rel_tol=1e-6))):
            return fallback()
        capability = torch.cuda.get_device_capability(q.device)
        if capability not in ((12, 0), (10, 3)):
            return fallback()

        options = kwargs.get("transformer_options") or {}
        layout = options.get("minimax_h3_layout")
        prefix = 0
        if layout is not None and layout.seq_len == tokens:
            prefix = next((start for start, _, kind in layout.segments if kind == "video"), 0)
        elif "img_slice" in options and options["img_slice"][1] == tokens:
            prefix = options["img_slice"][0]

        if skip_reshape:
            inputs = tuple(x.transpose(1, 2) for x in (q, k, v))
        else:
            inputs = tuple(x.reshape(batch, tokens, heads, 128) for x in (q, k, v))
        if any(x.data_ptr() % 16 for x in inputs):
            return fallback()

        # The native kernels accept one batch item per call.
        out = torch.empty_like(inputs[0], memory_format=torch.contiguous_format) if batch > 1 else None
        for i in range(batch):
            # H3 splits a packed QKV projection. A same-dtype .to() can leave those views strided.
            qi, ki, vi = (x[i:i+1].to(dtype=torch.bfloat16, memory_format=torch.contiguous_format).contiguous()
                          for x in inputs)
            result = sol_attn2.attention(qi, ki, vi, 0.0 if dense else beta, prefix=tokens if dense else prefix)
            # NVIDIA's H3 integration restores the prefix (conditioning/audio) queries on SM120
            # in both sparse and dense 4-bit modes.
            if prefix and capability == (12, 0):
                rows = comfy.ops.scaled_dot_product_attention(
                    qi[:, :prefix].transpose(1, 2), ki.transpose(1, 2), vi.transpose(1, 2))
                result[:, :prefix].copy_(rows.transpose(1, 2))
            if batch > 1:
                out[i:i+1].copy_(result)
                del qi, ki, vi, result
            else:
                out = result.to(q.dtype)

        if not reported:
            mode = "dense 4-bit" if dense else f"sparse (beta={beta:g})"
            logging.info("Sol-Attn2 active: %s on %s, %d tokens, %d heads", mode, q.device, tokens, heads)
            reported = True

        if skip_output_reshape:
            return out.transpose(1, 2)
        return out.reshape(batch, tokens, heads * 128)

    return override


class SolAttn2(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SolAttn2",
            display_name="Sol-Attn2",
            category="model/patch",
            is_experimental=True,
            description="NVIDIA 4-bit attention for Blackwell SM120 and SM103. Eligible self-attention "
                        "uses Sol-Attn2. Other calls use the model's existing attention backend.",
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("mode", options=["sparse", "dense 4-bit"]),
                io.Float.Input("beta", default=1.35, min=0.0, max=10.0, step=0.05,
                               tooltip="Higher values select fewer blocks in sparse mode. "
                                       "For MiniMax H3, try a value below 0.5. Dense 4-bit ignores beta."),
                io.Int.Input("min_tokens", default=4096, min=1, max=10000000, step=1,
                             tooltip="Use the existing attention backend for shorter sequences."),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, mode, beta, min_tokens):
        if sol_attn2 is None:
            raise RuntimeError("Install ComfyUI-Sol-Attn2/requirements.txt in ComfyUI's Python environment.")
        # NVIDIA's lazy build invokes nvcc by name, including when checking its cache.
        if shutil.which("nvcc") is None:
            cuda_bin = Path(os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda") / "bin"
            if shutil.which(cuda_bin / "nvcc"):
                os.environ["PATH"] = os.pathsep.join(filter(None, (os.environ.get("PATH"), str(cuda_bin))))
        patched = model.clone()
        options = patched.model_options["transformer_options"]
        previous = options.get("optimized_attention_override")
        options["optimized_attention_override"] = make_override(previous, beta, min_tokens, mode == "dense 4-bit")
        return io.NodeOutput(patched)


class SolAttn2Extension(ComfyExtension):
    async def get_node_list(self):
        return [SolAttn2]


async def comfy_entrypoint():
    return SolAttn2Extension()
