# ComfyUI-Sol-Attn2

**Sol-Attn2** adds NVIDIA's [4-bit attention kernels](https://nvlabs.github.io/Sana/Sol-Attn2/) to ComfyUI. It patches a model through a single **MODEL** input and output. It supports fixed-beta sparse attention and dense 4-bit attention, including MiniMax H3's packed video, audio and text sequences.

## Requirements

- Linux with an NVIDIA Blackwell GPU running **SM120** (RTX 5070 Ti, RTX 5090, RTX PRO 6000) or **SM103** (B300, GB300).
- ComfyUI with the V3 node API and `optimized_attention_override`. The integration was tested with ComfyUI 0.49.0.
- Git, Python 3.10+, PyTorch 2.10+, Ninja, a C++ compiler and CUDA Toolkit 12.8+ with `nvcc`. These are the [upstream kernel requirements](https://github.com/NVlabs/Sana/tree/03bd0029455e1295cd9055352c7ea67bc2adfb9d/techniques/sparse_backends/sol_attn2).

## Install

Place the repository in `ComfyUI/custom_nodes/ComfyUI-Sol-Attn2`. From the ComfyUI root, use the same Python environment that runs ComfyUI.

```bash
python -m pip install -r custom_nodes/ComfyUI-Sol-Attn2/requirements.txt
```

The requirements file pins NVIDIA's `sol-attn` package, which provides the `sol_attn2` module. Restart ComfyUI after installation.

## Use

Search for **Sol-Attn2** under **model → patch**. Connect **model loader → Sol-Attn2 → sampler**. If you use **Model Attention Backend**, place it before Sol-Attn2 so it handles ineligible calls.

| Setting | Default | Effect |
| --- | --- | --- |
| `mode` | `sparse` | Sparse mode approximates some key blocks. Dense 4-bit selects all blocks. |
| `beta` | 1.35 | Higher values select fewer blocks in sparse mode. Actual sparsity depends on the input. Dense mode ignores beta. |
| `min_tokens` | 4096 | Shorter sequences use the previous attention backend. |

The node handles unmasked self-attention with 128 channels per head. It converts FP16 inputs to BF16 for the kernel and restores the original output dtype. Unsupported devices, masked calls, mismatched Q/K/V shapes and unsupported layouts use the previous backend.

**MiniMax H3 sparse mode** — Start with `beta` below 0.5. In testing on an RTX 5070 Ti, sparse attention at 1.35 reduced video quality substantially. Compare against dense 4-bit with the same seed to judge the trade-off for your workflow.

For MiniMax H3, the node keeps the conditioning and audio prefix selected. On SM120 it recomputes those query rows with BF16 attention in both sparse and dense 4-bit modes. It uses raster token order and a fixed beta throughout sampling.

## Confirm that Sol-Attn2 ran

Check the terminal running ComfyUI during sampling. The node logs `Sol-Attn2 active` after its first successful attention call, with the mode, device, token count and head count. This appears once per model patch. ComfyUI can reuse the patch across queued runs, so restart ComfyUI for a fresh check.

If sampling finishes without that message after a restart, check that the sampler receives the patched model and that the attention calls meet the requirements above. The startup import list only confirms that ComfyUI loaded the node.

## CUDA compilation

The first eligible call builds the kernels. NVIDIA caches them under `TORCH_EXTENSIONS_DIR` or `~/.cache/torch_extensions`. The build checks `nvcc --version` even when it can reuse a cached binary.

If ComfyUI reports a missing `nvcc`, check the compiler and GPU from the environment that launches ComfyUI.

```bash
nvcc --version
python -c "import torch, sol_attn2; print(torch.cuda.get_device_capability())"
```

The node checks `PATH` first. If it cannot find `nvcc`, it checks the toolkit's `bin` directory using `CUDA_HOME`, `CUDA_PATH` or `/usr/local/cuda`. For a custom installation, set `CUDA_HOME` to the toolkit root before starting ComfyUI.

## License

[Apache 2.0](LICENSE). The NVIDIA kernels are installed separately from [NVlabs/Sana](https://github.com/NVlabs/Sana).
