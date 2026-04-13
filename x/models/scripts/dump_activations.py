#!/usr/bin/env python3
"""Dump intermediate activations from a PyTorch reference model using forward
hooks.

Loads any model that the `transformers` library can construct, runs a single
forward pass on a prompt, and saves every submodule's output tensor to a
safetensors file. The Go-side `forward_test.go` files load this reference
via `testutil.LoadReference` and compare it against the MLX implementation's
outputs to find the first layer/position where the two diverge.

The script does not assume anything about *where* the weights came from —
they just need to live in a directory that `transformers` can load.

Usage:
    # Auto-detect model class (works for any model registered with
    # AutoModelForCausalLM / AutoModelForConditionalGeneration):
    python x/models/scripts/dump_activations.py --model models/<org>/<name>

    # Filter to a subset of modules:
    python x/models/scripts/dump_activations.py --model models/<org>/<name> \\
        --filter "model.layers.*"

    # Force a specific transformers class (when auto-detection picks the
    # wrong one, or when the class isn't registered with AutoModel):
    python x/models/scripts/dump_activations.py --model models/<org>/<name> \\
        --model-class Qwen3MoeForCausalLM

Output: /tmp/ollama_ref/<model_basename>/activations.safetensors
"""

import argparse
import fnmatch
import os
import sys
import warnings

os.environ["TRANSFORMERS_NO_TQDM"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore")


DEFAULT_PROMPT = (
    "The quick brown fox jumps over the lazy dog. A bright sunny day in the meadow. "
    "Robert Boulter is an English film, television and theatre actor. He had a guest "
    "starring role on the television series The Bill in 2000."
)


def load_model_auto(model_path, dtype):
    """Load model via the auto classes that ship with transformers."""
    from transformers import AutoModelForCausalLM, AutoModelForConditionalGeneration

    for cls in [AutoModelForCausalLM, AutoModelForConditionalGeneration]:
        try:
            return cls.from_pretrained(model_path, torch_dtype=dtype)
        except (ValueError, OSError):
            continue
    raise RuntimeError(
        f"Could not load model from {model_path} with auto classes; "
        f"pass --model-class CLASSNAME to specify the transformers class "
        f"explicitly."
    )


def load_model_class(model_path, dtype, class_name):
    """Load model using a specific transformers class by name.

    The class must already be importable from `transformers` (i.e. either
    upstream-supported or installed via a custom transformers source on
    sys.path -- see --transformers-path / TRANSFORMERS_PATH).
    """
    import transformers

    cls = getattr(transformers, class_name, None)
    if cls is None:
        raise RuntimeError(
            f"transformers has no class named {class_name!r}. "
            f"If this is a model that requires a custom transformers source, "
            f"set --transformers-path or TRANSFORMERS_PATH to point at it."
        )
    return cls.from_pretrained(model_path, torch_dtype=dtype)


def attach_hooks(model, filters=None):
    """Register forward hooks on all named modules.

    Returns (captures dict, list of hook handles for cleanup).
    Captures dict maps module name -> output tensor (float32, CPU).
    """
    import torch

    captures = {}
    handles = []

    for name, module in model.named_modules():
        if name == "":
            continue  # skip root module

        # Apply filters if specified
        if filters:
            if not any(fnmatch.fnmatch(name, f) for f in filters):
                continue

        def make_hook(hook_name):
            def hook(mod, inp, output):
                if isinstance(output, torch.Tensor):
                    captures[hook_name] = output.detach().float().cpu()
                elif isinstance(output, tuple) and len(output) > 0:
                    # Decoder layers return (hidden_states, ...) tuples
                    if isinstance(output[0], torch.Tensor):
                        captures[hook_name] = output[0].detach().float().cpu()
            return hook

        handles.append(module.register_forward_hook(make_hook(name)))

    return captures, handles


def find_text_model(model):
    """Navigate to the text-model submodule for multimodal architectures."""
    # Multimodal wrappers commonly nest the text decoder under
    # model.model.language_model. Plain CausalLMs expose model.model.
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "model"):
        return model.model
    return model


def main():
    parser = argparse.ArgumentParser(description="Dump model activations as safetensors")
    parser.add_argument("--model", required=True, help="Path to a model directory loadable by transformers (config.json + weights)")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Input prompt")
    parser.add_argument("--output", default=None, help="Output safetensors path (default: /tmp/ollama_ref/<model>/activations.safetensors)")
    parser.add_argument("--model-class", default=None,
                        help="transformers class name to use for loading "
                             "(e.g. Qwen3MoeForCausalLM). Default: auto-detect "
                             "via AutoModelForCausalLM / AutoModelForConditionalGeneration.")
    parser.add_argument("--filter", action="append", dest="filters", help="fnmatch patterns for module names to capture (can repeat)")
    parser.add_argument("--transformers-path", default=None, help="Custom transformers source path")
    parser.add_argument("--skip-logits", action="store_true", help="Skip saving full logits tensor")
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"], help="Model dtype")
    parser.add_argument("--list-modules", action="store_true", help="List all module names and exit")
    args = parser.parse_args()

    # Custom transformers path
    transformers_path = args.transformers_path or os.environ.get("TRANSFORMERS_PATH")
    if transformers_path:
        sys.path.insert(0, transformers_path)
        print(f"Using custom transformers: {transformers_path}", flush=True)

    import torch
    import logging
    logging.disable(logging.WARNING)

    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    dtype = dtype_map[args.dtype]

    # Output path
    model_basename = os.path.basename(os.path.normpath(args.model))
    if args.output:
        output_path = args.output
    else:
        output_path = os.path.join("/tmp", "ollama_ref", model_basename, "activations.safetensors")

    print(f"Model: {args.model}", flush=True)
    print(f"Loader: {args.model_class or 'auto'}", flush=True)
    print(f"Output: {output_path}", flush=True)

    # Load model
    print("Loading model...", flush=True)
    if args.model_class:
        model = load_model_class(args.model, dtype, args.model_class)
    else:
        model = load_model_auto(args.model, dtype)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    print(f"Device: {device}", flush=True)

    if args.list_modules:
        print("\nAll modules:")
        for name, mod in model.named_modules():
            if name:
                print(f"  {name} ({type(mod).__name__})")
        return

    # Tokenize
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    input_ids = tokenizer(args.prompt, return_tensors="pt", add_special_tokens=True)["input_ids"]

    # Prepend BOS if not already present
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is not None and input_ids[0, 0].item() != bos_id:
        input_ids = torch.cat([torch.tensor([[bos_id]]), input_ids], dim=1)

    input_ids = input_ids.to(device)
    print(f"Prompt: {input_ids.shape[1]} tokens", flush=True)

    # Attach hooks (on the full model to capture all paths)
    captures, handles = attach_hooks(model, args.filters)

    # Run forward pass
    print("Running forward pass...", flush=True)
    with torch.no_grad():
        outputs = model(input_ids=input_ids)

    # Remove hooks
    for h in handles:
        h.remove()

    # Build output tensors
    save_tensors = {
        "input_ids": input_ids.cpu().int(),
    }

    # Add logits
    if not args.skip_logits:
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        save_tensors["logits"] = logits.detach().float().cpu()

    # Add all captured activations
    for name, tensor in sorted(captures.items()):
        save_tensors[name] = tensor

    # Save
    from safetensors.torch import save_file

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # safetensors requires contiguous tensors
    for k in save_tensors:
        save_tensors[k] = save_tensors[k].contiguous()

    metadata = {
        "prompt": args.prompt[:200],
        "model_path": args.model,
        "num_tokens": str(input_ids.shape[1]),
        "dtype": args.dtype,
        "model_class": args.model_class or "auto",
    }

    save_file(save_tensors, output_path, metadata=metadata)

    # Report
    print(f"\nSaved {len(save_tensors)} tensors to {output_path}", flush=True)
    total_bytes = 0
    for name in sorted(save_tensors.keys()):
        t = save_tensors[name]
        size = t.nelement() * t.element_size()
        total_bytes += size
        shape_str = "x".join(str(d) for d in t.shape)
        print(f"  {name:50s} {str(t.dtype):12s} [{shape_str}]", flush=True)
    print(f"\nTotal: {total_bytes / 1024 / 1024:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
