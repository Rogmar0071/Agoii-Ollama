# x/models/scripts

Helper scripts for porting and validating MLX model implementations.
None of these are required at runtime — they exist to support the
implementation/debugging workflow described in
[`../PORTING_GUIDE.md`](../PORTING_GUIDE.md).

## Available scripts

### `dump_activations.py`

Captures per-module forward outputs from a PyTorch reference
implementation (any model loadable through `transformers`) and writes
them to a `.safetensors` file. The Go-side `forward_test.go` files load
this reference via `testutil.LoadReference` and compare it position by
position against the MLX implementation's outputs.

```
.venv/bin/python3 x/models/scripts/dump_activations.py \
    --model models/MyOrg/MyModel-Base \
    --model-class MyModelForCausalLM
```

See the script's `--help` for the full flag list, including filter
patterns for capturing only a subset of submodules and a
`--transformers-path` override for using a custom `transformers` source
checkout.
