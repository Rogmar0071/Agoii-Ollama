# MLX Model Porting Guide

This guide walks through bringing up a new model architecture on the MLX
runner. The approach is *reference-driven*: you generate a known-good
forward-pass trace from a PyTorch implementation (typically the model's
canonical `transformers` class), implement the same forward pass in MLX,
and walk the two layer by layer until they agree. The same tooling then
measures end-to-end perplexity so you can confirm quality before shipping.

The supporting pieces are:

- **`x/models/scripts/dump_activations.py`** — captures per-submodule
  outputs from a PyTorch reference into a safetensors file.
- **`x/models/testutil`** — Go helpers for loading either a safetensors
  directory or an ollama tag, comparing tensors with sensible
  tolerances, and finding the first layer/position where MLX drifts
  from the reference.
- **`x/cmd/ppl`** — perplexity CLI for end-to-end quality validation
  against either lm-evaluation-harness or llama.cpp methodology.

## Workflow

1. **Generate Python reference** from the reference implementation:

```
.venv/bin/python3 x/models/scripts/dump_activations.py \
    --model models/<org>/<name> \
    [--model-class MyModelForCausalLM] \
    [--transformers-path path/to/custom/transformers/src]
```

Output: `/tmp/ollama_ref/<variant>/activations.safetensors`

2. **Implement the Go model** in `x/models/<name>/` following existing examples as reference.

3. **Write forward pass tests** using `testutil`. See the tolerance table
   below for which check to use where.

```go
model := testutil.LoadModelFromDir(t, testutil.ModelDir(t, "MODEL_DIR", "models/<name>"))
ref := testutil.LoadReference(t, filepath.Join(testutil.DefaultRefDir("variant"), "activations.safetensors"))

h := model.Forward(tokens, caches)
testutil.CompareArraysCosineSim(t, "final_hidden", h, ref["model.language_model.norm"], 0.999)

embed := model.EmbedTokens.Forward(tokens)
testutil.CompareArrays(t, "embed_tokens", embed, ref["model.language_model.embed_tokens"], testutil.BFloat16Tol())
```

4. **Debug layer-by-layer** when an assertion fails: walk the model
   manually, feed each layer's output and the matching reference to
   `CompareLayersPerPosition`, and use `LogDriftRanks` /
   `EarliestOutlierPosition` to localize the first divergence.

5. **Drill into sub-modules** by re-running the Python dumper with filters:

```
--filter "model.layers.5.self_attn.*" --filter "model.layers.5.mlp.*"
```

## Model Loading

`testutil.LoadModelFromDir(t, dir)` loads any registered model architecture from a directory containing a `config.json` and `*.safetensors` files. It creates a synthetic manifest and uses the standard `base.New()` factory dispatch. No model-specific loader needed.

`testutil.LoadModelByName(t, "model:tag")` loads from the ollama model store (for testing quantized/created models).

## Reference Key Naming

The Python hooks capture outputs keyed by `model.named_modules()` paths. For multimodal models, the text model is nested: `model.language_model.layers.0`. Map between these and Go struct fields manually when writing tests.

Use `--list-modules` to see all available module names:

```
.venv/bin/python3 x/models/scripts/dump_activations.py --model models/<name> --list-modules
```

## Tolerance Guidelines

| Scenario                              | Primary check         | Threshold |
|---------------------------------------|-----------------------|-----------|
| Single op (embedding, matmul, norm)   | `CompareArrays`       | `BFloat16Tol()` (atol=5e-3) |
| Single decoder layer output, BF16     | `CompareArraysCosineSim` | 0.9999 |
| Full forward pass, BF16, any depth    | `CompareArraysCosineSim` | 0.999  |
| Quantized model end-to-end            | `CompareArraysCosineSim` | 0.99   |

For anything that has been through a final per-channel scaled norm, use
cosine similarity rather than element-wise atol — element-wise diffs at
those positions are dominated by per-channel norm weights and are not a
useful bug signal. A real bug collapses cosine sim well below 0.99.

## Cache Testing

Each model has different cache strategies. Test with fresh caches for forward pass validation. For multi-step generation testing, see `x/mlxrunner/cache_test.go` for patterns: `fakeRewindableCache`, `fakeSlidingWindowCache`, `fakeRecurrentCache`.

Common cache bugs: off-by-one in offset, wrong RoPE offset with cached tokens, sliding window boundary, shared KV layer mapping.

## Common Pitfalls

- **Embedding scaling**: HuggingFace may include `sqrt(hidden_size)` scaling inside the embedding module. Check with `--list-modules` whether the embedding class name includes "Scaled".
- **RoPE conventions**: HuggingFace uses `rotate_half` (split at midpoint), MLX uses paired rotation. The `dims` parameter to `RoPEWithBase` handles partial rotation.
- **Weight prefixes**: Models use `model.`, `model.language_model.model.`, etc. The `resolveWeightPrefix` function probes the tensor map automatically.
- **Norm scale_shift**: Some norms use `1 + weight` (Gemma), others use `weight` directly. Check the reference implementation.
- **Logits comparison**: Full logits tensors are huge (vocab_size * seq_len * 4 bytes). Compare final hidden state instead, or use `--skip-logits` to reduce reference file size.
- **Array dtype in Floats()**: MLX `Floats()` only works on float32 arrays. The testutil comparison casts to float32 automatically, but if comparing manually, use `.AsType(mlx.DTypeFloat32)` first.

## Perplexity validation

After the forward pass passes the layer-by-layer comparison above, validate end-
to-end quality with the **`x/cmd/ppl`** CLI. It loads any registered MLX model
and runs perplexity on a held-out corpus:

```bash
# Default: lm-evaluation-harness wikitext task (academic standard)
go run ./x/cmd/ppl -model mymodel:base-mlx-bf16

# llama.cpp llama-perplexity compatible (GGUF community)
go run ./x/cmd/ppl -model mymodel:base-mlx-bf16 -mode llamacpp

# Load straight from a HuggingFace dir, no ollama tag needed
go run ./x/cmd/ppl -model-dir models/mymodel-Base
```

Cross-check by running the same model through `lm-eval --tasks wikitext` (for
harness mode) or `llama-perplexity` (for llamacpp mode) and confirming the
numbers agree to within ~0.5%. The framework has been validated against both
references and reproduces them exactly when the underlying MLX forward pass is
correct.

For new models you also want a small regression test in CI. See
`x/models/gemma4/perplexity_test.go` as a template — it loads the model, scores
three short synthetic documents in llamacpp mode, and asserts the result is
finite and roughly sensible. This catches gross forward-pass regressions in
`go test` without requiring corpus downloads or long runs.
