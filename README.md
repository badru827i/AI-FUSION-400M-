# AI-FUSION-400M

Experimental decoder-only language-model project for the AI-FUSION ecosystem. The intended direction is Bahasa Malaysia + English, structured CAD/Text-to-3D instructions, and eventual offline Android inference.

> **Current truth:** this repository contains an experimental model implementation with randomly initialized weights. It is not a trained chatbot, not an INT4 model, and not integrated into an Android app.

## 1. Function map

| Component | Responsibility | Current status |
|---|---|---|
| Token embedding | Convert token IDs into hidden vectors | Implemented |
| Position embedding | Add token-position information | Learned absolute embeddings implemented |
| Causal self-attention | Restrict attention to current and previous tokens | Implemented |
| Grouped-query attention | Share key/value heads across query heads | Implemented by repeating KV heads |
| SwiGLU FFN | Transform token representations after attention | Implemented |
| Transformer block | Combine attention, normalization, FFN and residual paths | Implemented |
| Final RMSNorm + LM head | Produce vocabulary logits | Implemented |
| Tied embeddings | Share input embedding and output projection weights | Implemented when enabled |
| Shifted next-token loss | Compare predictions with next-token labels | Implemented |
| Config validation | Reject invalid dimensions and dropout settings | Implemented |
| Tokenizer | Convert Malay/English text to stable token IDs | Not implemented |
| Dataset pipeline | Prepare licensed, deduplicated training examples | Not implemented |
| Real training loop | Train on real tokenized data and validate checkpoints | Not implemented |
| Instruction/CAD tuning | Teach chat and structured geometry output | Not implemented |
| Evaluation | Measure language and geometry quality | Not implemented |
| ONNX export | Export a trained checkpoint for runtime use | Not implemented |
| INT4 quantization | Reduce model storage and inference cost | Not implemented |
| Android runtime | Load and run the exported model on-device | Not implemented |
| Geometry engine | Validate geometry JSON and generate actual mesh/OBJ | Not implemented here |

## 2. Model architecture

The current model consists of token embeddings, learned absolute position embeddings, 28 decoder Transformer blocks in the default configuration, and a final RMSNorm plus vocabulary projection. Each block contains RMSNorm, causal grouped-query attention, RMSNorm, and a SwiGLU feed-forward network.

**Architecture note:** the previous config contained rope_theta, but the code does not implement RoPE. That unused setting has been removed. The current implementation uses learned position embeddings.

## 3. Commands

Install dependencies:

```bash
python -m venv .venv
pip install -r requirements.txt
```

Run the tiny synthetic smoke test:

```bash
python -m src.aifusion.train --config configs/model.yaml --smoke-test
```

Run unit tests:

```bash
PYTHONPATH=. pytest -q
```

Run the full-training entry point:

```bash
python -m src.aifusion.train --config configs/model.yaml
```

The last command currently constructs the model and reports that the real training pipeline is not implemented. It must not be mistaken for a training run.

## 4. Geometry output direction

src/aifusion/geometry_schema.json describes a proposed structured geometry instruction:
- units: mm, cm, or m;
- primitives: box, cylinder, sphere, cone, or mesh reference;
- component size, position, optional rotation and parent ID;
- optional symmetry flag.

This JSON schema is only a data contract. It does not generate a mesh or OBJ file. A separate deterministic geometry engine must validate dimensions, coordinate conventions, parent references, and mesh validity before export.

## 5. Dataset rules

The proposed input is UTF-8 JSONL with one non-empty text field per record. Keep source/license/provenance metadata in a separate manifest. Exclude private or sensitive content, deduplicate records, split by source/document, and reserve held-out evaluation data.

See docs/DATASET.md.

## 7. Ten-agent coordinator (PAUSE mode)

The first orchestration milestone is a local persistent task queue, not ten
separate language models. The ten roles are Research, Planning, Coding,
Analysis, Testing, Security, Knowledge, CAD/3D, Optimization and Quality
Control. See docs/AGENT_RUNTIME.md.

The coordinator starts paused until the host confirms ChatGPT is online.
Tasks are saved locally while offline; active work is checkpointed and paused
on disconnect, then queued for resumption after reconnect. The host application
must provide connectivity, OAuth/API integration, worker implementations,
permission checks and tool execution. The Python module does not connect to
ChatGPT and does not store account credentials.

Run the coordinator tests with:

```bash
PYTHONPATH=. pytest -q
```


## 9. Native Android application

The repository now includes the initial Kotlin/Jetpack Compose Android app foundation, a Room-backed local task queue, and a ten-role PAUSE coordinator. This is an early scaffold, not a complete app or release APK. Chat Core, official AI connection, worker execution, shared project memory, local tool permissions, local model runtime, and comprehensive tests remain in development. See [docs/ANDROID_ARCHITECTURE.md](docs/ANDROID_ARCHITECTURE.md). The Android CI workflow checks Kotlin compilation; APK packaging is intentionally deferred until the required modules are implemented and tested.

## 10. Development stages

- [x] Initial model scaffold and synthetic forward/backward test
- [x] Model configuration aligned with implemented architecture
- [x] Component/function documentation
- [ ] Tokenizer training and versioning
- [ ] Licensed corpus collection and validation
- [ ] Real-data training and checkpointing
- [ ] Instruction/CAD tuning
- [ ] Held-out Malay, English, and geometry evaluation
- [ ] ONNX export and graph validation
- [ ] INT4 quantization and benchmark
- [ ] Android offline runtime integration

Do not start long training runs until tokenizer, dataset, validation, optimizer settings, and hardware memory requirements are measured. Never commit datasets, model checkpoints, credentials, or secrets to Git.
