# Performance Optimization Guide

## Why is Music Generation Slow?

The music generation is slow because of **autoregressive generation**:

1. **256 Sequential Forward Passes**: The model generates 256 notes one-by-one
2. **Each Pass is Expensive**: Each forward pass runs a full Transformer model
3. **No Parallelization**: Can't generate multiple notes simultaneously
4. **Hardware Dependent**: CPU is 10-50x slower than GPU

## Current Bottleneck

```python
for i in range(256):  # 256 iterations!
    outs = model(now_datas, pre_outs)  # Full model forward pass
    # ... process output ...
```

**Estimated Times:**

- **CPU**: 10-30 seconds per generation
- **GPU (CUDA)**: 1-3 seconds per generation
- **GPU + Optimizations**: 0.5-1 second per generation

## Solutions (Ranked by Impact)

### 1. **Use GPU (CUDA) - CRITICAL** ⭐⭐⭐⭐⭐

**Impact**: 10-50x speedup

```python
# Check if CUDA is available
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = model.to(device)
```

**Without GPU, real-time generation is impossible!**

### 2. **Export to ONNX Runtime** ⭐⭐⭐⭐

**Impact**: 2-3x additional speedup

ONNX Runtime is optimized C++ inference engine, much faster than PyTorch.

```bash
pip install onnxruntime-gpu  # For GPU
# or
pip install onnxruntime  # For CPU
```

See `optimize_model.py` for export script.

### 3. **Use TensorRT (NVIDIA GPUs Only)** ⭐⭐⭐⭐⭐

**Impact**: 5-10x additional speedup

TensorRT is NVIDIA's optimized inference engine. Requires:

- NVIDIA GPU
- TensorRT installation
- Model conversion

### 4. **Reduce Sequence Length** ⭐⭐⭐

**Impact**: 2x speedup (but shorter music)

```python
NOTE_LENGTH = 128  # Instead of 256
CHORD_LENGTH = 8   # Instead of 16
```

Trade-off: Shorter music sequences, but 2x faster.

### 5. **Use FP16 (Half Precision)** ⭐⭐⭐

**Impact**: 1.5-2x speedup, 2x less memory

```python
if device == 'cuda':
    model = model.half()  # Convert to FP16
```

### 6. **TorchScript Compilation** ⭐⭐

**Impact**: 1.2-1.5x speedup

```python
model = torch.jit.script(model)
```

### 7. **torch.compile (PyTorch 2.0+)** ⭐⭐⭐

**Impact**: 1.5-2x speedup

```python
model = torch.compile(model, mode='reduce-overhead')
```

## Recommended Setup for Real-Time

### Minimum Requirements:

1. **NVIDIA GPU with CUDA** (GTX 1060 or better)
2. **Use ONNX Runtime** or **TensorRT**
3. **Reduce sequence length** to 128 notes
4. **Use FP16 precision**

### Optimal Setup:

1. **NVIDIA GPU (RTX 3060 or better)**
2. **TensorRT optimization**
3. **FP16 precision**
4. **Batch processing** (if generating multiple sequences)

## Quick Start

1. **Check your hardware:**

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
```

2. **Use optimized inference:**

```python
# Replace inference.py import with:
import inference_optimized as inference
```

3. **Export to ONNX (one-time):**

```python
python optimize_model.py
```

## Expected Performance

| Setup          | Time per Generation | Real-Time? |
| -------------- | ------------------- | ---------- |
| CPU            | 10-30s              | ❌ No      |
| GPU (CUDA)     | 1-3s                | ⚠️ Maybe   |
| GPU + ONNX     | 0.5-1.5s            | ✅ Yes     |
| GPU + TensorRT | 0.2-0.5s            | ✅ Yes     |

## What is a Token?

In this music generation system:

- **Note Token**: An integer ID (0-112) representing:

  - MIDI note numbers: `72` = MIDI note 72, `64` = MIDI note 64
  - Special values: `0` = silence/rest
  - Special tokens: `S` (start), `E` (end), `P` (padding)

- **Chord Token**: An integer ID (0-17326) representing a chord combination

  - Example: `[48, 52, 55]` = C major chord

- **Melody Token**: Lower-level melody representation

The model converts tokens → embeddings → processes → outputs probabilities over vocabulary.

## Hardware Impact

**YES, hardware dramatically affects performance:**

- **CPU**: 10-30 seconds (not real-time)
- **GPU (entry-level)**: 2-5 seconds (barely real-time)
- **GPU (mid-range)**: 1-2 seconds (real-time)
- **GPU (high-end)**: 0.5-1 second (smooth real-time)

**For real-time music generation, you NEED a GPU!**
