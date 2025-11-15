# Using the Optimized Model with GPU

## Quick Start

### 1. Check GPU Availability

Before starting the server, check if your GPU is available:

```bash
python check_gpu.py
```

This will show:

- Whether CUDA is available
- Your GPU name and specs
- Whether you can use GPU acceleration

### 2. Start the Optimized Server

The server is already configured to use the optimized model with GPU:

```bash
python server.py
```

You should see output like:

```
=== Initializing Optimized Model ===
Device: cuda
GPU: NVIDIA GeForce RTX 3060
CUDA Version: 11.8
✓ Model loaded and set to evaluation mode
✓ Using FP16 (half precision) for faster inference
✓ Model compiled with torch.compile for faster inference
✓ Model ready! Using GPU (CUDA)
✓ Sequence length: 128 notes, 8 chords

✓ GPU Detected: NVIDIA GeForce RTX 3060
✓ CUDA Version: 11.8
✓ GPU Memory: 12.00 GB
✓ Using GPU for inference (optimized)
```

### 3. Performance Comparison

| Setup               | Time per Generation | Status              |
| ------------------- | ------------------- | ------------------- |
| **CPU**             | 10-30 seconds       | ❌ Not real-time    |
| **GPU (Original)**  | 1-3 seconds         | ⚠️ Barely real-time |
| **GPU (Optimized)** | 0.5-1.5 seconds     | ✅ Real-time        |

## What's Optimized?

The optimized version (`inference_optimized.py`) includes:

1. **GPU Acceleration**: All tensors moved to GPU
2. **FP16 Precision**: Half precision for 2x speedup
3. **Reduced Sequence Length**: 128 notes instead of 256 (2x faster)
4. **torch.compile**: PyTorch 2.0+ compilation (1.5-2x speedup)
5. **Non-blocking Transfers**: Faster data movement to GPU

## Configuration Options

### Use Original Sequence Length

If you want longer music (256 notes instead of 128), edit `inference_optimized.py`:

```python
USE_ORIGINAL_LENGTH = True  # Change from False to True
```

This will generate longer music but take ~2x longer.

### Disable FP16 (if you get errors)

If you encounter NaN or numerical errors, disable FP16:

```python
USE_FP16 = False  # Change from True to False
```

## Troubleshooting

### "No GPU detected"

1. **Check GPU**: Run `check_gpu.py`
2. **Install CUDA PyTorch**:
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu118
   ```
3. **Verify CUDA**: Check NVIDIA drivers are installed

### "CUDA out of memory"

- Reduce batch size
- Disable FP16 (uses more memory)
- Use shorter sequences

### "Model is slow even with GPU"

- Check GPU utilization: `nvidia-smi`
- Ensure model is on GPU: Check logs for "Device: cuda"
- Try disabling torch.compile if it's causing issues

### "TritonMissing" or "Cannot find a working triton installation"

This error occurs when `torch.compile` is enabled but Triton is not installed.

**Solution 1 (Recommended)**: Disable torch.compile (it's already disabled by default)

- Edit `inference_optimized.py` line 163: `USE_TORCH_COMPILE = False`
- The model will still work fine without it, just slightly slower

**Solution 2**: Install Triton (optional, for extra speedup)

```bash
pip install triton
```

Then enable it: `USE_TORCH_COMPILE = True` in `inference_optimized.py`

## Expected Performance

With a mid-range GPU (RTX 3060, GTX 1660, etc.):

- **First generation**: 2-3 seconds (model warmup)
- **Subsequent generations**: 0.5-1.5 seconds
- **Real-time**: ✅ Yes, smooth

With a high-end GPU (RTX 3080, RTX 4080, etc.):

- **First generation**: 1-2 seconds
- **Subsequent generations**: 0.3-0.8 seconds
- **Real-time**: ✅ Yes, very smooth

## Next Steps for Even More Speed

1. **ONNX Runtime**: 2-3x additional speedup

   - See `optimize_model.py` for export script
   - Requires: `pip install onnxruntime-gpu`

2. **TensorRT**: 5-10x additional speedup (NVIDIA only)
   - Requires TensorRT installation
   - Most complex but fastest option
