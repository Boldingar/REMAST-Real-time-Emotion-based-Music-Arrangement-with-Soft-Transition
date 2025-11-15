"""
Model Optimization Script for Faster Inference
This script provides several optimization techniques to speed up music generation.
"""

import torch
import torch.nn as nn
from muthera_dual import DualMuThera
import time

def optimize_model_for_inference(model, device='cuda'):
    """
    Apply various optimizations to the model for faster inference.
    """
    print("Optimizing model for inference...")
    
    # 1. Set model to evaluation mode
    model.eval()
    
    # 2. Move to device (GPU if available)
    model = model.to(device)
    
    # 3. Enable inference optimizations
    if device == 'cuda':
        # Use TensorFloat-32 for faster computation (if supported)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Enable cuDNN benchmarking for consistent input sizes
        torch.backends.cudnn.benchmark = True
        # Use mixed precision if available
        model = model.half()  # Convert to FP16 (faster, less memory)
        print("✓ Converted to FP16 (half precision)")
    
    # 4. Enable torch.jit.script for faster execution
    try:
        # Trace the model (requires example input)
        print("Attempting to compile with TorchScript...")
        # Note: This requires example inputs - you'll need to provide them
        # model = torch.jit.script(model)
        print("⚠ TorchScript compilation skipped (requires example inputs)")
    except Exception as e:
        print(f"⚠ TorchScript compilation failed: {e}")
    
    # 5. Disable gradient computation globally
    torch.set_grad_enabled(False)
    
    print("✓ Model optimization complete")
    return model


def export_to_onnx(model, example_input, output_path="model_optimized.onnx"):
    """
    Export model to ONNX format for faster inference with ONNX Runtime.
    ONNX Runtime is typically 2-3x faster than PyTorch for inference.
    """
    print(f"Exporting model to ONNX: {output_path}")
    try:
        torch.onnx.export(
            model,
            example_input,
            output_path,
            input_names=['melody', 'note_in', 'emotion'],
            output_names=['note_logits', 'chord_logits'],
            dynamic_axes={
                'melody': {0: 'batch_size'},
                'note_in': {0: 'batch_size'},
                'emotion': {0: 'batch_size'},
                'note_logits': {0: 'batch_size'},
                'chord_logits': {0: 'batch_size'}
            },
            opset_version=13,
            do_constant_folding=True,
        )
        print(f"✓ Model exported to {output_path}")
        print("  You can now use ONNX Runtime for inference (much faster!)")
        return True
    except Exception as e:
        print(f"✗ ONNX export failed: {e}")
        return False


def optimize_inference_loop():
    """
    Optimizations for the inference loop itself.
    """
    optimizations = {
        "1. Use GPU": "Ensure CUDA is available and model is on GPU",
        "2. Batch Processing": "Process multiple sequences at once if possible",
        "3. KV Cache": "Cache key-value pairs in attention (requires model modification)",
        "4. Reduce Sequence Length": "Generate shorter sequences (trade quality for speed)",
        "5. Use ONNX Runtime": "Export to ONNX and use onnxruntime (2-3x faster)",
        "6. Use TensorRT": "NVIDIA TensorRT for maximum GPU performance (5-10x faster)",
        "7. Quantization": "Use INT8 quantization (2x faster, 4x less memory)",
    }
    
    print("\n=== Inference Loop Optimizations ===")
    for key, value in optimizations.items():
        print(f"{key}: {value}")


def benchmark_model(model, example_input, device='cuda', num_runs=10):
    """
    Benchmark the model to measure performance improvements.
    """
    model.eval()
    model = model.to(device)
    
    if device == 'cuda':
        torch.cuda.synchronize()
    
    # Warmup
    for _ in range(3):
        with torch.no_grad():
            _ = model(example_input, None)
    
    if device == 'cuda':
        torch.cuda.synchronize()
    
    # Benchmark
    start_time = time.time()
    for _ in range(num_runs):
        with torch.no_grad():
            _ = model(example_input, None)
    
    if device == 'cuda':
        torch.cuda.synchronize()
    
    elapsed = time.time() - start_time
    avg_time = elapsed / num_runs
    
    print(f"\n=== Benchmark Results ===")
    print(f"Device: {device}")
    print(f"Average inference time: {avg_time*1000:.2f}ms")
    print(f"Throughput: {1/avg_time:.2f} inferences/second")
    
    return avg_time


if __name__ == "__main__":
    print("=== Model Optimization Guide ===\n")
    
    # Check device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    if device == 'cpu':
        print("⚠ WARNING: Running on CPU is very slow!")
        print("  For real-time performance, you NEED a GPU (CUDA)")
    
    # Load model
    print("\nLoading model...")
    model = DualMuThera(emo_fusion_type='median').to(device)
    
    # Apply optimizations
    model = optimize_model_for_inference(model, device)
    
    # Show optimization suggestions
    optimize_inference_loop()
    
    print("\n=== Next Steps ===")
    print("1. Ensure you have a GPU (CUDA) for real-time performance")
    print("2. Consider exporting to ONNX for 2-3x speedup")
    print("3. For maximum speed, use TensorRT (NVIDIA GPUs only)")
    print("4. Consider reducing NOTE_LENGTH from 256 to 128 for faster generation")

