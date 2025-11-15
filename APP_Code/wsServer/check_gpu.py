"""
Quick script to check GPU availability and PyTorch setup
Run this before starting the server to verify GPU is available
"""

import sys

try:
    import torch
    print("=" * 50)
    print("PyTorch GPU Check")
    print("=" * 50)
    
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"✓ GPU Detected: {torch.cuda.get_device_name(0)}")
        print(f"✓ CUDA Version: {torch.version.cuda}")
        print(f"✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        print(f"✓ GPU Count: {torch.cuda.device_count()}")
        print("\n✅ GPU is ready! You can use the optimized model.")
    else:
        print("\n⚠ WARNING: No GPU detected!")
        print("  The model will run on CPU (very slow, 10-30 seconds per generation)")
        print("  For real-time performance, you need:")
        print("  1. NVIDIA GPU with CUDA support")
        print("  2. CUDA toolkit installed")
        print("  3. PyTorch with CUDA support (pip install torch --index-url https://download.pytorch.org/whl/cu118)")
    
    print("=" * 50)
    
except ImportError:
    print("ERROR: PyTorch is not installed!")
    print("Install it with: pip install torch")
    print("For GPU support: pip install torch --index-url https://download.pytorch.org/whl/cu118")
    sys.exit(1)

