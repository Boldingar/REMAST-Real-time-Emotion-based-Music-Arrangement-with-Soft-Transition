# How to Load Trained Checkpoints

## Finding Your Checkpoint

After training, checkpoints are saved in:

```
SongDriver2_Code/modelzoo/SongDriver2median/
```

Files will be named:

- `0.ckpt` - After epoch 0
- `1.ckpt` - After epoch 1
- `49.ckpt` - After epoch 49 (final, if trained for 50 epochs)

**Use the highest number** (latest epoch) for best results.

## Loading Checkpoint in Inference

### Option 1: Relative Path

Edit `APP_Code/wsServer/inference.py` line 177:

```python
ckpt_pth = "../SongDriver2_Code/modelzoo/SongDriver2median/49.ckpt"
```

### Option 2: Absolute Path

```python
ckpt_pth = r"E:\Gam3a\Grad-proj\REMAST\REMAST-Real-time-Emotion-based-Music-Arrangement-with-Soft-Transition\SongDriver2_Code\modelzoo\SongDriver2median\49.ckpt"
```

### Option 3: Auto-detect Latest Checkpoint

You can also modify the code to automatically find the latest checkpoint:

```python
import os
import glob

# Auto-find latest checkpoint
ckpt_dir = "../SongDriver2_Code/modelzoo/SongDriver2median/"
if os.path.exists(ckpt_dir):
    ckpt_files = glob.glob(os.path.join(ckpt_dir, "*.ckpt"))
    if ckpt_files:
        # Get latest by epoch number
        latest_ckpt = max(ckpt_files, key=lambda x: int(os.path.basename(x).split('.')[0]))
        ckpt_pth = latest_ckpt
        print(f"✓ Auto-loaded latest checkpoint: {ckpt_pth}")
    else:
        ckpt_pth = None
else:
    ckpt_pth = None
```

## Verify Checkpoint is Loaded

When you start the server, you should see:

```
✓ Trained model weights loaded
```

If you see:

```
⚠ WARNING: No checkpoint loaded!
```

Then the checkpoint path is wrong or file doesn't exist.

## Model Compatibility

- **SongDriver2** (training) = **DualMuThera** (inference)
- They are the same model architecture
- Checkpoints from training can be directly loaded in inference

## Testing After Loading

1. Start server: `python server.py`
2. Send emotion via WebSocket
3. Check if music is coherent (not random noise)
4. If still random, checkpoint may not be loaded correctly
