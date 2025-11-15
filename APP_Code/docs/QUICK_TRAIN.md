# Quick Training Guide

## Step-by-Step Training Instructions

### 1. Check Prerequisites

```bash
cd SongDriver2_Code

# Check Python and PyTorch
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

# Check if dataset exists
python -c "import os; print('Dataset exists:', os.path.exists('dataset/labeled.npz'))"
```

### 2. Prepare Dataset (if needed)

If `dataset/labeled.npz` doesn't exist:

1. **Download emotion-labeled music datasets** (see paper references)
2. **Convert to MIDI format** (using Onsets & Frames, etc.)
3. **Preprocess data:**
   ```bash
   python data/data_preprocess.py
   ```
4. **Create `labeled.npz` file**

### 3. Configure Training

Edit `config_songdriver.yaml`:

```yaml
epoch: 50 # Number of epochs (reduce to 10 for quick test)
batch_size: 16 # Adjust if GPU memory issues
lr: 1.0e-4 # Learning rate
```

### 4. Start Training

```bash
python train.py
```

**What you'll see:**

- Progress bars for each epoch
- Training loss decreasing
- Checkpoints saved after each epoch

### 5. Find Your Checkpoint

After training completes:

```bash
# Checkpoints are saved here:
ls modelzoo/SongDriver2median/

# Latest checkpoint (highest number):
# Example: 49.ckpt (if trained for 50 epochs)
```

### 6. Use Checkpoint in Inference

Edit `APP_Code/wsServer/inference.py`:

```python
# Line 177
ckpt_pth = "../SongDriver2_Code/modelzoo/SongDriver2median/49.ckpt"
```

Or use absolute path:

```python
ckpt_pth = r"E:\Gam3a\Grad-proj\REMAST\REMAST-Real-time-Emotion-based-Music-Arrangement-with-Soft-Transition\SongDriver2_Code\modelzoo\SongDriver2median\49.ckpt"
```

## Training Time Estimates

| Hardware                 | Time per Epoch | Total (50 epochs) |
| ------------------------ | -------------- | ----------------- |
| High-end GPU (RTX 3090)  | 20-30 min      | 16-25 hours       |
| Mid-range GPU (RTX 3060) | 30-60 min      | 25-50 hours       |
| Entry GPU (GTX 1660)     | 60-90 min      | 50-75 hours       |
| CPU                      | 5-10 hours     | 250-500 hours ⚠️  |

## Quick Test Training

To test if training works (without full training):

1. **Reduce epochs:**

   ```yaml
   # config_songdriver.yaml
   epoch: 2 # Just 2 epochs for testing
   ```

2. **Run training:**

   ```bash
   python train.py
   ```

3. **Check output:**
   ```bash
   ls modelzoo/SongDriver2median/  # Should have 0.ckpt, 1.ckpt
   ```

## Troubleshooting

**"No module named 'torchmetrics'"**

```bash
pip install torchmetrics
```

**"Dataset file not found"**

- You need to create `dataset/labeled.npz` first
- See data preprocessing steps

**"CUDA out of memory"**

- Reduce `batch_size` to 8 or 4
- Edit `config_songdriver.yaml`

## After Training

1. ✅ Checkpoint saved: `modelzoo/SongDriver2median/{epoch}.ckpt`
2. ✅ Update `inference.py` with checkpoint path
3. ✅ Restart server
4. ✅ Test music generation - should be coherent now!
