# Training Guide: How to Train the Music Generation Model

## Overview

The model is trained using `train.py` in the `SongDriver2_Code/` directory. This will create checkpoint files that you can then load in the inference code.

## Model Relationship

- **SongDriver2** (training code) = **DualMuThera** (inference code)
- They are the same model, just different names
- Checkpoints from training can be loaded in inference

## Training Process

### 1. Prerequisites

**Required:**

- Python with PyTorch
- CUDA GPU (recommended, training is very slow on CPU)
- Training dataset: `dataset/labeled.npz`

**Install dependencies:**

```bash
pip install torch torchvision torchaudio
pip install torchmetrics tqdm
```

### 2. Prepare Training Data

The training script expects:

- **Dataset file**: `dataset/labeled.npz`
- This is a preprocessed NumPy file containing music data with emotion labels

**If you don't have the dataset:**

- According to the README, you need to:
  1. Download emotion-labeled music datasets (see paper Chapter 4)
  2. Convert audio to MIDI using tools like Onsets & Frames, Harvest method
  3. Process the data using `data/data_preprocess.py`
  4. Create `labeled.npz` file

**Check if dataset exists:**

```bash
cd SongDriver2_Code
ls dataset/labeled.npz  # Should exist
```

### 3. Training Configuration

Edit `config_songdriver.yaml`:

```yaml
src_len: 16
tgt_len: 256
batch_size: 16
epoch: 50 # Number of training epochs
lr: 1.0e-4 # Learning rate
```

**Key parameters:**

- `epoch: 50` - Train for 50 epochs (may take hours/days)
- `batch_size: 16` - Adjust based on GPU memory
- `lr: 1.0e-4` - Learning rate (0.0001)

### 4. Run Training

```bash
cd SongDriver2_Code
python train.py
```

**What happens:**

1. Loads dataset from `dataset/labeled.npz`
2. Splits into train/test/eval sets
3. Trains the model for 50 epochs
4. Saves checkpoints after each epoch to: `modelzoo/SongDriver2median/`
5. Saves training logs to: `log/SongDriver2median/epochs.json`

### 5. Checkpoint Output

**Location:** `SongDriver2_Code/modelzoo/SongDriver2median/`

**Files created:**

- `0.ckpt` - After epoch 0
- `1.ckpt` - After epoch 1
- `2.ckpt` - After epoch 2
- ...
- `49.ckpt` - After epoch 49 (final)

**Use the latest checkpoint** (highest epoch number) for best results.

### 6. Load Checkpoint in Inference

After training, update `APP_Code/wsServer/inference.py`:

```python
# Line 177 - Change from None to your checkpoint path
ckpt_pth = "../SongDriver2_Code/modelzoo/SongDriver2median/49.ckpt"  # Use latest epoch
```

Or use absolute path:

```python
ckpt_pth = "E:/Gam3a/Grad-proj/REMAST/REMAST-Real-time-Emotion-based-Music-Arrangement-with-Soft-Transition/SongDriver2_Code/modelzoo/SongDriver2median/49.ckpt"
```

## Training Details

### Training Loop (from train.py)

1. **For each epoch:**

   - Train on training set
   - Evaluate on validation set
   - Test on test set
   - Save checkpoint: `torch.save(model.state_dict(), f'{CKPT_PATH}/{epoch}.ckpt')`

2. **Loss function:**

   - Chord loss + Note loss
   - CrossEntropyLoss for both

3. **Optimizer:**
   - Adam optimizer
   - Learning rate: 1e-4
   - Cosine annealing scheduler

### Training Time Estimates

**With GPU (CUDA):**

- Per epoch: 30-60 minutes (depends on dataset size)
- 50 epochs: 25-50 hours total

**With CPU:**

- Per epoch: 5-10 hours
- 50 epochs: 250-500 hours (10-20 days!) ⚠️

**Recommendation:** Use GPU for training!

## Quick Start Training

```bash
# 1. Navigate to training directory
cd SongDriver2_Code

# 2. Check if dataset exists
ls dataset/labeled.npz

# 3. Check GPU availability
python -c "import torch; print('CUDA:', torch.cuda.is_available())"

# 4. Start training
python train.py

# 5. Monitor progress
# Check: log/SongDriver2median/epochs.json
# Checkpoints: modelzoo/SongDriver2median/
```

## Resume Training

If training is interrupted, you can resume:

```python
# In train.py, modify the pipeline call:
pipeline(model, train_loader, eval_loader, test_loader, args,
         ckpt_pth="modelzoo/SongDriver2median/10.ckpt")  # Resume from epoch 10
```

## Monitoring Training

**Check training progress:**

```bash
# View training logs
cat log/SongDriver2median/epochs.json

# Check latest checkpoint
ls -lt modelzoo/SongDriver2median/ | head
```

**Metrics tracked:**

- `train_loss` - Training loss
- `chord_loss` - Chord prediction loss
- `note_loss` - Note prediction loss
- `test_accuracy_chord` - Chord accuracy
- `test_accuracy_note` - Note accuracy

## Troubleshooting

### "FileNotFoundError: dataset/labeled.npz"

**Problem:** Training dataset not found

**Solution:**

1. Check if file exists: `ls SongDriver2_Code/dataset/labeled.npz`
2. If missing, you need to:
   - Download/prepare training data
   - Run data preprocessing: `python data/data_preprocess.py`
   - Create `labeled.npz` file

### "CUDA out of memory"

**Problem:** GPU memory insufficient

**Solution:**

- Reduce `batch_size` in `config_songdriver.yaml` (try 8 or 4)
- Use smaller model (if configurable)

### "Training is too slow"

**Problem:** Using CPU or weak GPU

**Solution:**

- Use GPU (CUDA) - 10-50x faster
- Reduce number of epochs for testing
- Use smaller batch size if memory limited

## Expected Results

**After training:**

- Checkpoints saved in `modelzoo/SongDriver2median/`
- Training logs in `log/SongDriver2median/epochs.json`
- Model should generate coherent music when checkpoint is loaded

**Quality indicators:**

- Loss should decrease over epochs
- Test accuracy should increase
- Generated music should be coherent (not random)

## Next Steps After Training

1. **Find best checkpoint:**

   - Usually the last epoch (49.ckpt)
   - Or check `epochs.json` for lowest loss

2. **Load in inference:**

   - Update `inference.py` line 177 with checkpoint path
   - Restart server
   - Test music generation

3. **Verify it works:**
   - Generated music should be coherent
   - Should respond to emotion input
   - Should have musical structure

## Important Notes

⚠️ **Training requires:**

- Large dataset of emotion-labeled music
- Significant computational resources (GPU recommended)
- Time (hours to days depending on hardware)

⚠️ **Without trained checkpoint:**

- Model will generate random noise
- Music will be incoherent
- Cannot produce meaningful output

**Bottom line:** You MUST train the model (or obtain a trained checkpoint) for the music generation to work properly!
