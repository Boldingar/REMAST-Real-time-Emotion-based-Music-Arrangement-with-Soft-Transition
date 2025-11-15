# labeled.npz File Structure

## Overview

The `labeled.npz` file (or `enhance_labeled.npz`) is a NumPy compressed archive containing all the preprocessed music data with emotion labels, ready for training.

## File Structure

The `.npz` file contains **9 arrays** with the following keys:

```python
{
    'melody_low':    # Low-resolution melody sequences
    'melody_high':   # High-resolution note sequences
    'chord':         # Chord sequences
    'emotion':       # Valence-Arousal emotion sequences
    'rhy_ptn':       # Rhythm patterns
    'chord_color':   # Chord color features
    'contour':       # Music contour features
    'struct':        # Form structure features
    'keys':          # Musical key reference chords
}
```

## Detailed Field Specifications

### 1. `melody_low` - Low-Resolution Melody

**Type:** `numpy.ndarray` of integers  
**Shape:** `(N, variable_length)` where N = number of samples  
**Dtype:** `int32` or `int64`  
**Content:** Integer IDs representing low-resolution melody tokens

**Example:**

```python
melody_low[0] = [1, 5, 12, 8, 3, 15, ...]  # Variable length sequence
melody_low[1] = [2, 7, 11, 9, 4, ...]      # Another sequence
```

**Notes:**

- Variable length sequences (not padded)
- Each integer is a vocabulary ID from `melody_vocab.json`
- Represents melody at lower temporal resolution

### 2. `melody_high` - High-Resolution Notes

**Type:** `numpy.ndarray` of integers  
**Shape:** `(N, 64)` - Fixed length  
**Dtype:** `int32` or `int64`  
**Content:** Integer IDs representing high-resolution note sequences

**Example:**

```python
melody_high[0] = [10, 15, 20, 18, 12, 25, ..., 0, 0, 0]  # 64 elements, padded with 0
melody_high[1] = [8, 14, 19, 17, 11, ..., 0, 0]          # 64 elements
```

**Notes:**

- Fixed length: 64 elements
- Padded with 0 if sequence is shorter
- Each integer is a vocabulary ID from `notes_vocab.json`
- Represents detailed note-level melody

### 3. `chord` - Chord Sequences

**Type:** `numpy.ndarray` of integers  
**Shape:** `(N, 16)` - Fixed length  
**Dtype:** `int32` or `int64`  
**Content:** Integer IDs representing chord sequences

**Example:**

```python
chord[0] = [5, 12, 8, 15, 3, 10, ..., 0, 0]  # 16 elements, padded with 0
chord[1] = [7, 14, 9, 16, 4, 11, ..., 0]     # 16 elements
```

**Notes:**

- Fixed length: 16 elements
- Padded with 0 if sequence is shorter
- Each integer is a vocabulary ID from `chord_vocab.json`
- Represents chord progression

### 4. `emotion` - Valence-Arousal Sequences

**Type:** `numpy.ndarray` of floats  
**Shape:** `(N, variable_length, 2)` - Variable length sequences, 2 values per timestep  
**Dtype:** `float32` or `float64`  
**Content:** `[valence, arousal]` pairs for each timestep

**Example:**

```python
emotion[0] = [
    [0.5, 0.8],   # Timestep 1: valence=0.5, arousal=0.8
    [0.5, 0.8],   # Timestep 2: same (repeated for duration)
    [0.5, 0.8],   # Timestep 3: same
    ...
    [0.7, 0.6],   # New emotion segment
    [0.7, 0.6],   # Repeated
    ...
]  # Variable length

emotion[1] = [
    [0.3, 0.9],   # Different emotion
    [0.3, 0.9],
    ...
]  # Variable length
```

**Notes:**

- Variable length sequences (different for each sample)
- Each element is `[valence, arousal]` where:
  - **Valence**: -1.0 to 1.0 (negative = sad, positive = happy)
  - **Arousal**: -1.0 to 1.0 (negative = calm, positive = excited)
- Emotion values are repeated for their duration (from original `(VA, duration)` format)
- Used for emotion-conditioned training

### 5. `rhy_ptn` - Rhythm Patterns

**Type:** `numpy.ndarray` of booleans  
**Shape:** `(N, 256)` - Fixed length  
**Dtype:** `bool8` or `bool_`  
**Content:** Binary vector marking note onsets

**Example:**

```python
rhy_ptn[0] = [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, ...]  # 256 elements
#              ↑     ↑     ↑              ↑
#           onset  onset onset         onset
```

**Notes:**

- Fixed length: 256 binary values
- `1` = note onset at this position
- `0` = no note onset
- Represents timing/rhythm information

### 6. `chord_color` - Chord Color Features

**Type:** `numpy.ndarray` of floats  
**Shape:** `(N, 256)` - Fixed length  
**Dtype:** `float32` or `float64`  
**Content:** Harmonic color/tension values

**Example:**

```python
chord_color[0] = [10.5, 10.5, 10.5, ..., 20.3, 20.3, ..., -5.2, ...]  # 256 elements
#                 ↑ repeated for duration    ↑ repeated    ↑
```

**Notes:**

- Fixed length: 256 values
- Values typically range from -100 to +100
- Negative = darker/sadder, Positive = brighter/happier
- Based on Krumhansl-Schmuckler algorithm
- Values are repeated for chord duration

### 7. `contour` - Music Contour Features

**Type:** `numpy.ndarray` of floats  
**Shape:** `(N, 6)` - Fixed length  
**Dtype:** `float32` or `float64`  
**Content:** 6 contour features

**Example:**

```python
contour[0] = [45.0, 2.5, -1.2, 78.0, 5.3, 0.8]  # 6 values
#            [chord_min, chord_trend, chord_convex,
#             melody_max, melody_trend, melody_convex]
```

**Breakdown:**

- `[0]`: Chord minimum note (lowest note in chord sequence)
- `[1]`: Chord trend (overall direction: ascending/descending)
- `[2]`: Chord convexity (curvature shape)
- `[3]`: Melody maximum note (highest note in melody)
- `[4]`: Melody trend (overall direction)
- `[5]`: Melody convexity (curvature shape)

### 8. `struct` - Form Structure Features

**Type:** `numpy.ndarray` of floats/integers  
**Shape:** `(N, 6)` - Fixed length  
**Dtype:** `float32` or `int32`  
**Content:** 6 structure features

**Example:**

```python
struct[0] = [1.0, 0.0, 1.0, 0.0, 1, 8]  # 6 values
#           [form_rhythm_sign, form_chord_sign, form_melody_sign,
#            form_zone_sign, form_rep_sign, form_rep_pos]
```

**Breakdown:**

- `[0]`: Rhythm pattern repetition (0 or 1)
- `[1]`: Chord pattern repetition (0 or 1)
- `[2]`: Melody pattern repetition (0 or 1)
- `[3]`: Transposed pattern repetition (0 or 1)
- `[4]`: Overall repetition exists (0 or 1)
- `[5]`: Position of repetition (integer)

### 9. `keys` - Musical Key Reference Chords

**Type:** `numpy.ndarray` of lists/arrays  
**Shape:** `(N, variable_length, 3)` - Variable length sequences, 3 notes per chord  
**Dtype:** `object` (contains lists) or structured array  
**Content:** Reference chords (tonic triads) for each key segment

**Example:**

```python
keys[0] = [
    [0, 4, 7],    # C major triad
    [0, 4, 7],    # C major (repeated)
    [9, 12, 16],  # A minor triad
    [9, 12, 16],  # A minor (repeated)
    ...
]  # Variable length

keys[1] = [
    [2, 6, 9],    # D major triad
    ...
]
```

**Notes:**

- Variable length sequences
- Each element is a 3-note list representing a major/minor triad
- MIDI note numbers (0-127 range)
- Represents the musical key/tonality
- Used for harmonic context

## Complete Example

Here's what a complete `labeled.npz` file looks like when loaded:

```python
import numpy as np

# Load the file
data = np.load('dataset/labeled.npz', allow_pickle=True)

# Check all keys
print(data.files)
# ['melody_low', 'melody_high', 'chord', 'emotion', 'rhy_ptn',
#  'chord_color', 'contour', 'struct', 'keys']

# Check shapes
print(f"Number of samples: {len(data['melody_low'])}")
print(f"melody_low shape: {data['melody_low'].shape}")        # (N, variable)
print(f"melody_high shape: {data['melody_high'].shape}")      # (N, 64)
print(f"chord shape: {data['chord'].shape}")                  # (N, 16)
print(f"emotion shape: {data['emotion'].shape}")              # (N, variable, 2)
print(f"rhy_ptn shape: {data['rhy_ptn'].shape}")              # (N, 256)
print(f"chord_color shape: {data['chord_color'].shape}")      # (N, 256)
print(f"contour shape: {data['contour'].shape}")              # (N, 6)
print(f"struct shape: {data['struct'].shape}")                # (N, 6)
print(f"keys shape: {data['keys'].shape}")                    # (N, variable)

# Access first sample
sample_idx = 0
print(f"\nSample {sample_idx}:")
print(f"  melody_low: {data['melody_low'][sample_idx][:10]}...")      # First 10
print(f"  melody_high: {data['melody_high'][sample_idx][:10]}...")    # First 10
print(f"  chord: {data['chord'][sample_idx]}")
print(f"  emotion: {data['emotion'][sample_idx][:5]}...")              # First 5 timesteps
print(f"  rhy_ptn: {data['rhy_ptn'][sample_idx][:20]}...")             # First 20
print(f"  chord_color: {data['chord_color'][sample_idx][:10]}...")     # First 10
print(f"  contour: {data['contour'][sample_idx]}")
print(f"  struct: {data['struct'][sample_idx]}")
print(f"  keys: {data['keys'][sample_idx][:3]}...")                    # First 3
```

## Data Alignment

**Important:** All arrays must have the **same first dimension (N)** - the number of samples. Each index corresponds to the same musical piece:

```python
# All these refer to the same musical piece:
melody_low[0]      # Low-res melody for piece 0
melody_high[0]     # High-res notes for piece 0
chord[0]           # Chords for piece 0
emotion[0]         # Emotions for piece 0
rhy_ptn[0]         # Rhythm for piece 0
chord_color[0]     # Chord colors for piece 0
contour[0]         # Contour for piece 0
struct[0]          # Structure for piece 0
keys[0]            # Keys for piece 0
```

## How It's Used in Training

From `musicDatasetFast.py`:

```python
# Load data
melody_low, melody_high, chord, contour, rhy_ptn, struct, chord_color, keys, emotion = read_npz('dataset/labeled.npz', labeled=True)

# Create dataset
dataset = AiMusicDatasetLow('dataset/labeled.npz', labeled=True)

# Get a sample
sample = dataset[0]
# Returns:
# {
#     'melody': torch.IntTensor,      # From melody_low (downsampled)
#     'note_in': torch.LongTensor,    # From melody_high (with S token)
#     'note_out': torch.LongTensor,   # From melody_high (with E token)
#     'chord_in': torch.LongTensor,   # From chord (with S token)
#     'chord_out': torch.LongTensor,  # From chord (with E token)
#     'music_feat': torch.FloatTensor, # Concatenated [rhy_ptn, chord_color, struct, contour] (524 dims)
#     'tone': torch.FloatTensor,      # From keys
#     'emotion': torch.FloatTensor    # From emotion (downsampled by step=16)
# }
```

## Creating labeled.npz

To create a `labeled.npz` file, use the preprocessing script:

```python
from data.data_preprocess import data2npz

# Process all .txt files in directory
data2npz("dataset/enhance_cover20230318")
# Creates: dataset/enhance_labeled.npz
```

Or run from command line:

```bash
cd SongDriver2_Code
python data/data_preprocess.py
```

## Validation Checklist

When creating or verifying a `labeled.npz` file, ensure:

- ✅ All 9 arrays are present
- ✅ All arrays have same first dimension (N samples)
- ✅ `melody_high` has shape `(N, 64)`
- ✅ `chord` has shape `(N, 16)`
- ✅ `rhy_ptn` has shape `(N, 256)` and dtype `bool`
- ✅ `chord_color` has shape `(N, 256)`
- ✅ `contour` has shape `(N, 6)`
- ✅ `struct` has shape `(N, 6)`
- ✅ `emotion` has shape `(N, variable, 2)` with values in [-1, 1] range
- ✅ `melody_low`, `melody_high`, `chord` contain valid vocabulary IDs (integers)
- ✅ `keys` contains lists of 3 MIDI note numbers

## Summary Table

| Field         | Shape              | Dtype           | Fixed Length | Content                  |
| ------------- | ------------------ | --------------- | ------------ | ------------------------ |
| `melody_low`  | `(N, variable)`    | `int32/64`      | ❌           | Melody vocabulary IDs    |
| `melody_high` | `(N, 64)`          | `int32/64`      | ✅           | Note vocabulary IDs      |
| `chord`       | `(N, 16)`          | `int32/64`      | ✅           | Chord vocabulary IDs     |
| `emotion`     | `(N, variable, 2)` | `float32/64`    | ❌           | [Valence, Arousal] pairs |
| `rhy_ptn`     | `(N, 256)`         | `bool8`         | ✅           | Binary onset markers     |
| `chord_color` | `(N, 256)`         | `float32/64`    | ✅           | Harmonic color values    |
| `contour`     | `(N, 6)`           | `float32/64`    | ✅           | Contour features         |
| `struct`      | `(N, 6)`           | `float32/int32` | ✅           | Structure features       |
| `keys`        | `(N, variable, 3)` | `object`        | ❌           | Reference chord triads   |

**N** = Number of training samples (must be same for all arrays)
