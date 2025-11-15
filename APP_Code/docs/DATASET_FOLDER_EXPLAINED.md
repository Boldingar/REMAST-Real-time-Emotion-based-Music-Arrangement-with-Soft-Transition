# Dataset Folder: Vocabulary Files Explained

## Overview

The `APP_Code/wsServer/dataset/` folder contains **vocabulary mapping files** used during **inference** (music generation). These files map between:

- **Integer IDs** (used by the model) ↔ **Musical symbols** (notes, chords, melodies)

## Files in `dataset/` Folder

### 1. `id2note.json` - Note ID to Note Mapping

**Purpose:** Converts model output (integer IDs) → actual note values (MIDI note numbers)

**Format:**

```json
{
  "1": "72",   // ID 1 → MIDI note 72 (C5)
  "2": "71",   // ID 2 → MIDI note 71 (B4)
  "3": "69",   // ID 3 → MIDI note 69 (A4)
  ...
  "111": "S",  // Start token
  "112": "E",  // End token
  "0": "P"     // Padding token
}
```

**Used in:**

- `inference.py` line 8: `id2notes = json.load(open('dataset/id2note.json', 'r'))`
- `inference_optimized.py` line 12
- `music_feature_extractor_ml.py` line 8

**Usage example:**

```python
# Model outputs integer ID: 1
# Convert to note: id2notes["1"] → "72" (MIDI note 72)
```

### 2. `id2chord.json` - Chord ID to Chord Mapping

**Purpose:** Converts model output (integer IDs) → chord representations

**Format:**

```json
{
  "1": "[0, 4, 7]",      // ID 1 → C major chord [C, E, G]
  "2": "[1, 5, 8]",      // ID 2 → C# major chord
  ...
  "17326": "[...]",      // Various chord voicings
  "S": "S",              // Start token
  "E": "E"               // End token
}
```

**Used in:**

- `inference.py` line 9: `id2chords = json.load(open('dataset/id2chord.json', 'r'))`
- `inference_optimized.py` line 13
- `music_feature_extractor_ml.py` line 11

**Usage example:**

```python
# Model outputs integer ID: 1
# Convert to chord: id2chords["1"] → "[0, 4, 7]" (C major triad)
```

### 3. `notes_vocab.json` - Note to ID Mapping (Reverse)

**Purpose:** Converts note symbols → integer IDs (for model input)

**Format:**

```json
{
  "72": 1,    // MIDI note 72 → ID 1
  "71": 2,    // MIDI note 71 → ID 2
  "69": 3,    // MIDI note 69 → ID 3
  ...
  "S": 111,   // Start token → ID 111
  "E": 112,   // End token → ID 112
  "P": 0      // Padding token → ID 0
}
```

**Used in:**

- `inference.py` line 11: `notes2id = json.load(open('dataset/notes_vocab.json', 'r'))`
- `inference_optimized.py` line 15
- `utils.py` line 13: `note_vocab = json.load(open('dataset/notes_vocab.json', 'r'))`

**Usage example:**

```python
# Input note: "72" (MIDI note 72)
# Convert to ID: notes2id["72"] → 1
# Feed ID 1 to model
```

### 4. `melody_vocab.json` - Melody to ID Mapping

**Purpose:** Converts low-resolution melody symbols → integer IDs

**Format:**

```json
{
  "C": 1,     // Melody symbol "C" → ID 1
  "D": 2,     // Melody symbol "D" → ID 2
  ...
  "S": N+1,   // Start token
  "E": N+2,   // End token
  "P": 0      // Padding token
}
```

**Used in:**

- `inference.py` line 12: `melody2id = json.load(open('dataset/melody_vocab.json', 'r'))`
- `inference_optimized.py` line 16
- `utils.py` line 11: `melody_vocab = json.load(open('dataset/melody_vocab.json', 'r'))`

**Usage example:**

```python
# Input melody symbol: "C"
# Convert to ID: melody2id["C"] → 1
# Feed ID 1 to model
```

### 5. `chord_vocab.json` - Chord to ID Mapping

**Purpose:** Converts chord representations → integer IDs

**Format:**

```json
{
  "[0, 4, 7]": 1,        // C major → ID 1
  "[1, 5, 8]": 2,        // C# major → ID 2
  ...
  "S": N+1,              // Start token
  "E": N+2,              // End token
  "P": 0                 // Padding token
}
```

**Used in:**

- `inference.py` line 13: `chord2id = json.load(open('dataset/chord_vocab.json', 'r'))`
- `inference_optimized.py` line 17
- `utils.py` line 12: `chord_vocab = json.load(open('dataset/chord_vocab.json', 'r'))`

**Usage example:**

```python
# Input chord: "[0, 4, 7]" (C major)
# Convert to ID: chord2id["[0, 4, 7]"] → 1
# Feed ID 1 to model
```

## How They're Used in Inference

### Step 1: Input Processing (`utils.py`)

When reading a music file, symbols are converted to IDs:

```python
# From utils.py
melody_vocab = json.load(open('dataset/melody_vocab.json', 'r'))
chord_vocab = json.load(open('dataset/chord_vocab.json', 'r'))
note_vocab = json.load(open('dataset/notes_vocab.json', 'r'))

# Convert melody symbols to IDs
for word in melody_low:
    melody_low_ndx.append(melody_vocab[word])  # "C" → 1

# Convert note symbols to IDs
for word in melody_high:
    melody_high_ndx[n] = note_vocab[word]  # "72" → 1

# Convert chord symbols to IDs
for word in chord:
    chord_ndx[n] = chord_vocab[word]  # "[0,4,7]" → 1
```

### Step 2: Model Inference (`inference.py`)

The model processes integer IDs and outputs integer IDs:

```python
# Model receives: integer IDs
# Model outputs: integer IDs (logits)
# Sample from logits to get integer IDs
note_ids = torch.multinomial(probs, num_samples=1)  # Returns ID like 1, 2, 3...
```

### Step 3: Output Conversion (`inference.py` - `buildPlaySeq`)

Model output IDs are converted back to musical symbols:

```python
# From inference.py buildPlaySeq function
id2notes = json.load(open('dataset/id2note.json', 'r'))
id2chords = json.load(open('dataset/id2chord.json', 'r'))

# Convert note IDs to notes
for note_id in note_ids:
    note = id2notes[str(note_id.item())]  # ID 1 → "72"
    noteArr.append(note)

# Convert chord IDs to chords
for chord_id in chord_ids:
    chord = id2chords[str(chord_id.item())]  # ID 1 → "[0, 4, 7]"
```

## Data Flow

```
Music File (text format)
    ↓
utils.py: getDataFromMusicFile()
    ↓
Convert symbols → IDs using vocabularies
    ↓
Model Input (integer IDs)
    ↓
Model Inference (generates integer IDs)
    ↓
Convert IDs → symbols using id2note/id2chord
    ↓
Output: Playable music sequence
```

## Key Differences

### Forward Mapping (Symbol → ID)

- `notes_vocab.json`: Note symbols → IDs (for input)
- `melody_vocab.json`: Melody symbols → IDs (for input)
- `chord_vocab.json`: Chord symbols → IDs (for input)

### Reverse Mapping (ID → Symbol)

- `id2note.json`: IDs → Note symbols (for output)
- `id2chord.json`: IDs → Chord symbols (for output)

**Note:** There's no `id2melody.json` because melody is only used as input (low-resolution), not generated as output.

## Relationship to Training Vocabularies

These vocabularies in `APP_Code/wsServer/dataset/` should **match** the vocabularies used during training:

- Training vocabularies: `SongDriver2_Code/dataset/enhance_*_vocab.json`
- Inference vocabularies: `APP_Code/wsServer/dataset/*_vocab.json`

**Important:** The vocabularies must be consistent between training and inference, otherwise:

- Model outputs wrong IDs
- Conversion fails
- Generated music is incorrect

## Special Tokens

All vocabularies include special tokens:

- **`S`** (Start): Marks beginning of sequence
- **`E`** (End): Marks end of sequence
- **`P`** (Padding): Used for padding shorter sequences (usually ID 0)

## File Sizes

- `id2chord.json`: ~517 KB (large - contains many chord voicings)
- `chord_vocab.json`: ~483 KB (large - reverse mapping)
- `id2note.json`: ~1.3 KB (small - only 113 note IDs)
- `notes_vocab.json`: ~1.1 KB (small)
- `melody_vocab.json`: ~1.1 KB (small)

## Usage Locations

### `inference.py`

- Lines 8-9: Load `id2note.json`, `id2chord.json` (for output conversion)
- Lines 11-13: Load `notes_vocab.json`, `melody_vocab.json`, `chord_vocab.json` (for input conversion)
- `buildPlaySeq()`: Uses `id2notes` and `id2chords` to convert model outputs

### `inference_optimized.py`

- Lines 12-17: Same as `inference.py`

### `utils.py`

- Lines 11-13: Load vocabularies for converting input music files
- `getDataFromMusicFile()`: Uses vocabularies to convert symbols to IDs

### `music_feature_extractor_ml.py`

- Lines 8, 11: Load `id2note.json`, `id2chord.json` for feature extraction

## Summary

The `dataset/` folder contains **vocabulary mapping files** that:

1. ✅ **Convert input** (musical symbols → integer IDs) for model processing
2. ✅ **Convert output** (integer IDs → musical symbols) for playable music
3. ✅ **Must match** training vocabularies for consistency
4. ✅ **Used throughout** the inference pipeline

**Without these files:**

- Model cannot process input music files
- Model outputs cannot be converted to playable music
- Inference will fail

**These are NOT training datasets** - they are vocabulary mappings used during inference to translate between human-readable music notation and the integer IDs the model uses internally.
