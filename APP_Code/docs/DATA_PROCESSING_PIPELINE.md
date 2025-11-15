# Data Processing Pipeline: Paper vs Code

## Overview

The paper (Chapter 4) describes a **complete data processing pipeline** from raw datasets to training data. However, the `data_preprocess.py` file only handles the **final step** - it expects **already-processed text files**.

## Paper's Complete Pipeline (Chapter 4)

### Step 1: Audio-MIDI Format Conversion

**What the paper says:**

- For audio with pure instruments: Use **Onsets & Frames** method to convert to MIDI
- For audio with vocals:
  1. Use **Onsets & Frames** to extract MIDI (place on track 2)
  2. Use **Harvest method** (WORLD vocoder) to extract voice pitch (place on track 1)
  3. Remove duplicate notes between tracks

**What the code does:**

- ❌ **NOT implemented** - expects MIDI/text files already converted

### Step 2: Align Label with Content

**What the paper says:**

- Adjust emotion tag positions according to:
  - Time of emotion tags
  - BPM of MIDI
- Align emotion labels with music content

**What the code does:**

- ❌ **NOT implemented** - expects aligned data

### Step 3: Data Screen

**What the paper says:**

- Keep only 4/4 and 2/4 time signatures
- Remove clips shorter than 4 bars
- Remove poor transcription quality data
- Final counts shown in Table I reflect filtered data

**What the code does:**

- ⚠️ **Partial** - only checks for negative melody values, NaN emotions
- ❌ Does NOT check time signatures
- ❌ Does NOT check clip length (4 bars)
- ❌ Does NOT check transcription quality

### Step 4: Cut into 4-Bar Pieces

**What the paper says:**

- Cut MIDI files into pieces of **4 bars** each

**What the code does:**

- ❌ **NOT implemented** - expects already-cut pieces

### Step 5: Melody Symbol Extraction

**What the paper says:**

- Quantize melody notes to **sixteenth note** units → high-resolution melody
- Downsample melody: sample pitch every **quarter note** → low-resolution melody

**What the code expects:**

- ✅ **Matches** - expects `melody_high` (16th note resolution) and `melody_low` (quarter note resolution)

### Step 6: Harmony Symbol Extraction

**What the paper says:**

- Divide MIDI into **quarter note** segments
- Analyze notes in each segment to get harmony label
- For pre-annotated datasets: delete pieces with harmony annotations shorter than quarter note

**What the code expects:**

- ✅ **Matches** - expects chord sequences sampled at quarter note intervals

### Step 7: Emotion Mapping

**What the paper says:**

- Map 16 discrete emotions to V-A space using Russell's circumplex model
- Normalize PMEmo from [0,1] to [-1,1]
- Convert EMOPIA 4Q format to 4 normal distributions
- Convert Soundtracks 3D to 2D V-A format

**What the code does:**

- ⚠️ **Partial** - handles NaN values, but doesn't do emotion mapping/normalization
- Expects V-A values already in correct format

## What `data_preprocess.py` Actually Does

The preprocessing file **only handles the final conversion step**:

1. ✅ Reads **already-processed text files** (`.txt` format)
2. ✅ Parses pipe-separated format
3. ✅ Builds vocabularies (melody, chord, note)
4. ✅ Converts symbols to integer IDs
5. ✅ Processes music features (rhythm, chord color, contour, structure)
6. ✅ Expands emotion sequences
7. ✅ Saves to `.npz` format

**It does NOT:**

- ❌ Convert audio to MIDI
- ❌ Align emotion labels
- ❌ Screen data (time signatures, length, quality)
- ❌ Cut into 4-bar pieces
- ❌ Extract melody/harmony from MIDI
- ❌ Map/normalize emotions

## Expected Input Format

The preprocessing expects **text files** with this format:

### Labeled Data (7 fields):

```
(VA, duration)|(key, duration)|[melody_low]|[(note, duration)]|[chord]|terminate|music_features
```

**Example from `test_data.txt`:**

```
[(A.MAJOR,24),(d.minor,8),...]|[69,69,69,...]|[(69,44),(68,4),...]|[[48,50,53,57],...]|[36,76,164]|[[44, 4, 12, 4, 48, 16, ...], [(-43.53, 32), ...], [(40, -3, -1), ...], [0, 0, 0, 0, (0, 0)]]
```

**Field breakdown:**

1. **VA**: `[(valence, arousal, duration), ...]` - Emotion labels
2. **Keys**: `[(key, duration), ...]` - Musical keys
3. **Melody Low**: `[69, 69, 69, ...]` - Quarter note sampled melody (MIDI note numbers)
4. **Melody High**: `[(note, duration), ...]` - Sixteenth note melody with durations
5. **Chords**: `[[48,50,53,57], ...]` - Chord sequences (quarter note segments)
6. **Terminate**: Not used
7. **Music Features**: Pre-extracted features (rhythm, chord color, contour, structure)

## What You Need to Do

### Option 1: Use Pre-Processed Data (If Available)

If you have access to the **already-processed text files** from the paper authors:

1. Place them in a folder (e.g., `dataset/enhance_cover20230318/`)
2. Organize as:
   - Files with `'labeled'` in path → labeled data
   - Files with `'unlabeled'` in path → unlabeled data
3. Run: `python data/data_preprocess.py`

### Option 2: Process Raw Datasets Yourself

You need to implement the **missing steps** before using `data_preprocess.py`:

#### 1. Audio-to-MIDI Conversion

**For audio files:**

```python
# Install required tools
# - Onsets & Frames: https://github.com/magenta/magenta/tree/main/magenta/models/onsets_frames_transcription
# - WORLD vocoder (Harvest): https://github.com/mmorise/World

# For pure instrument audio:
onsets_frames_transcribe audio.wav output.mid

# For audio with vocals:
# Step 1: Extract MIDI (instruments)
onsets_frames_transcribe audio.wav track2.mid

# Step 2: Extract voice pitch
harvest_extract_pitch audio.wav track1.mid

# Step 3: Merge and remove duplicates
merge_midi_tracks track1.mid track2.mid output.mid
```

#### 2. Data Screening

**Filter MIDI files:**

- Keep only 4/4 and 2/4 time signatures
- Remove pieces shorter than 4 bars
- Check transcription quality (remove poor transcriptions)

**Python example:**

```python
import mido

def screen_midi_file(midi_path):
    mid = mido.MidiFile(midi_path)

    # Check time signature
    time_sig = None
    for msg in mid:
        if msg.type == 'time_signature':
            time_sig = (msg.numerator, msg.denominator)
            break

    if time_sig not in [(4, 4), (2, 4)]:
        return False  # Reject

    # Check length (4 bars minimum)
    # Calculate bars from ticks and time signature
    # ...

    return True
```

#### 3. Cut into 4-Bar Pieces

**Split MIDI files:**

```python
def cut_midi_into_4bars(midi_path, output_dir):
    mid = mido.MidiFile(midi_path)
    # Calculate 4-bar boundaries
    # Split and save each 4-bar piece
    # ...
```

#### 4. Melody & Harmony Extraction

**Extract from MIDI:**

```python
def extract_melody_harmony(midi_path):
    mid = mido.MidiFile(midi_path)

    # Extract melody track (usually track 0 or 1)
    melody_track = mid.tracks[0]

    # Quantize to 16th notes → melody_high
    melody_high = quantize_to_16th(melody_track)

    # Downsample to quarter notes → melody_low
    melody_low = downsample_to_quarter(melody_high)

    # Extract harmony from accompaniment tracks
    harmony_track = mid.tracks[1]  # or combine multiple tracks
    chords = extract_chords_quarter_note(harmony_track)

    return melody_low, melody_high, chords
```

#### 5. Emotion Mapping & Normalization

**For different datasets:**

```python
def normalize_emotions(dataset_name, emotion_data):
    if dataset_name == 'PMEmo':
        # Min-Max normalization: [0, 1] → [-1, 1]
        emotion_data = (emotion_data * 2) - 1
    elif dataset_name == 'EMOPIA':
        # Map 4Q format to 4 normal distributions
        # (0.5,0.5), (0.5,-0.5), (-0.5,0.5), (-0.5,-0.5)
        emotion_data = map_4q_to_va(emotion_data)
    elif dataset_name == 'Soundtracks':
        # Convert 3D to 2D (eliminate correlated dimension)
        emotion_data = convert_3d_to_2d(emotion_data)

    return emotion_data
```

#### 6. Format as Text Files

**Create text files in expected format:**

```python
def create_text_file(output_path, va, keys, melody_low, melody_high, chords, music_feat):
    line = f"{va}|{keys}|{melody_low}|{melody_high}|{chords}||{music_feat}\n"
    with open(output_path, 'a') as f:
        f.write(line)
```

## Datasets You Have

Based on the images, you have these dataset folders:

- ✅ **CCMED_WCMED** (C-WCMED)
- ✅ **DEAM**
- ✅ **EMOPIA** (EMΟΡΙΑ)
- ✅ **Nottingham**
- ✅ **PMEmo2019** (PMEmo)
- ✅ **Soundtracks**
- ✅ **Theorytab**
- ✅ **VGMIDI**
- ✅ **Wikifornia**

**Missing:**

- ❓ **àiSong** (may be in a different location)
- ❓ **EmoMusic** (may be in a different location)

## What Format Are Your Datasets In?

You need to check what format your datasets are in:

### Check Dataset Formats

```bash
# Check file types in each dataset folder
cd <dataset_folder>
find . -type f | head -20
```

**Expected formats from paper:**

- **Theorytab**: XML
- **Wikifornia**: MusicXML
- **Nottingham**: MIDI
- **àiSong**: Text
- **PMEmo**: Audio (voice)
- **EmoMusic**: Audio (voice)
- **DEAM**: Audio (voice)
- **VGMIDI**: MIDI
- **C-WCMED**: Audio
- **EMOPIA**: MIDI
- **Soundtracks**: Audio

## Complete Processing Workflow

```
Raw Datasets (various formats)
    ↓
[STEP 1] Audio-to-MIDI Conversion
    - Onsets & Frames (instruments)
    - Harvest method (vocals)
    ↓
[STEP 2] Align Labels with Content
    - Match emotion timestamps with BPM
    ↓
[STEP 3] Data Screening
    - Keep 4/4 and 2/4 time signatures
    - Remove <4 bar clips
    - Remove poor transcriptions
    ↓
[STEP 4] Cut into 4-Bar Pieces
    - Split MIDI files
    ↓
[STEP 5] Melody Extraction
    - Quantize to 16th notes (melody_high)
    - Downsample to quarter notes (melody_low)
    ↓
[STEP 6] Harmony Extraction
    - Extract chords at quarter note intervals
    ↓
[STEP 7] Emotion Mapping
    - Map discrete emotions to V-A
    - Normalize ranges (PMEmo, EMOPIA, Soundtracks)
    ↓
[STEP 8] Format as Text Files
    - Create .txt files in pipe-separated format
    ↓
[STEP 9] data_preprocess.py
    - Convert text files to .npz
    - Build vocabularies
    ↓
Training Dataset (labeled.npz)
```

## Summary

### What `data_preprocess.py` Does:

- ✅ Converts **already-processed text files** → `.npz` format
- ✅ Builds vocabularies
- ✅ Handles basic data cleaning (NaN, negative values)

### What `data_preprocess.py` Does NOT Do:

- ❌ Audio-to-MIDI conversion
- ❌ Data alignment
- ❌ Data screening (time signatures, length, quality)
- ❌ Cutting into 4-bar pieces
- ❌ Melody/harmony extraction from MIDI
- ❌ Emotion mapping/normalization

### What You Need:

1. **Either**: Pre-processed text files (from paper authors)
2. **Or**: Implement steps 1-7 yourself before using `data_preprocess.py`

### Your Current Situation:

- ✅ You have the raw datasets
- ❌ You need to process them through steps 1-7 first
- ✅ Then use `data_preprocess.py` for step 8

## Next Steps

1. **Check your dataset formats:**

   ```bash
   # See what file types you have
   ls DEAM/ | head
   ls VGMIDI/ | head
   ```

2. **If you have MIDI files:**

   - Skip audio conversion
   - Go to data screening and extraction

3. **If you have audio files:**

   - Need to convert to MIDI first (Onsets & Frames, Harvest)
   - Then proceed with screening and extraction

4. **Create processing scripts:**
   - Implement the missing steps
   - Generate text files in expected format
   - Then use `data_preprocess.py`

**The preprocessing file is correct for what it does, but it's only the final step of a much longer pipeline!**
