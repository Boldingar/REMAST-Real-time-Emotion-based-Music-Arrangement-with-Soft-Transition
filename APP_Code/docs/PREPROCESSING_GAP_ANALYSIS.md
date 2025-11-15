# Preprocessing Gap Analysis: Paper vs Code

## Critical Finding

**The `data_preprocess.py` file does NOT implement the full pipeline described in Chapter 4.**

It only handles the **final conversion step** (text files → `.npz`). You need to implement **steps 1-7** yourself first.

## Paper's 7-Step Pipeline vs Code Implementation

| Step                         | Paper Description                                         | Code Implementation                           | Status            |
| ---------------------------- | --------------------------------------------------------- | --------------------------------------------- | ----------------- |
| **1. Audio-MIDI Conversion** | Onsets & Frames, Harvest method                           | ❌ Not implemented                            | **MISSING**       |
| **2. Align Labels**          | Match emotion timestamps with BPM                         | ❌ Not implemented                            | **MISSING**       |
| **3. Data Screen**           | Keep 4/4, 2/4; Remove <4 bars; Remove poor transcriptions | ⚠️ Partial (only checks negative values, NaN) | **INCOMPLETE**    |
| **4. Cut 4-Bar Pieces**      | Split MIDI into 4-bar segments                            | ❌ Not implemented                            | **MISSING**       |
| **5. Melody Extraction**     | Quantize to 16th notes; Downsample to quarter notes       | ✅ Expected format matches                    | **EXPECTS INPUT** |
| **6. Harmony Extraction**    | Extract chords at quarter note intervals                  | ✅ Expected format matches                    | **EXPECTS INPUT** |
| **7. Emotion Mapping**       | Normalize PMEmo, EMOPIA, Soundtracks                      | ⚠️ Partial (handles NaN only)                 | **INCOMPLETE**    |
| **8. Text → NPZ**            | Convert processed text to training format                 | ✅ Fully implemented                          | **COMPLETE**      |

## What `data_preprocess.py` Actually Needs

### Input Required:

- ✅ **Text files** (`.txt`) in pipe-separated format
- ✅ Already **cut into 4-bar pieces**
- ✅ Already **extracted** (melody, harmony, keys)
- ✅ Already **aligned** (emotions with music)
- ✅ Already **screened** (4/4, 2/4 time signatures, ≥4 bars)
- ✅ Already **normalized** (emotions in correct V-A range)

### Input Format:

```
(VA, duration)|(key, duration)|[melody_low]|[(note, duration)]|[chord]|terminate|music_features
```

**Example:**

```
[(A.MAJOR,24),(d.minor,8),...]|[69,69,69,...]|[(69,44),(68,4),...]|[[48,50,53,57],...]|[36,76,164]|[[44, 4, 12, 4, 48, 16, ...], [(-43.53, 32), ...], [(40, -3, -1), ...], [0, 0, 0, 0, (0, 0)]]
```

## What Your Datasets Currently Are

Based on the images, you have **raw datasets** in various formats:

| Dataset     | Format (from paper) | What You Have         |
| ----------- | ------------------- | --------------------- |
| Theorytab   | XML                 | ✅ Raw XML files      |
| Wikifornia  | MusicXML            | ✅ Raw MusicXML files |
| Nottingham  | MIDI                | ✅ Raw MIDI files     |
| àiSong      | Text                | ✅ Raw text files     |
| PMEmo       | Audio (voice)       | ✅ Raw audio files    |
| EmoMusic    | Audio (voice)       | ❓ Need to check      |
| DEAM        | Audio (voice)       | ✅ Raw audio files    |
| VGMIDI      | MIDI                | ✅ Raw MIDI files     |
| C-WCMED     | Audio               | ✅ Raw audio files    |
| EMOPIA      | MIDI                | ✅ Raw MIDI files     |
| Soundtracks | Audio               | ✅ Raw audio files    |

## The Gap: What's Missing

### For Audio Datasets (PMEmo, EmoMusic, DEAM, C-WCMED, Soundtracks):

1. ❌ **Audio-to-MIDI conversion** (Onsets & Frames, Harvest)
2. ❌ **Voice pitch extraction** (for vocal tracks)
3. ❌ **Track merging and deduplication**

### For All Datasets:

4. ❌ **Data screening**:
   - Check time signatures (keep only 4/4, 2/4)
   - Remove clips <4 bars
   - Remove poor transcriptions
5. ❌ **Cutting into 4-bar pieces**
6. ❌ **Melody extraction**:
   - Quantize to 16th notes (melody_high)
   - Downsample to quarter notes (melody_low)
7. ❌ **Harmony extraction**:
   - Extract chords at quarter note intervals
8. ❌ **Emotion alignment**:
   - Match emotion timestamps with BPM
9. ❌ **Emotion normalization**:
   - PMEmo: [0,1] → [-1,1]
   - EMOPIA: 4Q → 4 normal distributions
   - Soundtracks: 3D → 2D V-A
10. ❌ **Format conversion**:
    - Convert to pipe-separated text format

## What You Need to Do

### Option A: Find Pre-Processed Data

If the paper authors provide pre-processed text files:

1. Download them
2. Place in `dataset/enhance_cover20230318/` (or similar)
3. Run `data_preprocess.py`

### Option B: Process Raw Datasets Yourself

You need to create scripts for steps 1-7:

#### 1. Audio-to-MIDI Conversion Script

```python
# process_audio.py
# - Use Onsets & Frames for instruments
# - Use Harvest (WORLD) for vocals
# - Merge tracks and remove duplicates
```

#### 2. Data Screening Script

```python
# screen_data.py
# - Check time signatures (4/4, 2/4 only)
# - Check length (≥4 bars)
# - Check transcription quality
```

#### 3. MIDI Processing Script

```python
# process_midi.py
# - Cut into 4-bar pieces
# - Extract melody (16th note quantization)
# - Downsample melody (quarter note)
# - Extract harmony (quarter note segments)
```

#### 4. Emotion Processing Script

```python
# process_emotions.py
# - Align emotion labels with BPM
# - Normalize PMEmo [0,1] → [-1,1]
# - Convert EMOPIA 4Q format
# - Convert Soundtracks 3D → 2D
```

#### 5. Format Conversion Script

```python
# format_to_text.py
# - Convert processed data to pipe-separated text format
# - Match expected format for data_preprocess.py
```

## Verification Checklist

To check if your data is ready for `data_preprocess.py`:

- [ ] Files are in `.txt` format
- [ ] Files use pipe-separated format (`|`)
- [ ] Each line represents a 4-bar piece
- [ ] Melody is quantized to 16th notes (melody_high)
- [ ] Melody is downsampled to quarter notes (melody_low)
- [ ] Chords are sampled at quarter note intervals
- [ ] Emotions are aligned with music content
- [ ] Emotions are in [-1, 1] range (or normalized)
- [ ] Time signatures are 4/4 or 2/4
- [ ] All pieces are ≥4 bars

## Summary

### What `data_preprocess.py` Does:

✅ **Correctly implements** the final step (text → `.npz`)

### What `data_preprocess.py` Does NOT Do:

❌ **Does NOT implement** steps 1-7 from the paper

### What You Have:

✅ Raw datasets in various formats (XML, MusicXML, MIDI, Audio, Text)

### What You Need:

❌ Pre-processed text files OR scripts to process raw datasets

### Conclusion:

The preprocessing file is **correct for what it does**, but it's **only 1 out of 8 steps**. You need to implement the other 7 steps first, or obtain pre-processed data from the paper authors.

## Next Steps

1. **Check if paper authors provide pre-processed data**

   - Look for download links in paper/supplementary
   - Check paper repository/GitHub

2. **If not available, implement processing pipeline:**

   - Start with MIDI datasets (easier - skip audio conversion)
   - Implement screening, cutting, extraction
   - Then handle audio datasets

3. **Use existing tools:**

   - Onsets & Frames: https://github.com/magenta/magenta
   - WORLD vocoder: https://github.com/mmorise/World
   - MIDI processing: `mido` library in Python

4. **Test with one dataset first:**
   - Process Nottingham (MIDI, simpler)
   - Verify output format matches `test_data.txt`
   - Then scale to other datasets
