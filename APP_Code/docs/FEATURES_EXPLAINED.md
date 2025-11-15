# Audio Features: openSMILE vs This System

## What is openSMILE?

**openSMILE** (open-source Speech and Music Interpretation by Large-space Extraction) is a toolkit for extracting audio features from speech/audio signals, commonly used for emotion recognition.

## openSMILE Features (General)

openSMILE extracts **Low-Level Descriptors (LLDs)** from audio signals:

### 1. **Energy Features**

- Signal energy
- Loudness
- RMS energy

### 2. **Spectral Features**

- **MFCCs** (Mel-Frequency Cepstral Coefficients) - 13-39 coefficients
- **Chroma features** - Pitch class distribution
- **Spectral centroid, rolloff, flux**
- **Line Spectral Pairs (LSP)**

### 3. **Prosodic Features**

- **Fundamental Frequency (F0/Pitch)**
- **Formant frequencies** (F1, F2, F3)
- **Jitter** - Pitch variation
- **Shimmer** - Amplitude variation

### 4. **Temporal Features**

- **Zero-Crossing Rate (ZCR)**
- **Temporal modulation**
- **Rhythm patterns**

### 5. **Voice Quality**

- **Harmonics-to-Noise Ratio (HNR)**
- **Voice probability**

### Statistical Functionals

openSMILE applies statistical functions to LLDs:

- Mean, std, min, max
- Skewness, kurtosis
- Percentiles (25th, 50th, 75th)
- Linear/quadratic regression coefficients

**Total features:**

- **IS13-ComParE**: ~6,000 features
- **eGeMAPS**: 88 features (minimal set)

## Does This Codebase Use openSMILE?

**No, this codebase does NOT use openSMILE.**

Instead, it uses **music-theory-based features** extracted from MIDI/music data, not raw audio.

## Features Used in This System

This system extracts **4 types of music-theory features** from generated music sequences:

### 1. **Rhythm Pattern** (256 dimensions)

```python
def get_rhythm_pattern(self):
    ret_rhy_ptn = np.zeros((256, ))
    onset = 0
    for r in self.rhythm_pattern:
        onset += r
        ret_rhy_ptn[onset - 1] = 1  # Mark note onsets
    return ret_rhy_ptn
```

**What it is:**

- Binary vector marking note onset positions
- 1 = note starts here, 0 = no note
- Captures timing/rhythm information

### 2. **Chord Color** (256 dimensions)

```python
def get_chord_color(self):
    # Calculates Krumhansl-Schmuckler (KD) distance
    # Measures harmonic relationship between chords and key
```

**What it is:**

- Harmonic color/tension of chords relative to key
- Values range from -100 to +100
- Negative = darker/sadder, Positive = brighter/happier
- Based on music theory (Krumhansl-Schmuckler algorithm)

### 3. **Music Contour** (6 dimensions)

```python
def get_music_contour(self):
    return [chord_min, chord_trend, chord_convex,
            melody_max, melody_trend, melody_convex]
```

**What it is:**

- **Chord contour** (3 dims):
  - `chord_min`: Lowest note in chord sequence
  - `chord_trend`: Overall direction (ascending/descending)
  - `chord_convex`: Curvature (convex/concave shape)
- **Melody contour** (3 dims):
  - `melody_max`: Highest note in melody
  - `melody_trend`: Overall direction
  - `melody_convex`: Curvature

### 4. **Form Structure** (6 dimensions)

```python
def get_form_structure(self):
    return [form_rhythem_sign, form_chord_sign,
            form_molody_sign, form_zone_sign,
            form_rep_sign, form_rep_pos]
```

**What it is:**

- **Repetition detection** (2 dims):
  - `form_rep_sign`: Whether repetition exists (0/1)
  - `form_rep_pos`: Position of repetition
- **Pattern matching** (4 dims):
  - `form_rhythm_sign`: Rhythm pattern repetition
  - `form_chord_sign`: Chord pattern repetition
  - `form_melody_sign`: Melody pattern repetition
  - `form_zone_sign`: Transposed pattern repetition

## Feature Comparison

| Feature Type   | openSMILE                     | This System              |
| -------------- | ----------------------------- | ------------------------ |
| **Source**     | Raw audio signal              | MIDI/music sequences     |
| **Extraction** | Signal processing             | Music theory analysis    |
| **Features**   | ~6,000 (IS13) or 88 (eGeMAPS) | 524 total (256+256+6+6)  |
| **Purpose**    | Speech/audio emotion          | Music emotion prediction |
| **Domain**     | Audio signal                  | Symbolic music           |

## Total Feature Vector

From `get_all_features()`:

```python
return torch.cat([rhy_ptn, chord_color, contour, struct], dim=-1)
```

**Dimensions:**

- Rhythm pattern: **256**
- Chord color: **256**
- Contour: **6** (3 chord + 3 melody)
- Structure: **6** (4 pattern + 2 repetition)
- **Total: 524 features**

## How Features Are Used

These features are used by `EmoModel` to predict emotion (Valence-Arousal):

```python
# From emo_model.py
music_feat = datas['music_feat']  # 524-dim vector
rhy_ptn = self.rhy_ptn_embed(music_feat[..., :256])      # First 256
chord_color = self.chord_color_embed(music_feat[..., 256:512])  # Next 256
struct_one = self.struct_embed_one(music_feat[..., 512:516])    # Next 4
struct_two = self.struct_embed_two(music_feat[..., 516:518])    # Next 2
contour_one = self.contour_embed_one(music_feat[..., 518:521])  # Next 3
contour_two = self.contour_embed_two(music_feat[..., 521:524])  # Last 3
```

## Why Music-Theory Features Instead of Audio?

1. **Symbolic representation**: Works with MIDI/note sequences, not raw audio
2. **Music-specific**: Captures musical structure (harmony, rhythm, form)
3. **Interpretable**: Features have clear musical meaning
4. **Efficient**: 524 features vs 6,000+ from openSMILE
5. **Domain-appropriate**: Better for music emotion than speech features

## Summary

- **openSMILE**: Extracts audio features from raw audio (speech/music)

  - Used for: Speech emotion recognition, audio analysis
  - Features: MFCCs, pitch, formants, energy, etc.
  - Not used in this codebase

- **This System**: Extracts music-theory features from MIDI sequences
  - Used for: Music emotion prediction
  - Features: Rhythm, chord color, contour, structure
  - 524-dimensional feature vector

**Bottom line**: This system uses music-theory-based features, not openSMILE audio features.
