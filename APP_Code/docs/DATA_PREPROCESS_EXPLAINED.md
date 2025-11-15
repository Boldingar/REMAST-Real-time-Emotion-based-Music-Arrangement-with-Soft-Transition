# Data Preprocessing Pipeline Explained

## Overview

`data_preprocess.py` converts raw music data from text files into a NumPy `.npz` format that can be used for training. It processes both **labeled** (with emotion annotations) and **unlabeled** music data.

## Input Format

The script reads `.txt` files containing music data in a pipe-separated format:

### Labeled Data Format (7 fields):

```
(VA, duration)|(key, duration)|[melody_low]|[(note, duration)]|[chord]|terminate|music_features
```

### Unlabeled Data Format (6 fields):

```
(key, duration)|[melody_low]|[(note, duration)]|[chord]|terminate|music_features
```

**Field descriptions:**

1. **VA (Valence-Arousal)**: Emotion labels `(valence, arousal)` with duration
2. **Keys**: Musical key (e.g., `C.MAJOR`, `A.MINOR`) with duration
3. **Melody Low**: Low-resolution melody sequence
4. **Melody High**: High-resolution melody as `(note, duration)` tuples
5. **Chord**: Chord progression
6. **Terminate**: Termination flags (not used)
7. **Music Features**: Pre-extracted features (rhythm, chord color, contour, structure)

## Main Functions

### 1. `keys2list(keystr)` - Convert Keys to Reference Chords

```22:68:SongDriver2_Code/data/data_preprocess.py
def keys2list(keystr):
    def key_2_ref_chord(key):
        if key == 'C.MAJOR':
            ans = [0, 4, 7]
        elif key == 'D.MAJOR':
            ans = [2, 6, 9]
        elif key == 'E.MAJOR':
            ans = [4, 8, 11]
        elif key == 'F.MAJOR':
            ans = [5, 9, 12]
        elif key == 'G.MAJOR':
            ans = [7, 11, 14]
        elif key == 'A.MAJOR':
            ans = [9, 13, 16]
        elif key == 'B.MAJOR':
            ans = [11, 15, 18]
        elif key == 'C.MINOR':
            ans = [0, 3, 7]
        elif key == 'D.MINOR':
            ans = [2, 5, 9]
        elif key == 'E.MINOR':
            ans = [4, 7, 11]
        elif key == 'F.MINOR':
            ans = [5, 8, 12]
        elif key == 'G.MINOR':
            ans = [7, 10, 14]
        elif key == 'A.MINOR':
            ans = [9, 12, 16]
        elif key == 'B.MINOR':
            ans = [11, 14, 18]
        else:
            ans = [0, 4, 7]
        return ans
    keystr = keystr[2:-2]
    keystr = keystr.split('),(')
    keys = []
    for t in keystr:
        pair = t.split(',')
        keys.append((pair[0], int(pair[1])))
    keys_high_sampled = []
    for t in keys:
        keys_high_sampled.extend([t[0]] * t[1])
    keys_1d = keys_high_sampled[::16]
    tones = []
    for i in range(len(keys_1d)):
        tones.append(key_2_ref_chord(keys_1d[i]))
    return tones
```

**What it does:**

- Parses key strings like `((C.MAJOR,16),(A.MINOR,32))`
- Converts each key to its reference chord (tonic triad)
- Samples keys at 16-step intervals (one per chord segment)
- Returns list of reference chords (MIDI note numbers)

**Example:**

- Input: `((C.MAJOR,16),(A.MINOR,32))`
- Output: `[[0,4,7], [9,12,16]]` (C major triad, A minor triad)

### 2. `handle_music_feat(music_feat)` - Process Music Features

```70:96:SongDriver2_Code/data/data_preprocess.py
def handle_music_feat(music_feat):
    tmp_rhy_ptn = music_feat[0]
    tmp_chord_color = music_feat[1]
    tmp_contour = music_feat[2]
    tmp_struct = music_feat[3]

    rhy_ptn = np.zeros((256, ), dtype=np.bool8)
    onset = 0
    for n in tmp_rhy_ptn:
        onset += n
        rhy_ptn[onset - 1] = 1

    chord_color = []
    for t in tmp_chord_color:
        chord_color.extend([t[0]] * t[1])

    contour = []
    for c in tmp_contour:
        contour.extend(list(c))

    struct = []
    for c in tmp_struct:
        if type(c) == int:
            struct.append(c)
        else:
            struct.extend(list(c))
    return rhy_ptn, chord_color, contour, struct
```

**What it does:**

- **Rhythm Pattern**: Converts duration list to binary onset vector (256 dims)
- **Chord Color**: Expands `(color, duration)` tuples to flat list (256 dims)
- **Contour**: Flattens contour tuples to list (6 dims)
- **Structure**: Flattens structure features (6 dims)

**Example:**

- Input: `[[4,4,4,4], [(10,16), (20,16)], [(1,2,3), (4,5,6)], [1, 2, 3, 4, 5, 6]]`
- Output: Binary rhythm pattern, expanded chord colors, flattened contours/structures

### 3. `read_txt(pth, is_labeled=True)` - Read Text Files

```291:367:SongDriver2_Code/data/data_preprocess.py
def read_txt(pth, is_labeled=True):
    """
    :param pth: the path of the dataset which is saved as a txt file.
    :return:
    """
    emo_av = []
    keys = []
    melody_low = []
    melody_high = []
    chord = []
    terminate = []
    music_feat = []
    with open(pth, 'r') as f:
        for n, i in enumerate(f.readlines()):
            datas = i.strip('\n').split('|')
            if is_labeled:
                for n, d in enumerate(datas):
                    # melody high
                    if n == 3:
                        datas[n] = d.replace('),', '), ')
                    elif n == 1:
                        continue
                    else:
                        datas[n] = d.replace(',', ', ')
                dirty = False
                for m in eval(datas[2]):
                    if m < 0:
                        print('dirty: {}'.format(pth))
                        dirty = True
                        break
                if dirty:
                    continue
                # AV
                if 'NaN' in datas[0]:
                    datas[0] = datas[0].replace('NaN', '0.00')
                    print(pth)
                if '(-' in datas[3]:
                    print('shit')
                    continue
                emo_av.append(eval(datas[0]))
                keys.append(keys2list(datas[1]))
                melody_low.append(eval(datas[2]))

                melody_high.append(eval(datas[3]))
                chord.append(chord_str_to_list(datas[4]))
                # terminate.append(eval(datas[5]))
                # Music Features
                music_feat.append(eval(datas[6]))
            else:
                for n, d in enumerate(datas):
                # melody high
                    if n == 2:
                        datas[n] = d.replace('),', '), ')
                    elif n == 0:
                        continue
                    else:
                        datas[n] = d.replace(',', ', ')
                # AV
                if '(-' in datas[3]:
                    continue
                dirty = False
                for m in eval(datas[1]):
                    if m < 0:
                        print('dirty: {}'.format(pth))
                        dirty = True
                        break
                if dirty:
                    continue
                keys.append(keys2list(datas[0]))
                melody_low.append(eval(datas[1]))
                melody_high.append(eval(datas[2]))
                chord.append(chord_str_to_list(datas[3]))
                # terminate.append(datas[4])
                # Music Features
                music_feat.append(eval(datas[5]))

    return emo_av, keys, melody_low, melody_high, chord, terminate, music_feat
```

**What it does:**

- Reads text file line by line
- Splits by `|` delimiter
- Parses each field using `eval()` (converts string to Python objects)
- Handles formatting issues (spaces, NaN values, negative notes)
- Filters out "dirty" data (negative melody values, malformed entries)
- Returns parsed data structures

**Data cleaning:**

- Replaces `NaN` with `0.00` in emotion values
- Skips lines with negative melody values
- Skips lines with malformed tuples (containing `(-`)

### 4. `data2npz(root_path)` - Main Preprocessing Function

```113:289:SongDriver2_Code/data/data_preprocess.py
def data2npz(root_path):
    labeled_files = []
    unlabeled_files = []
    # build-in recursive function to search txt
    def get_all_files(file_path):
        if os.path.isdir(file_path):
            # get son folders
            files = [os.path.join(file_path, f) for f in os.listdir(file_path)]
            for f in files:
                get_all_files(f)
        elif file_path.endswith('.txt'):
            if 'unlabeled' in file_path:
                unlabeled_files.append(file_path)
            elif 'labeled' in file_path:
                labeled_files.append(file_path)
            else:
                print('Dirty File: {}'.format(file_path))
                exit(0)
    get_all_files(root_path)
    print(f'Labeled Data: {len(labeled_files)}')
    print(f'Unlabeled Data: {len(unlabeled_files)}')

    # Update Dict
    melody_vocab = {}
    chord_vocab = {}
    note_vocab = {}

    # Handle unlabeled data
    np_melody_high = []
    np_melody_low = []
    np_chord = []
    np_rhy_ptn = []
    np_chord_color = []
    np_contour = []
    np_struct = []
    np_keys = []
    for uf in tqdm(unlabeled_files):
        _, keys, melody_low, melody_high, chord, _, music_feat = read_txt(uf, False)
        # 2d-high melody to 1d
        # melody_high_1d = []
        # for melodys in melody_high:
        #     tmp = []
        #     for m in melodys:
        #         tmp.extend([m[0]] * m[1])
        #     melody_high_1d.append(tmp)
        # melody_high = melody_high_1d
        continue_flag = False
        for m in melody_low:
            melody_low_ndx = []
            for word in m:
                if word not in melody_vocab:
                    melody_vocab[word] = len(melody_vocab) + 1
                melody_low_ndx.append(melody_vocab[word])
            np_melody_low.append(melody_low_ndx)
        np_keys.extend(keys)

        for mf in music_feat:
            rhy_ptn, chord_color, contour, struct = handle_music_feat(mf)
            np_rhy_ptn.append(rhy_ptn)
            np_chord_color.append(chord_color)
            np_contour.append(contour)
            np_struct.append(struct)

        for m in melody_high:
            melody_high_ndx = np.zeros((64, ))
            for n, word in enumerate(m):
                if word not in note_vocab:
                    note_vocab[word] = len(note_vocab) + 1
                melody_high_ndx[n] = note_vocab[word]
            np_melody_high.append(melody_high_ndx)

        for c in chord:
            chord_ndx = np.zeros((16, ))
            for n, word in enumerate(c):
                if word not in chord_vocab:
                    chord_vocab[word] = len(chord_vocab) + 1
                chord_ndx[n] = chord_vocab[word]
            np_chord.append(chord_ndx)

    print(len(np_keys), len(np_melody_high))
    np.savez('dataset/enhance_unlabeled.npz', melody_low=np.array(np_melody_low),
        melody_high=np.array(np_melody_high), chord=np.array(np_chord), rhy_ptn=np.array(np_rhy_ptn),
        chord_color=np.array(np_chord_color), struct=np.array(np_struct), contour=np.array(np_contour),
        keys=np.array(np_keys))

    # Handle labeled data
    np_emotion = []
    np_melody_high = []
    np_melody_low = []
    np_chord = []
    np_rhy_ptn = []
    np_chord_color = []
    np_contour = []
    np_struct = []
    np_keys = []
    for lf in tqdm(labeled_files):
        emo_av, keys, melody_low, melody_high, chord, _, music_feat = read_txt(lf, True)
        np_keys.extend(keys)
        # Sequence Emotion
        for emo in emo_av:
            if type(emo) == tuple:
                emo = [emo]
            seq_emo = []
            for i in range(len(emo)):
                valence = emo[i][0][0]
                arousal = emo[i][0][1]
                duration = emo[i][1]
                seq_emo.extend([[valence, arousal] for _ in range(duration)])
            np_emotion.append(seq_emo)
        # music features
        for mf in music_feat:
            rhy_ptn, chord_color, contour, struct = handle_music_feat(mf)
            np_rhy_ptn.append(rhy_ptn)
            np_chord_color.append(chord_color)
            np_contour.append(contour)
            np_struct.append(struct)

        # # 2d-high melody to 1d
        # melody_high_1d = []
        # for melodys in melody_high:
        #     tmp = []
        #     for m in melodys:
        #         tmp.extend([m[0]] * m[1])
        #     melody_high_1d.append(tmp)
        # melody_high = melody_high_1d
        # To ndx
        melody_low_ndx = []
        melody_high_ndx = []
        chord_ndx = []

        for m in melody_low:
            melody_low_ndx = []
            for word in m:
                if word not in melody_vocab:
                    melody_vocab[word] = len(melody_vocab) + 1
                melody_low_ndx.append(melody_vocab[word])
            np_melody_low.append(melody_low_ndx)

        for m in melody_high:
            melody_high_ndx = np.zeros((64, ))
            for n, word in enumerate(m):
                if word not in note_vocab:
                    note_vocab[word] = len(note_vocab) + 1
                melody_high_ndx[n] = note_vocab[word]
            np_melody_high.append(melody_high_ndx)

        for c in chord:
            chord_ndx = np.zeros((16, ))
            for n, word in enumerate(c):
                if word not in chord_vocab:
                    chord_vocab[word] = len(chord_vocab) + 1
                chord_ndx[n] = chord_vocab[word]
            np_chord.append(chord_ndx)

    print(len(np_melody_high), len(np_chord))
    np.savez('dataset/enhance_labeled.npz', melody_low=np.array(np_melody_low), emotion=np.array(np_emotion),
        melody_high=np.array(np_melody_high), chord=np.array(np_chord), rhy_ptn=np.array(np_rhy_ptn),
        chord_color=np.array(np_chord_color), struct=np.array(np_struct), contour=np.array(np_contour),
        keys=np.array(np_keys))

    with open('dataset/enhance_chord_vocab.json', 'w') as f:
        chord_vocab['S'] = len(chord_vocab) + 1
        chord_vocab['E'] = chord_vocab['S'] + 1
        chord_vocab['P'] = 0
        json.dump(chord_vocab, f)

    with open('dataset/enhance_melody_vocab.json', 'w') as f:
        melody_vocab['S'] = len(melody_vocab) + 1
        melody_vocab['E'] = melody_vocab['S'] + 1
        melody_vocab['P'] = 0
        json.dump(melody_vocab, f)

    with open('dataset/enhance_notes_vocab.json', 'w') as f:
        note_vocab['S'] = len(note_vocab) + 1
        note_vocab['E'] = note_vocab['S'] + 1
        note_vocab['P'] = 0
        json.dump(note_vocab, f)
```

**What it does:**

1. **Recursively finds all `.txt` files** in `root_path`

   - Separates into `labeled_files` and `unlabeled_files` based on filename

2. **Processes unlabeled data first:**

   - Builds vocabulary dictionaries (melody, chord, note)
   - Converts symbols to integer IDs
   - Processes music features
   - Saves to `dataset/enhance_unlabeled.npz`

3. **Processes labeled data:**

   - Expands emotion sequences: `(VA, duration)` → `[[V,A], [V,A], ...]` (repeated for duration)
   - Uses same vocabularies (built from unlabeled data)
   - Saves to `dataset/enhance_labeled.npz`

4. **Saves vocabularies:**
   - `enhance_chord_vocab.json`
   - `enhance_melody_vocab.json`
   - `enhance_notes_vocab.json`
   - Adds special tokens: `S` (start), `E` (end), `P` (padding = 0)

## Output Format

### NumPy `.npz` Files

**`enhance_labeled.npz` contains:**

- `melody_low`: Low-resolution melody sequences (variable length)
- `melody_high`: High-resolution notes (64 elements, padded)
- `chord`: Chord sequences (16 elements)
- `emotion`: Valence-Arousal sequences (variable length)
- `rhy_ptn`: Rhythm patterns (256 binary values)
- `chord_color`: Chord colors (256 values)
- `contour`: Music contours (6 values)
- `struct`: Form structures (6 values)
- `keys`: Reference chords (list of 3-note lists)

**`enhance_unlabeled.npz` contains:**

- Same as above, **except** no `emotion` field

### Vocabulary JSON Files

**Format:**

```json
{
  "C": 1,
  "D": 2,
  "E": 3,
  ...
  "S": N+1,  // Start token
  "E": N+2,  // End token
  "P": 0     // Padding token
}
```

## Data Flow

```
Raw Text Files (.txt)
    ↓
read_txt() - Parse text format
    ↓
data2npz() - Convert to arrays
    ↓
Vocabulary Building - Create ID mappings
    ↓
Feature Processing - handle_music_feat()
    ↓
NumPy Arrays - Convert to numeric format
    ↓
Save .npz files + vocabularies
    ↓
Training Dataset (musicDatasetFast.py)
```

## Key Processing Steps

### 1. **Vocabulary Building**

- Creates integer IDs for all unique symbols
- Shared vocabulary across labeled and unlabeled data
- Special tokens: `S` (start), `E` (end), `P` (padding=0)

### 2. **Emotion Sequence Expansion**

```python
# Input: ((0.5, 0.8), 16)  # (VA, duration)
# Output: [[0.5, 0.8], [0.5, 0.8], ..., [0.5, 0.8]]  # 16 copies
```

### 3. **Feature Normalization**

- Rhythm: Duration list → Binary onset vector (256 dims)
- Chord Color: `(color, duration)` → Flat list (256 dims)
- Contour: Tuples → Flat list (6 dims)
- Structure: Mixed types → Flat list (6 dims)

### 4. **Sequence Padding**

- `melody_high`: Fixed to 64 elements
- `chord`: Fixed to 16 elements
- Shorter sequences are padded with zeros

## Usage

```python
# Run preprocessing
python data/data_preprocess.py

# Or call from code:
from data.data_preprocess import data2npz
data2npz("dataset/enhance_cover20230318")
```

**Expected output:**

- `dataset/enhance_labeled.npz`
- `dataset/enhance_unlabeled.npz`
- `dataset/enhance_chord_vocab.json`
- `dataset/enhance_melody_vocab.json`
- `dataset/enhance_notes_vocab.json`

## Important Notes

1. **File naming convention:**

   - Files with `'labeled'` in path → labeled data
   - Files with `'unlabeled'` in path → unlabeled data
   - Other files → Error (dirty files)

2. **Data validation:**

   - Skips negative melody values
   - Replaces `NaN` in emotions with `0.00`
   - Skips malformed entries

3. **Vocabulary consistency:**

   - Unlabeled data builds vocab first
   - Labeled data uses same vocab (ensures consistency)

4. **Feature dimensions:**
   - Rhythm pattern: 256
   - Chord color: 256
   - Contour: 6
   - Structure: 6
   - **Total: 524 features**

## Summary

The preprocessing pipeline:

1. ✅ Reads raw text files with music data
2. ✅ Parses and validates data
3. ✅ Builds vocabularies (melody, chord, note)
4. ✅ Converts symbols to integer IDs
5. ✅ Processes music features (rhythm, chord color, contour, structure)
6. ✅ Expands emotion sequences
7. ✅ Saves to NumPy `.npz` format for efficient training
8. ✅ Creates vocabulary JSON files for inference

This processed data is then used by `musicDatasetFast.py` to create PyTorch datasets for training.
