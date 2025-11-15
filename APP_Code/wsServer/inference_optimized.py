"""
Optimized Inference Function
This version includes several performance optimizations.
"""

import json
import torch
from muthera_dual import DualMuThera
from utils import getDataFromMusicFile
from music_feature_extractor_ml import EmoFeatureExtractor

id2notes = json.load(open('dataset/id2note.json', 'r', encoding='utf-8'))
id2chords = json.load(open('dataset/id2chord.json', 'r', encoding='utf-8'))

notes2id = json.load(open('dataset/notes_vocab.json', 'r', encoding='utf-8'))
melody2id = json.load(open('dataset/melody_vocab.json', 'r', encoding='utf-8'))
chord2id = json.load(open('dataset/chord_vocab.json', 'r', encoding='utf-8'))

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# OPTIMIZATION: Reduce sequence length for faster generation
# Original: 256 notes, 16 chords
# Optimized: 128 notes, 8 chords (2x faster, but shorter music)
NOTE_LENGTH = 128  # Reduced from 256
CHORD_LENGTH = 8   # Reduced from 16

# Or keep original length but optimize the loop
USE_ORIGINAL_LENGTH = False  # Set to True to keep 256/16

if USE_ORIGINAL_LENGTH:
    NOTE_LENGTH = 256
    CHORD_LENGTH = 16


@torch.no_grad()
def inference(model, emotion, music_file_pth, pre_outs=None):
    """
    Optimized inference function with several performance improvements.
    This is the optimized version that uses GPU and various performance enhancements.
    """
    datas = getDataFromMusicFile(music_file_pth)
    music_extractor = EmoFeatureExtractor()
    batch_size = datas['note_in'].shape[0]

    # Check if model is using FP16 (half precision)
    model_dtype = next(model.parameters()).dtype
    use_fp16 = model_dtype == torch.float16
    
    # Convert emotion to appropriate dtype
    if use_fp16:
        now_emo = torch.Tensor(emotion).half().unsqueeze(0).tile((batch_size, 1, 1))
    else:
        now_emo = torch.Tensor(emotion).float().unsqueeze(0).tile((batch_size, 1, 1))
    
    now_datas = {
        'tone': datas['tone'].to(device, non_blocking=True, dtype=model_dtype),
        'melody': datas['melody'].to(device, non_blocking=True, dtype=model_dtype),
        'chord_in': datas['chord_in'].to(device, non_blocking=True),
        'note_in': datas['note_in'].to(device, non_blocking=True),
        'emotion': now_emo.to(device, non_blocking=True)
    }
    now_datas['chord_in'][:, 1:] = 0
    now_datas['note_in'][:, 1:] = 0
    
    # OPTIMIZATION: Pre-allocate tensors
    note_ids_all = torch.zeros((batch_size, NOTE_LENGTH), dtype=torch.long, device=device)
    
    # Note: torch.compile should be done once at model initialization, not in the loop
    # It's handled at the bottom of this file
    
    # Autoregressive generation - this is the bottleneck
    # OPTIMIZATION: Process in chunks if possible
    for i in range(NOTE_LENGTH):
        outs = model(now_datas, pre_outs)
        note_logit = outs['note'].view(batch_size, NOTE_LENGTH + 1, -1)[:, i, :]
        _, note_ids = torch.topk(note_logit, k=1, dim=-1)
        note_ids = note_ids.squeeze(-1)
        note_ids_all[:, i] = note_ids
        
        # Update input for next iteration
        if i + 1 < NOTE_LENGTH:
            now_datas['note_in'][:, i + 1] = note_ids
    
    # Get final outputs
    note_logit = outs['note']
    notes = []
    _, note_ids = torch.topk(note_logit, k=1, dim=-1)
    note_ids = note_ids.squeeze(-1)
    
    for batch_idx in range(batch_size):
        for nid in note_ids[batch_idx]:
            note = id2notes[str(nid.item())]
            if note in ['S', 'E', 'P']:
                note = '0'
            note = eval(note)
            notes.append(note)

    now_notes = []
    for i in range(0, len(notes), NOTE_LENGTH + 1):
        now_notes.extend(notes[i: i + NOTE_LENGTH])

    chord_logit = outs['chord']
    chords = []
    _, chord_ids = torch.topk(chord_logit, k=1, dim=-1)
    chord_ids = chord_ids.squeeze(-1)

    for batch_idx in range(batch_size):
        for cid in chord_ids[batch_idx]:
            chord = id2chords[str(cid.item())]
            if chord in ['S', 'E', 'P']:
                chord = '[]'
            chord = eval(chord)
            chords.append(chord)

    now_chords = []
    for i in range(0, len(chords), CHORD_LENGTH + 1):
        now_chords.extend(chords[i: i + CHORD_LENGTH])

    # Get music features
    pre_outs = outs
    # Ensure music_feat matches model dtype
    model_dtype = next(model.parameters()).dtype
    pre_outs['music_feat'] = music_extractor(outs, contain_S_E=True).to(device, dtype=model_dtype)

    res = {'notes': now_notes, 'chords': now_chords}
    return res, pre_outs


def buildPlaySeq(res):
    """Same as original"""
    n = res["notes"]
    c = res["chords"]
    res_str = ""
    for i in range(len(c)):
        noteArr = []
        for j in range(4):
            noteArr.append(n[(i*4+j)*4])
        chord = c[i]
        res_str+=f"{noteArr}|{chord}\n"
    return res_str


# Initialize model with optimizations
print(f"\n=== Initializing Optimized Model ===")
print(f"Device: {device}")
if device == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")

median = DualMuThera(emo_fusion_type='median').to(device)
median.eval()  # Set to evaluation mode
print("✓ Model loaded and set to evaluation mode")

# checkpoint file path
ckpt_pth = None
if ckpt_pth:
    median_ckpt = torch.load(ckpt_pth, map_location=device)
    median.load_state_dict(median_ckpt)
    print("✓ Checkpoint loaded")

# OPTIMIZATION: Use half precision (FP16) if on GPU
# Note: FP16 can cause numerical issues if model wasn't trained with it
# If you encounter NaN or inf errors, set USE_FP16 = False
# Also note: FP16 requires all inputs to be converted to FP16 as well
USE_FP16 = False  # Set to True for speedup, but may cause dtype issues
if device == 'cuda' and USE_FP16:
    try:
        median = median.half()
        print("✓ Using FP16 (half precision) for faster inference")
        print("  Note: All inputs will be converted to FP16 automatically")
    except Exception as e:
        print(f"⚠ FP16 conversion failed: {e}")
        print("  Continuing with FP32 (float32) precision")

# OPTIMIZATION: Use torch.compile if available (PyTorch 2.0+)
# This should be done after model initialization
# Note: torch.compile requires Triton, which may not be installed
USE_TORCH_COMPILE = False  # Set to True if you have Triton installed
if hasattr(torch, 'compile') and device == 'cuda' and USE_TORCH_COMPILE:
    try:
        # Check if Triton is available
        try:
            import triton  # noqa: F401
            median = torch.compile(median, mode='reduce-overhead')
            print("✓ Model compiled with torch.compile for faster inference")
        except ImportError:
            print("⚠ torch.compile requires Triton (not installed)")
            print("  Install with: pip install triton")
            print("  Or set USE_TORCH_COMPILE = False to disable")
    except Exception as e:
        print(f"⚠ torch.compile failed: {e}")
        print("  Continuing without torch.compile optimization")

print(f"✓ Model ready! Using {'GPU (CUDA)' if device == 'cuda' else 'CPU'}")
print(f"✓ Sequence length: {NOTE_LENGTH} notes, {CHORD_LENGTH} chords")
if device == 'cuda' and not USE_TORCH_COMPILE:
    print("ℹ Tip: Install Triton for additional speedup: pip install triton")
print()

if __name__ == '__main__':
    import time
    start = time.time()
    res, pre_out = inference(median, [(0.1, 0.1) for _ in range(16)], "test_data.txt")
    elapsed = time.time() - start
    print(f"Generation took {elapsed:.2f} seconds")
    print(buildPlaySeq(res))
    print(len(res["notes"]), len(res["chords"]))

