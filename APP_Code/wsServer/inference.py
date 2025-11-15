import json
import os
import torch
from muthera_dual import DualMuThera
from utils import getDataFromMusicFile
from music_feature_extractor_ml import EmoFeatureExtractor

id2notes = json.load(open('dataset/id2note.json', 'r'))
id2chords = json.load(open('dataset/id2chord.json', 'r'))

notes2id = json.load(open('dataset/notes_vocab.json', 'r'))
melody2id = json.load(open('dataset/melody_vocab.json', 'r'))
chord2id = json.load(open('dataset/chord_vocab.json', 'r'))

device = 'cuda' if torch.cuda.is_available() else 'cpu'

NOTE_LENGTH = 256
CHORD_LENGTH = 16

# Generation parameters for better coherence
TEMPERATURE = 0.8  # Lower = more deterministic/coherent, Higher = more random (0.5-1.5 range)
TOP_K = 50  # Consider top K most likely tokens (0 = disabled, use all)
TOP_P = 0.9  # Nucleus sampling - consider tokens until cumulative prob reaches this (0.0-1.0)


'''
@param emotion: 长度 16的VA序列 
@param origin_music_file_pth: 音乐txt对应文件地址
@ret res: 字典包含了notes: [BatchSize * NOTE_LENGTH]和 chords: [BatchSize * CHORD_LENGTH]
@ret preouts: 用于下一次调用inferencea作为T-1时刻的信息
'''


@torch.no_grad()
def inference(model, emotion, music_file_pth, pre_outs=None):
    datas = getDataFromMusicFile(music_file_pth)
    music_extractor = EmoFeatureExtractor()
    batch_size = datas['note_in'].shape[0]

    now_emo = torch.Tensor(emotion).float().unsqueeze(
        0).tile((batch_size, 1, 1))
    now_datas = {
        'tone': datas['tone'].to(device),
        'melody': datas['melody'].to(device),
        'chord_in': datas['chord_in'].to(device),
        'note_in': datas['note_in'].to(device),
        'emotion': now_emo.to(device)
    }
    now_datas['chord_in'][:, 1:] = 0
    now_datas['note_in'][:, 1:] = 0
    # inference note with improved sampling for coherence
    for i in range(NOTE_LENGTH):
        outs = model(now_datas, pre_outs)
        note_logit = outs['note'].view(
            batch_size, NOTE_LENGTH + 1, -1)[:, i, :]
        
        # Apply temperature and sampling for better coherence
        note_logit = note_logit / TEMPERATURE
        
        # Top-K filtering
        if TOP_K > 0:
            top_k_logits, top_k_indices = torch.topk(note_logit, min(TOP_K, note_logit.size(-1)), dim=-1)
            # Create a mask to zero out non-top-k logits
            mask = torch.full_like(note_logit, float('-inf'))
            mask.scatter_(-1, top_k_indices, top_k_logits)
            note_logit = mask
        
        # Apply softmax
        probs = torch.softmax(note_logit, dim=-1)
        
        # Top-P (nucleus) sampling
        if TOP_P > 0 and TOP_P < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
            cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
            # Create mask for tokens to remove (those beyond TOP_P threshold)
            sorted_indices_to_remove = cumsum_probs > TOP_P
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False
            # Scatter sorted tensors back to original ordering
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            probs = probs.masked_fill(indices_to_remove, 0.0)
            probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-10)  # Add small epsilon to avoid division by zero
        
        # Sample from the distribution
        note_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)
        
        for n, nid in enumerate(note_ids):
            now_datas['note_in'][n, i + 1] = nid
    # res - use the final output with same sampling
    note_logit = outs['note']
    notes = []
    
    # Apply same sampling to final output
    note_logit = note_logit / TEMPERATURE
    if TOP_K > 0:
        top_k_logits, top_k_indices = torch.topk(note_logit, min(TOP_K, note_logit.size(-1)), dim=-1)
        mask = torch.full_like(note_logit, float('-inf'))
        mask.scatter_(-1, top_k_indices, top_k_logits)
        note_logit = mask
    
    probs = torch.softmax(note_logit, dim=-1)
    
    if TOP_P > 0 and TOP_P < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_indices_to_remove = cumsum_probs > TOP_P
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        probs = probs.masked_fill(indices_to_remove, 0.0)
        probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-10)
    
    note_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)
    
    for nid in note_ids:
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
    
    # Apply temperature sampling to chords as well
    chord_logit = chord_logit / TEMPERATURE
    chord_probs = torch.softmax(chord_logit, dim=-1)
    chord_ids = torch.multinomial(chord_probs, num_samples=1).squeeze(-1)

    for cid in chord_ids:
        chord = id2chords[str(cid.item())]
        if chord in ['S', 'E', 'P']:
            chord = '[]'
        chord = eval(chord)
        chords.append(chord)

    now_chords = []
    for i in range(0, len(chords), CHORD_LENGTH + 1):
        now_chords.extend(chords[i: i + CHORD_LENGTH])

    # get music features
    pre_outs = outs
    pre_outs['music_feat'] = music_extractor(outs, contain_S_E=True).to(device)

    res = {'notes': now_notes, 'chords': now_chords}
    return res, pre_outs

def buildPlaySeq(res):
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
        

median = DualMuThera(emo_fusion_type='median').to(device)
median.eval()  # Set to evaluation mode

# Print device status
if device == 'cuda':
    print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
else:
    print(f"⚠ Using CPU (GPU not available)")

print(f"✓ Generation parameters: Temperature={TEMPERATURE}, Top-K={TOP_K}, Top-P={TOP_P}")

# checkpoint file path
ckpt_pth = None
# IMPORTANT: Set ckpt_pth to your trained model checkpoint path
# Example: ckpt_pth = "path/to/your/model.pth"
if ckpt_pth:
    print(f"Loading checkpoint from: {ckpt_pth}")
    median_ckpt = torch.load(ckpt_pth, map_location=device)
    median.load_state_dict(median_ckpt)
    print("✓ Trained model weights loaded")
else:
    print("⚠ WARNING: No checkpoint loaded! Model is using random/untrained weights.")
    print("  This will produce incoherent music. Please load a trained checkpoint.")
    print("  Set ckpt_pth in inference.py to your model checkpoint path.")

if __name__ == '__main__':
    # res, pre_out = inference(median, [(0.1, 0.1) for _ in range(
    #    16)], '/Users/male/Downloads/backend/test_data.txt')
    # res, pre_out = inference(median, [(0.1, 0.1) for _ in range(
    #    16)], '/Users/male/Downloads/backend/test_data.txt', pre_out)
    res, pre_out = inference(median, [(0.1, 0.1) for _ in range(16)],"test_data.txt")
    print(buildPlaySeq(res))
    print(len(res["notes"]),len(res["chords"]))
