import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


def causal_mask(size):
    # A Word should only watch the previous words, not the words that comes after it, like when we do Q @ K.T, we get (seq_len, seq_len) projection matrix, here only the lower diagonal values are needed, meaning the projections of the word with previous words are only the values we need to consider.
    # That's why, we want all the values in Upper Traingle to be MASKED OUT.
    # [1 1 1]
    # [0 1 1]
    # [0 0 1]
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int)
    # [False False False]
    # [True False False]
    # [True True False]
    return mask == 0

# A PyTorch Dataset is an object that knows how to retrieve one training example and return it in the format your model needs.
# Why create a Dataset class instead of using Pandas directly?
# Because your model needs more than a row of raw text.

# Your BilingualDataset knows:
# - Where the original translation pair is.
# - Which tokenizer to use for each language.
# - How to convert text into token IDs.
# - How to add special tokens.
# - How much padding is needed.
# - How to construct attention masks.
# - How to create the decoder input and target label.

class BilingualDataset(Dataset):
    def __init__(self, dataset, tokenizer_src, tokenizer_tgt, lang_src, lang_tgt, seq_len):
        self.dataset = dataset
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.lang_src = lang_src
        self.lang_tgt = lang_tgt
        self.seq_len = seq_len

        self.src_sos = self.tokenizer_src.token_to_id('<SOS>')
        self.src_eos = self.tokenizer_src.token_to_id('<EOS>')
        self.src_pad = self.tokenizer_src.token_to_id('<PAD>')

        self.tgt_sos = self.tokenizer_tgt.token_to_id('<SOS>')
        self.tgt_eos = self.tokenizer_tgt.token_to_id('<EOS>')
        self.tgt_pad = self.tokenizer_tgt.token_to_id('<PAD>')

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index: any) -> any:
        src_tgt_pair = self.dataset[index]
        src_text = src_tgt_pair['translation'][self.lang_src]
        tgt_text = src_tgt_pair['translation'][self.lang_tgt]

        enc_input_tokens = torch.tensor(self.tokenizer_src.encode(src_text).ids, dtype=torch.int64)
        dec_input_tokens = torch.tensor(self.tokenizer_tgt.encode(tgt_text).ids, dtype=torch.int64)

        enc_pads = self.seq_len - len(enc_input_tokens) - 2 # SOS, EOS
        dec_pads = self.seq_len - len(dec_input_tokens) - 1 # SOS
        if enc_pads < 0 or dec_pads < 0:
            raise ValueError('Sentence is too long...')

        # Encoder input: <SOS> I love machine learning <EOS> <PAD> <PAD>
        # Decoder input: <SOS> J'aime l'apprentissage automatique <PAD>
        # Label: J'aime l'apprentissage automatique <EOS> <PAD>

        # SOS + SourceTokens + EOS + Padding
        encoder_input = torch.cat([
            torch.tensor([self.src_sos], dtype=torch.int64),
            enc_input_tokens,
            torch.tensor([self.src_eos], dtype=torch.int64),
            torch.full((enc_pads,), self.src_pad, dtype=torch.int64)
        ])
        # SOS + TargetTokens + Padding
        decoder_input = torch.cat([
            torch.tensor([self.tgt_sos], dtype=torch.int64),
            dec_input_tokens,
            torch.full((dec_pads,), self.tgt_pad, dtype=torch.int64)
        ])
        # TargetTokens + EOS + Padding
        label = torch.cat([
            dec_input_tokens,
            torch.tensor([self.tgt_eos], dtype=torch.int64),
            torch.full((dec_pads,), self.tgt_pad, dtype=torch.int64)
        ])

        assert encoder_input.size(0) == self.seq_len
        assert decoder_input.size(0) == self.seq_len
        assert label.size(0) == self.seq_len

        return {
            "encoder_input": encoder_input, # (seq_len)
            "decoder_input": decoder_input, # (seq_len)
            "encoder_mask": (encoder_input != self.src_pad).unsqueeze(0).unsqueeze(0).int(), # (1, 1, seq_len)
            "decoder_mask": (decoder_input != self.tgt_pad).unsqueeze(0).unsqueeze(0).int() & causal_mask(decoder_input.size(0)), # (1, seq_len) & (1, seq_len, seq_len)
            "label": label,
            "src_text": src_text,
            "tgt_text": tgt_text,
        }

"""
train_ds[0]
    |
    v
__getitem__(0)
    |
    v
Get translation pair at index 0
    |
    v
Extract English and French/Italian text
    |
    v
Tokenize both sentences
    |
    v
Add SOS / EOS / PAD
    |
    v
Construct attention masks
    |
    v
Construct decoder input and label
    |
    v
Return one dictionary
"""