import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


def casual_mask(size):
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

class BilingualDataset(Dataset):
    def __init__(self, dataset, tokenizer_src, tokenizer_tgt, lang_src, lang_tgt, seq_len):
        self.dataset = dataset
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.lang_src = lang_src
        self.lang_tgt = lang_tgt
        self.seq_len = seq_len

        self.sos_token = torch.tensor([self.tokenizer_src.token_to_id(['<SOS>'])], dtype=torch.int64)
        self.eos_token = torch.tensor([self.tokenizer_src.token_to_id(['<EOS>'])], dtype=torch.int64)
        self.pad_token = torch.tensor([self.tokenizer_src.token_to_id(['<PAD>'])], dtype=torch.int64)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index: Any) -> Any:
        src_tgt_pair = self.dataset[index]
        src_text = src_tgt_pair['translation'][self.lang_src]
        tgt_text = src_tgt_pair['translation'][self.lang_tgt]

        enc_input_tokens = torch.tensor(self.tokenizer_src.encode(src_text).ids, dtype=torch.int64)
        dec_input_tokens = torch.tensor(self.tokenizer_tgt.encode(tgt_text).ids, dtype=torch.int64)

        enc_pads = self.seq_len - len(enc_input_tokens) - 2 # SOS, EOS
        dec_pads = self.seq_len - len(dec_input_tokens) - 1 # SOS
        if enc_pads < 0 or dec_pads < 0:
            raise ValueError('Sentence is too long...')

        encoder_input = torch.cat([
            self.sos_token, 
            enc_input_tokens, 
            self.eos_token, 
            torch.tensor([self.pad_token] * enc_pads, dtype=torch.int64)
        ])
        decoder_input = torch.cat([
            self.sos_token, 
            dec_input_tokens, 
            torch.tensor([self.pad_token] * dec_pads, dtype=torch.int64)
        ])
        label = torch.cat([
            dec_input_tokens, 
            self.eos_token, 
            torch.tensor([self.pad_token] * dec_pads, dtype=torch.int64)
        ])

        assert encoder_input.size(0) == self.seq_len
        assert decoder_input.size(0) == self.seq_len
        assert label.size(0) == self.seq_len

        return {
            "encoder_input": encoder_input, # (seq_len)
            "decoder_input": decoder_input, # (seq_len)
            "encoder_mask": (encoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int(), # (1, 1, seq_len)
            "decoder_mask": (decoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int() & casual_mask(decoder_input.size(0)), # (1, seq_len) & (1, seq_len, seq_len)
            "label": label,
            "src_text": src_text,
            "tgt_text": tgt_text,
        }