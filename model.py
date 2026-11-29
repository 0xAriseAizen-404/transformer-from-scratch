import math
import torch
import torch.nn as nn

# 3.4 Model Architecture
class InputEmbeddings(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)
    
    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model) # check 3.4 in paper

# 3.5 Model Architecture
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, seq_len: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)
        # Creating a matrix of shape (seq_len, d_model)
        pos_enc = torch.zeroes(seq_len, d_model)
        # Creating a vector for indexes for sequence -> (seq_len, 1)
        positions = torch.arange(0, seq_len, dtype=torch.float).unsequeeze(1)
        # even_indices = sin(pos / 10000^(2i/d_model))
        # odd_indices = cos(pos / 10000^(2i/d_dmoel))
        # pos / 10000^(2i/d_model) = pos * 10000^-(2i/d_model)
        # a^x = e^(x * log(a)) => 10000 ^ (-2i/d_model) = exp(-2i/d_model * log(10000))
        div_term_2i = torch.exp(-math.log(10000.0) * torch.arange(0, d_model, 2).float() / self.d_model)
        # Applying sin and cos for even and odd indices
        # (seq_len, d_model/2) = (seq_len, 1) * (d_model/2, )
        # By Broadcasting Rule, (seq_len, 256) == (seq_len, 1) * (1, 256) == (seq_len, 256)
        pos_enc[:, 0::2] = torch.sin(positions * div_term_2i)
        pos_enc[:, 1::2] = torch.cos(positions * div_term_2i)
        pos_enc = pos_enc.unsequeeze(0) # (1, seq_len, d_model), to broadcast the batches of X-(32, x, y)
        # To have a tensor inside a module, not as a learning parameter but you want it to be saved when you save the file, you should register it as a buffer.
        self.register_buffer('pos_enc', pos_enc)
    
    def forward(self, x):
        x = x + (self.pos_enc[:, :x.shape[1], :]).requires_grad(False)
        return self.dropout(x)

class LayerNormalization(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(d_model)) # Multiplied
        self.bias = nn.Parameter(torch.zeros(d_model)) # Addes

    def forward(self, x):
        mean = torch.mean(x, dim=-1, keepdim=True)
        var = torch.var(x, dim=-1, keepdim=True, correction=0)
        return self.alpha(x - mean) / torch.sqrt(var + self.eps) + self.bias

# 3.3 Model Architecture
class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        # max(0, x @ w1 + b1) @ w2 + b2
        self.linear_1 = nn.Linear(d_model, d_ff) # w1 and b1
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model) # w2 and b2

    def forward(self, x):
        # (batch, seq_len, d_model) -> (batch, seq_len, d_ff) -> (batch, seq_len, d_model)
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))

# 3.2 Model Architecture
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, h: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.h = h
        assert d_model % h == 0, "d_model is not divisible by h"
        self.d_k = d_model // h
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    # we can this like MultiHeadAttention.attention() - instead of any instance
    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout):
        d_k = query.shape[-1]
        # (batch, h, seq_len, d_k) @ (batch, h, d_k, seq_len) --> (batch, h, seq_len, seq_len)
        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            attention_scores.masked_fill_(mask == 0, -1e9)
        attention_scores = attention_scores.softmax(dim=-1) # (batch, h, seq_len, seq_len)
        if dropout is not None:
            attention_scores = dropout(attention_scores)
        # (batch, h, seq_len, seq_len) @ (batch, h, seq_len, d_k) --> (batch, h, seq_len, d_k)
        return (attention_scores @ value), attention_scores

    def forward(self, q, k, v, mask):
        # (batch, seq_len, d_model) --> (batch, seq_len, d_model) @ (d_model, d_model) --> (batch, seq_len, d_model)
        query = self.w_q(q)
        key = self.w_k(k)
        value = self.w_v(v)
        # d_k = d_model // h ==> d_model = h * d_k
        # (batch, seq_len, d_model) --> (batch, seq_len, h, d_k) --> (batch, h, seq_len, d_k)
        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1, 2)

        x, self.attention_scores = MultiHeadAttention.attention(query, key, value, mask, self.dropout)
        # (batch, h, seq_len, d_k) --> (batch, seq_len, h, d_k) --> (batch, seq_len, d_model)
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.d_k)
        return self.w_o(x)

class ResidualConnection(nn.Module):
    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization(d_model)
    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))

# 3.1 Model Architecture
class EncoderBlock(nn.Module):
    def __init__(self, self_attention_block: MultiHeadAttention, ffn_block: FeedForwardNetwork, d_model: int, dropout: float) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.ffn_block = ffn_block
        self.residual_connections = nn.ModuleList([ResidualConnection(d_model, dropout) for _ in range(2)])
    def forward(self, x, enc_mask):
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, enc_mask))
        x = self.residual_connections[1](x, self.ffn_block)
        return x

# 3.1 Model Architecture
class EncoderStack(nn.Module):
    def __init__(self, d_model: int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(d_model)
    def forward(self, x, enc_mask):
        for layer in self.layers:
            x = layer(x, enc_mask)
        return self.norm(x)

# 3.1 Model Architecture
class DecoderBlock(nn.Module):
    def __init__(self, self_attention_block: MultiHeadAttention, cross_attention_block: MultiHeadAttention, ffn_block: FeedForwardNetwork, d_model: int, dropout: float) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.ffn_block = ffn_block
        self.residual_connections = nn.ModuleList([ResidualConnection(d_model, dropout) for _ in range(3)])
    def forward(self, x, encoder_output, enc_mask, dec_mask):
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, dec_mask))
        # query -> decoder_state && key, value -> encoder_states
        # - Query: What information am I looking for?
        # - Key: What information do I contain?
        # - Value: What information do I provide?
        x = self.residual_connections[1](x, lambda x: self.cross_attention_block(x, encoder_output, encoder_output, enc_mask))
        x = self.residual_connections[2](x, self.ffn_block)
        return x

# 3.1 Model Architecture
class DecoderStack(nn.Module):
    def __init__(self, d_model: int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(d_model)
    def forward(self, x, encoder_output, enc_mask, dec_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, enc_mask, dec_mask)
        return self.norm(x)

# Projection of Embeddings (decoder) into Vocabulary (outputs) -> (then softmax)
class ProjectionLayer(nn.Module):
    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.projection = nn.Linear(d_model, vocab_size)
    def forward(self, x):
        # (batch, seq_len, d_model) --> (batch, seq_len, vocab_size)
        # Log_Softmax for numerical stability -> This can be taken care in CrossEntropyLoss in Training Loop
        return self.projection(x)

### Transformer
class Transformer(nn.Module):
    def __init__(self, encoder: EncoderStack, decoder: DecoderStack, enc_embed: InputEmbeddings, dec_embed: InputEmbeddings, enc_pos: PositionalEncoding, dec_pos: PositionalEncoding, projection_layer: ProjectionLayer):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.enc_embed = enc_embed
        self.dec_embed = dec_embed
        self.enc_pos = enc_pos
        self.dec_pos = dec_pos
        self.projection_layer = projection_layer
    def encode_starter(self, enc, enc_mask):
        enc = self.enc_embed(enc)
        enc = self.enc_pos(enc)
        return self.encoder(enc, enc_mask)
    def decode_starter(self, encoder_output, enc_mask, dec, dec_mask):
        dec = self.dec_embed(dec)
        dec = self.dec_pos(dec)
        return self.decoder(dec, encoder_output, enc_mask, dec_mask)
    def project(self, x):
        return self.projection_layer(x)

def build_transformer(enc_vocab_size: int, dec_vocab_size: int, enc_seq_len: int, dec_seq_len: int, d_model: int = 512, n_layers: int = 6, h: int = 8, dropout: float = 0.1, d_ff: int = 2048):
    # Creating Embedding Layers
    enc_embed = InputEmbeddings(d_model, enc_vocab_size)
    dec_embed = InputEmbeddings(d_model, dec_vocab_size)

    # Creating Positional Embeddings
    enc_pos = PositionalEncoding(d_model, enc_seq_len, dropout)
    dec_pos = PositionalEncoding(d_model, dec_seq_len, dropout)

    # Creating Encoder Blocks
    encoder_blocks = []
    for _ in range(n_layers):
        encoder_self_attention_block = MultiHeadAttention(d_model, h, dropout)
        feed_forward_block = FeedForwardNetwork(d_model, d_ff, dropout)
        encoder_block = EncoderBlock(encoder_self_attention_block, feed_forward_block, d_model, dropout)
        encoder_blocks.append(encoder_block)
    
    # Creating Decoder Blocks
    decoder_blocks = []
    for _ in range(n_layers):
        decoder_self_attention_block = MultiHeadAttention(d_model, h, dropout)
        decoder_cross_attention_block = MultiHeadAttention(d_model, h, dropout)
        feed_forward_block = FeedForwardNetwork(d_model, d_ff, dropout)
        decoder_block = DecoderBlock(decoder_self_attention_block, decoder_cross_attention_block, feed_forward_block, d_model, dropout)
        decoder_blocks.append(decoder_block)

    # Creating the Encoder and Decoder Stacks
    encoder = EncoderStack(d_model, nn.ModuleList(encoder_blocks))
    decoder = DecoderStack(d_model, nn.ModuleList(decoder_blocks))

    # Creating the Projection Layer
    projection_layer = ProjectionLayer(d_model, dec_vocab_size)

    # Creating the Transformer
    transformer = Transformer(encoder, decoder, enc_embed, dec_embed, enc_pos, dec_pos, projection_layer)

    # Initializing the parameters
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return transformer
