# Build LLAMA-2 from Scratch


## Table of Contents

1. [Introduction](#1-introduction)
2. [Understanding the LLaMA-2 Architecture](#llama-2-architecture)
3. [Model Configuration](#model-configuration)
4. [Rotary Positional Embeddings (RoPE)](#rope)
5. [Masked Multi-Head Attention](#masked-multi-head-attention)
   - [Scaled Dot-Product Attention](#scaled-dot-product-attention)
6. [Root Mean Square Layer Normalization (RMSNorm)](#root-mean-square-layer-normalizationrmsnorm)
7. [SiLU Activation Function](#silu-activation-layer)
8. [Transformer Block](#transformer-block)
9. [Feed-Forward Network (SwiGLU)](#feed-forward-network)
10. [Linear Output Layer](#linear-output-layer)
11. [Residual Connections](#residual-connections)
12. [Token Embeddings](#token-embeddings)
13. [Assembling the Complete LLaMA-2 Model](#assembling-the-llama-2)
14. [Data Tokenization](#data-tokenization)
   - [SentencePiece Tokenizer Implementation](#data-tokenization)




# 1. Introduction

# STAGE I

# CODING THE Llama-2 ARCHITECTURE

LLama-2 is a family of Large Language models (LLMs) developed by Meta and released in July 2023.

It is a GPT-like, and of course a Transformer-based Language model trained to understand and generate language.

Anyone who has followed my tutorial on "How to build GTP from scratch" now has a general understanding of GPT-like models and architectures which includes Llama-2.

The architecture of LLama-2 is shown below:
## LLaMA 2 Architecture

![LLaMA 2 Architecture](images/llama_arch.png)


The Llama-2 architecture consists of several major components:

1. Masked Multi-Head Attention
2. Root Mean Square Layer Normalization(RMSNorm)
3. Silu activation(better known as SwiGLU)
4. Rotary Position Embedding(RoPE)
5. Transformer Blocks
6. Feed-Forward Network
7. Linear Output Layer
8. Residual Connections (represented by the plus signs)
9. Embedding Layers (Token Embeddings and RoPE)
10. Dropout

We will implement these components one after another, starting with Rotary Position Embedding(RoPE).

All the components share this cofiguration code:
```python
CONFIG={"vocab_size":32000,
        "embed_dim":4096,
        "con_length":4096,
        "n_heads":32,
        "n_layers":32,
        "hidden_dim":11008,
        
}
```

## RoPE

RoPE stands for Rotary Positional Embedding.Unlike traditional absolute positional embeddings,LLama uses rotary position embeddings (RoPE), which enables it to capture both absolute and relative positional information simultenously.

RoPE implementation is shown below:
```python

def precompute_rope_params(head_dim, theta_base=10_000,context_length=4096):
    assert head_dim % 2 == 0, "Embedding dimension must be even"

    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2)[: (head_dim // 2)].float() / head_dim))

    positions = torch.arange(context_length)

    angles = positions.unsqueeze(1) * inv_freq.unsqueeze(0)  

    angles = torch.cat([angles, angles], dim=1)  
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    return cos, sin

def compute_rope(x, cos, sin):
    batch_size, num_heads, seq_len, head_dim = x.shape
    assert head_dim % 2 == 0, "Head dimension must be even"

    x1 = x[..., : head_dim // 2]  
    x2 = x[..., head_dim // 2 :]  

    cos = cos[:seq_len, :].unsqueeze(0).unsqueeze(0)  
    sin = sin[:seq_len, :].unsqueeze(0).unsqueeze(0)

    rotated = torch.cat((-x2, x1), dim=-1)
    x_rotated = (x * cos) + (rotated * sin)

    return x_rotated.to(dtype=x.dtype)

```


## Masked Multi-Head Attention

Masked Multi-Head Attention is a mechanism that allows a language model to learn relationships between tokens while preventing each token from attending to future tokens.

It is one of the most important components of GPT-style Transformers.

The attention formula is:

### Scaled Dot-Product Attention

The mathematical representation of the scaled dot-product attention mechanism is:

$$
Attention(Q,K,V) = softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

**Where:**
- $Q$: Query matrix
- $K$: Key matrix
- $V$: Value matrix
- $d_k$: Dimension of the key vectors
- $\sqrt{d_k}$: Scaling factor
- $softmax$: Normalizes attention scores into probabilities

This formula captures the core operation of the attention mechanism.

Below is the implementation of the masked attention mechanism:

```python

class MultiHeadAttention(nn.Module):
       def __init__(self,config):
              super().__init__()
              self.n_heads=config["n_heads"]
              self.n_out=config["embed_dim"]
              self.head_dim=self.n_out//self.n_heads
              self.dropout=nn.Dropout(config["drop_rate"])
              self.out_proj=nn.Linear(config["embed_dim"],config["embed_dim"])
              self.W_query=nn.Linear(config["embed_dim"],config["embed_dim"])
              self.W_key=nn.Linear(config["embed_dim"],config["embed_dim"])
              self.W_value=nn.Linear(config["embed_dim"],config["embed_dim"])
              self.register_buffer('mask',
                                   torch.triu(torch.ones(config["con_length"],config["con_length"]),
                                   diagonal=1))
               cos, sin = precompute_rope_params(head_dim=self.head_dim, context_length=context_length)
              self.register_buffer("cos", cos)
              self.register_buffer("sin", sin)                     

       def forward(self,x):
              batch,num_tok,tok_dim=x.shape
              query=self.W_query(x)
              key=self.W_key(x)
              value=self.W_value(x)
              key=key.view(batch, num_tok,self.n_heads,self.head_dim)
              query=query.view(batch, num_tok,self.n_heads,self.head_dim)
              value=value.view(batch, num_tok,self.n_heads,self.head_dim)
              query=query.transpose(1,2)
              key=key.transpose(1,2)
              value=value.transpose(1,2)

              keys = compute_rope(keys, self.cos, self.sin)
              queries = compute_rope(queries, self.cos, self.sin)

              att_score=query @ key.transpose(2,3)
              mask_bool=self.mask.bool()[:num_tok, :num_tok]
              att_score.masked_fill_(mask_bool,-torch.inf)
              att_weigth=torch.softmax(att_score/key.shape[-1]**0.5,dim=-1)
              att_weigth=self.dropout(att_weigth)
              context_vec=att_weigth @ value
              context_vec=context_vec.transpose(1,2)
              context_vec=context_vec.contiguous().view(batch,num_tok,self.n_out)
              output_vec=self.out_proj(context_vec)
              return output_vec

```

## Root Mean Square Layer Normalization(RMSNorm)

Layer Normalization is a technique used in neural networks, especially in Transformers, to normalize the activations flowing through the network.

It helps stabilize and improve the training process by keeping activation values within a more predictable range. This reduces problems associated with activations becoming excessively large or small.

The implementation of RMSNorm is shown below:

```python
class RMSNorm(nn.Module):
       def __init__(self,config):
              super().__init__()
              self.eps=1e-5
              self.weight=nn.Parameter(torch.ones(config["embed_dim"])).float()

       def forward(self,x):
              means=x.pow(2).mean(dim=-1, keepdim=True)
              x_norm=x * torch.rsqrt(means + self.eps)
              return (x_normed * self.weight).(dtype=x.dtype)

```

## SiLU Activation Layer

An activation layer is a layer in a neural network that transforms the output of a neuron using an activation function to introduce non-linearity.

Non-linearity here simply means a relationship between input and output that cannot be represented by a straight line.

SiLU implementation is shown below:


```python

class SiLU(nn.Module):
       def __init__(self):
              super(SiLU,self).__init__()
       def forward(self,x):
              return x * torch.sigmoid(x)                     

```

## Transformer Block

A Transformer is a neural network architecture designed to process sequences of data by learning relationships between their elements using the attention mechanism.

A Transformer block consists of the following key components:

1. Layer Normalization
2. Attention Mechanism
3. Feed-Forward Network
4. Residual Connections

The implementation of the Transformer block is shown below:

```python

class TransfomerBlock(nn.Module):
       def __init__(self,config):
              super().__init__()
              self.layer_norm1=RMSNorm(config)
              self.layer_norm2=RMSNorm(config)
              self.dropout=nn.Dropout(config["drop_rate"])
              self.multi_head_att=MultiHeadAttention(config)
              self.ffn=FFN(config)


       def forward(self,x):
              residual1=x
              x=self.layer_norm1(x)
              x=self.multi_head_att(x)
              x=self.dropout(x)
              x=x+residual1

              residual2=x

              x=self.layer_norm2(x)
              x=self.ffn(x)
              x=self.dropout(x)
              output=x+residual2
              return output

```

## Feed-Forward Network

The Feed-Forward Network is an essential component of a Transformer block.

It further processes each token independently after the attention mechanism has combined information from different tokens.

The implementation of the Feed-Forward Network is shown below:

```python

class FFN(nn.Module):
       def __init__(self, config):
              super().__init__()
              self.fc1=nn.Linear(config["emb_dim"],config["hidden_dim"])
              self.fc2=nn.Linear(config["emb_dim"],config["hidden_dim"])
              self.fc3=nn.Linear(config["hidden_dim"],config["emb_dim"])
              self.silu=SiLU()
       def forward(self,x):
              x1=self.fc1(x)
              x2=self.fc2(x)
              x=self.silu(x1) * x2
              return self.fc3(x)               

```


## Linear Output Layer

The Linear Output Layer converts each token's final hidden representation into a set of scores, also known as logits, corresponding to every token in the vocabulary.

These scores represent how likely each vocabulary token is to be the next token in the sequence.

The implementation of the Linear Output Layer is shown below:

```python
torch.nn.Linear(config["embed_dim"],config["vocab_size"])

```

## Residual Connections

Residual connections add the original input to the output of a neural network operation.

They help preserve information as it flows through the network and make it easier to train deeper neural networks by improving gradient flow.

In the GPT-2 architecture, residual connections are represented by plus signs (+).

The formula for a residual connection is:

\[
Y = F(x) + x
\]

## Token Embeddings

How do we convert tokens, represented by integer IDs, into vector representations that a neural network can learn from?

This is the problem that Token Embeddings solve.

Token Embeddings map each token ID to a dense numerical vector that represents it in a continuous vector space.

The implementation of Token Embeddings is shown below:

```python
torch.nn.Embedding(config["vocab_size"],config["embed_dim"])
```


## Assembling the Llama-2

Now that we have implemented and understood the individual components, we can assemble them into a complete GPT-2 architecture.

The implementation of our LLM is shown below:

```python

class LLAMA2(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.tok_embed_layer=nn.Embedding(config["vocab_size"],config["embed_dim"])
        self.transformer_layer=nn.Sequential(*[TransfomerBlock(config) for _ in range(config["n_layers"])])
        self.final_layer_norm=RMSNorm(config)
        self.final_output_layer=nn.Linear(config["embed_dim"],config["vocab_size"])


    def forward(self,x):
       tok_embeds = self.tok_emb(in_idx)
        x = tok_embeds  
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        
        return logit

```


## Data Tokenization

Data tokenization is the process of converting raw text into smaller units called tokens, which are then mapped to numerical IDs. This is a necessary processing step before the tokens can be converted into embeddings for an LLM.

There are several open-source tools available for dataset tokenization. Some popular ones include:

1. **Tiktoken:** Developed by OpenAI.
2. **Hugging Face Transformers**
3. **Hugging Face Tokenizers**
4. **SentencePiece** Developed by Google.

These tools support token encoding and decoding.

For example:

**Note:** We will use SentencePiece in this tutorial.

```python
 !pip install huggingface_hub sentencepiece

 from huggingface_hub import hf_hub_download

tokenizer_file = hf_hub_download(
    repo_id="meta-llama/Llama-2-7b",
    filename="tokenizer.model",
    local_dir="Llama-2-7b"
)

import sentencepiece as spm


class LlamaTokenizer:
    def __init__(self, tokenizer_file):
        sp = spm.SentencePieceProcessor()
        sp.load(tokenizer_file)
        self.tokenizer = sp

    def encode(self, text):
        return self.tokenizer.encode(text, out_type=int)

    def decode(self, ids):
        return self.tokenizer.decode(ids)


tokenizer = LlamaTokenizer(tokenizer_file)



```




