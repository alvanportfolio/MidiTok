"""
Melody Generation Script

This script uses the trained Transformer model and tokenizer to generate a new
musical sequence.

The script performs the following steps:
1.  Loads the trained tokenizer from the `midi_dataset_prepared` directory.
2.  Defines the same Transformer model architecture used in `train.py`.
3.  Loads the trained model weights from the saved `.pth` file.
4.  Creates a starting prompt (BOS token).
5.  Uses the model to generate a sequence of new token IDs.
6.  Decodes the token IDs back into a musical score (`symusic.Score`).
7.  Saves the generated score as a new MIDI file.
"""
import torch
import torch.nn as nn
from torch.nn import functional as F
from miditok import MusicTokenizer
from pathlib import Path
import json

# --- Configuration & Parameters ---
DATASET_DIR = Path("midi_dataset_prepared")
TOKENIZER_PATH = DATASET_DIR / "tokenizer.json"
MODEL_PATH = DATASET_DIR / "melody_model.pth"
OUTPUT_MIDI_PATH = "generated_melody.mid"

# Generation parameters (tweak these to change the output)
MAX_NEW_TOKENS = 512  # The maximum number of tokens to generate
TEMPERATURE = 0.75    # Controls randomness. Lower is more deterministic.
TOP_K = 50            # Filters the vocabulary to the K most likely next tokens.

# --- Model Definition (must match the one in train.py) ---
# Hyperparameters from training (must be consistent)
BLOCK_SIZE = 512
N_EMBD = 512
N_HEAD = 8
N_LAYER = 8
DROPOUT = 0.2
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

class Head(nn.Module):
    """ one head of self-attention """
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(N_EMBD, head_size, bias=False)
        self.query = nn.Linear(N_EMBD, head_size, bias=False)
        self.value = nn.Linear(N_EMBD, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out

class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(N_EMBD, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    """ a simple linear layer followed by a non-linearity """
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """ Transformer block: communication followed by computation """
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class MelodyGeneratorModel(nn.Module):
    """ The full Transformer model """
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, N_EMBD)
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = nn.Sequential(*[Block(N_EMBD, n_head=N_HEAD) for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=DEVICE))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Generate new tokens autoregressively.
        `idx` is (B, T) array of indices in the current context.
        """
        self.eval() # Set the model to evaluation mode
        for _ in range(max_new_tokens):
            # Crop idx to the last `BLOCK_SIZE` tokens
            idx_cond = idx[:, -BLOCK_SIZE:]

            # Get the predictions
            logits, _ = self(idx_cond)

            # Focus only on the last time step
            logits = logits[:, -1, :] / temperature

            # Optionally apply top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')

            # Apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1)

            # Sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)

            # Append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


# --- Main Generation Function ---
def generate():
    """
    Main function to run the melody generation process.
    """
    print(f"Using device: {DEVICE}")

    # --- Load tokenizer and model ---
    if not TOKENIZER_PATH.exists() or not MODEL_PATH.exists():
        print("Error: Tokenizer or model file not found.")
        print("Please run `prepare_dataset.py` and `train.py` first.")
        return

    # Load tokenizer
    tokenizer = MusicTokenizer(params=TOKENIZER_PATH)
    with open(TOKENIZER_PATH, 'r') as f:
        tokenizer_data = json.load(f)
        vocab_size = len(tokenizer_data['_model']['vocab'])

    print(f"Tokenizer loaded. Vocabulary size: {vocab_size}")

    # Load model
    model = MelodyGeneratorModel(vocab_size)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    print("Model weights loaded successfully.")

    # --- Generate Melody ---
    print("\nGenerating new melody...")

    # Create a starting prompt for the model
    # We'll start with the "Beginning Of Sequence" (BOS) token
    prompt_tokens = [tokenizer.bos_token_id]
    prompt = torch.tensor([prompt_tokens], dtype=torch.long, device=DEVICE)

    # Generate new tokens
    generated_tokens_tensor = model.generate(
        idx=prompt,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        top_k=TOP_K
    )

    # Convert tensor to a list of integers
    generated_ids = generated_tokens_tensor[0].tolist()
    print(f"Generated {len(generated_ids)} tokens.")

    # --- Decode and Save MIDI ---
    # Decode the tokens into a musical score
    generated_score = tokenizer.decode(generated_ids)

    # Save the score as a MIDI file
    generated_score.dump_midi(OUTPUT_MIDI_PATH)
    print(f"\nMelody saved successfully to '{OUTPUT_MIDI_PATH}'")


if __name__ == "__main__":
    generate()
