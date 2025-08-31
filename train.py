"""
Model Training Script

This script trains a Transformer-based model on the tokenized MIDI dataset
prepared by `prepare_dataset.py`.

The script performs the following steps:
1.  Loads the trained tokenizer to get vocabulary information.
2.  Loads the tokenized dataset from the `midi_dataset_prepared` directory.
3.  Defines a custom PyTorch Dataset to handle sequences of token IDs.
4.  Defines a simple Transformer model for sequence generation.
5.  Runs a training loop to train the model.
6.  Saves the final trained model weights.
"""
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
import json
from pathlib import Path
import time

# --- Configuration & Hyperparameters ---
DATASET_DIR = Path("midi_dataset_prepared")
TOKENIZER_PATH = DATASET_DIR / "tokenizer.json"
TOKENS_PATH = DATASET_DIR / "tokenized_files"

# Model parameters
BATCH_SIZE = 16 # How many sequences to process in parallel
BLOCK_SIZE = 512 # The maximum context length for predictions
N_EMBD = 512 # Embedding dimension
N_HEAD = 8 # Number of attention heads
N_LAYER = 8 # Number of transformer blocks
DROPOUT = 0.2 # Dropout rate

# Training parameters
LEARNING_RATE = 3e-4
NUM_EPOCHS = 5 # Adjust based on your dataset size and desired training time
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# --- Custom Dataset ---
class MidiDataset(Dataset):
    """
    Custom PyTorch Dataset for loading concatenated token files.
    It loads all token sequences, concatenates them, and then creates
    chunks of `block_size`.
    """
    def __init__(self, tokens_path: Path, block_size: int):
        self.block_size = block_size
        print("Loading and concatenating token files...")
        # Load all .json files, get the 'ids', and concatenate them
        all_ids = []
        json_files = list(tokens_path.glob("*.json"))
        for file_path in json_files:
            with open(file_path, 'r') as f:
                data = json.load(f)
                all_ids.extend(data['ids'])

        self.data = torch.tensor(all_ids, dtype=torch.long)
        print(f"Total number of tokens in dataset: {len(self.data)}")

    def __len__(self):
        # The number of samples is the total number of tokens divided by the block size
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        # Grab a chunk of `block_size` tokens
        x = self.data[idx:idx+self.block_size]
        # The target is the same chunk, shifted by one token to the right
        y = self.data[idx+1:idx+self.block_size+1]
        return x, y

# --- Transformer Model Definition ---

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

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -BLOCK_SIZE:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


# --- Main Training Function ---
def train():
    """
    Main function to run the training process.
    """
    print(f"Using device: {DEVICE}")

    # --- Load tokenizer and dataset ---
    if not TOKENIZER_PATH.exists() or not TOKENS_PATH.exists():
        print("Error: Dataset not found. Please run `prepare_dataset.py` first.")
        return

    with open(TOKENIZER_PATH, 'r') as f:
        tokenizer_data = json.load(f)
        vocab_size = len(tokenizer_data['_model']['vocab'])

    print(f"Tokenizer loaded. Vocabulary size: {vocab_size}")

    dataset = MidiDataset(TOKENS_PATH, BLOCK_SIZE)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # --- Initialize model and optimizer ---
    model = MelodyGeneratorModel(vocab_size)
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    print(f"Model initialized with {sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters.")

    # --- Training Loop ---
    print("\nStarting training...")
    start_time = time.time()
    for epoch in range(NUM_EPOCHS):
        epoch_loss = 0
        for i, (xb, yb) in enumerate(dataloader):
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)

            # Forward pass
            logits, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_epoch_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Loss: {avg_epoch_loss:.4f}")

    end_time = time.time()
    print(f"\nTraining finished in {(end_time - start_time)/60:.2f} minutes.")

    # --- Save the model ---
    model_save_path = DATASET_DIR / "melody_model.pth"
    torch.save(model.state_dict(), model_save_path)
    print(f"Model saved to '{model_save_path}'")


if __name__ == "__main__":
    train()
