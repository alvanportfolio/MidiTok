# Creating a Dataset and Tokenizer with MidiTok

This guide explains how to create a custom tokenizer, train it on your own dataset of MIDI files, and save it for later use. This process is fundamental for any music generation task using `miditok`.

## 1. Configuring Your Tokenizer

The first step is to define the "language" of your tokenizer. This is done through the `TokenizerConfig` class, which acts as a control panel for all tokenization options. You decide which musical features to include as tokens.

Here's an example of a detailed configuration:

```python
from miditok import TokenizerConfig

# Define the tokenization strategy
# All parameters are optional, see the documentation for more details
config = TokenizerConfig(
    # Tokenization options
    use_chords=True,
    use_rests=True,
    use_tempos=True,
    use_time_signatures=True,
    use_programs=True,  # To handle multiple instruments

    # Vocabulary parameters
    pitch_range=(21, 109),  # Standard piano range
    num_velocities=32,

    # Special tokens
    special_tokens=["PAD", "BOS", "EOS", "MASK"],

    # BPE training parameters
    encode_ids_split="bar" # Split tokens into bar-long sequences before BPE training
)
```

### Key Configuration Parameters:

*   **`use_*` parameters**: These boolean flags (`use_chords`, `use_rests`, `use_tempos`, etc.) determine which types of musical events will be converted into tokens. By default, most of these are `False`, so you must explicitly enable them.
*   **`pitch_range`**: The range of MIDI pitches to include in the vocabulary. Notes outside this range will be discarded.
*   **`num_velocities`**: The number of bins to quantize note velocities into. A smaller number reduces vocabulary size but loses some dynamic range.
*   **`beat_res`**: A dictionary that defines the time resolution for `Duration` and `TimeShift` tokens. It allows you to have different resolutions for different parts of the music.
*   **`programs`**: A list of MIDI program numbers (instruments) to include. If `use_programs` is `True`, tracks with other instruments will be ignored.

You can explore all available options in `miditok.constants` and `miditok.classes.TokenizerConfig`.

## 2. Instantiating the Tokenizer

Once you have your configuration, you can create an instance of a specific tokenizer class. `REMI` is a popular and powerful choice.

```python
from miditok import REMI

# Create a tokenizer with our custom configuration
tokenizer = REMI(tokenizer_config=config)
```

At this point, the tokenizer has a base vocabulary but is not yet trained to understand the statistical patterns in your music data.

## 3. Preparing a MIDI Dataset

Next, you need to gather your MIDI files. The tokenizer's training method can take a list of file paths.

```python
from pathlib import Path

# Get a list of paths to your MIDI files
midi_paths = list(Path("path/to/your/midi/dataset").glob("**/*.mid"))
```

## 4. Training the Tokenizer

The `train` method uses a technique like Byte Pair Encoding (BPE) to analyze your dataset and learn a new vocabulary. It merges frequent sequences of base tokens into new, single tokens. This makes the token sequences shorter and more efficient for a model to learn from.

```python
# Train the tokenizer on the MIDI files
# You need to specify the desired vocabulary size
tokenizer.train(
    vocab_size=20000,
    files_paths=midi_paths,
    model="BPE" # You can also use "Unigram" or "WordPiece"
)
```
This process can take some time depending on the size of your dataset and the `vocab_size`.

## 5. Saving the Trained Tokenizer

After training, you must save your tokenizer. This saves both the configuration and the learned vocabulary to a JSON file, so you can easily load it later for tokenizing new data or for decoding tokens from your model.

```python
# Save the tokenizer to a file
tokenizer.save("path/to/your/tokenizer.json")
```

Now you have a fully trained, custom tokenizer ready for your music generation project!

### (Optional) Creating a PyTorch Dataset

For training a model with PyTorch, `miditok` provides a convenient `DatasetMIDI` class. It can tokenize files on-the-fly, which is useful for large datasets that don't fit in memory.

```python
from miditok.pytorch_data import DatasetMIDI

# Create a dataset that will tokenize files as they are requested
dataset = DatasetMIDI(
    files_paths=midi_paths,
    tokenizer=tokenizer,
    max_seq_len=1024,  # Maximum sequence length for your model
    bos_token_id=tokenizer.bos_token_id,
    eos_token_id=tokenizer.eos_token_id,
)

# You can now use this dataset with a PyTorch DataLoader
from torch.utils.data import DataLoader

dataloader = DataLoader(dataset, batch_size=16)
```
