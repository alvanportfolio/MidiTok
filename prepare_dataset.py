"""
Dataset Preparation Script for MidiTok

This script orchestrates the process of creating a tokenized dataset from a
directory of MIDI files. It performs the following steps:
1.  Prompts the user to provide the path to their MIDI file directory.
2.  Recursively scans the directory to find all MIDI files.
3.  Initializes and trains a MidiTok tokenizer (REMI) on the found files,
    creating a custom vocabulary.
4.  Saves the trained tokenizer to a `tokenizer.json` file.
5.  Tokenizes each MIDI file and saves the output as individual JSON files.
6.  Generates a comprehensive `report.txt` file detailing the process,
    the tokenizer's configuration, and the base vocabulary mapping.
"""

import json
from pathlib import Path
from miditok import TokenizerConfig, REMI

# --- Configuration ---

# 1. Define the tokenizer configuration.
# We'll use REMI with a configuration that includes a variety of musical features,
# making the tokenizer expressive and suitable for a wide range of music.
TOKENIZER_CONFIG = TokenizerConfig(
    use_chords=True,
    use_rests=True,
    use_tempos=True,
    use_time_signatures=True,
    use_programs=True,  # Essential for multi-instrument music
    num_velocities=32,
    beat_res={(0, 4): 8, (4, 12): 4},  # Standard resolution
    special_tokens=["PAD", "BOS", "EOS", "MASK"],
)

# 2. Define a vocabulary size for the tokenizer training.
# This size includes the base tokens and the learned BPE merges.
# 20,000 is a reasonable starting point for a diverse dataset.
VOCAB_SIZE = 20000


def prepare_dataset():
    """
    Main function to prepare the MIDI dataset.
    """
    # --- Step 1: Get user input and find MIDI files ---
    midi_path_str = input("Enter the path to the directory containing your MIDI files: ")
    midi_path = Path(midi_path_str)

    if not midi_path.is_dir():
        print(f"Error: The path '{midi_path}' is not a valid directory.")
        return

    print(f"Scanning for MIDI files in '{midi_path}'...")
    midi_files = list(midi_path.glob("**/*.mid")) + list(midi_path.glob("**/*.midi"))

    if not midi_files:
        print(f"No MIDI files found in '{midi_path}'. Please check the directory.")
        return

    print(f"Found {len(midi_files)} MIDI files.")

    # --- Step 2: Initialize and train the tokenizer ---
    tokenizer = REMI(TOKENIZER_CONFIG)

    print(f"\nTraining tokenizer with a vocabulary size of {VOCAB_SIZE}...")
    # This will analyze the MIDI files and learn a vocabulary using BPE.
    tokenizer.train(
        vocab_size=VOCAB_SIZE,
        files_paths=midi_files,
        model="BPE"
    )
    print("Tokenizer training complete.")

    # --- Step 3: Create output directory and save tokenizer ---
    output_dir = Path("midi_dataset_prepared")
    output_dir.mkdir(exist_ok=True)
    tokens_dir = output_dir / "tokenized_files"
    tokens_dir.mkdir(exist_ok=True)

    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    print(f"\nTokenizer saved to '{tokenizer_path}'")

    # --- Step 4: Tokenize the entire dataset ---
    print("Tokenizing dataset and saving to JSON files...")
    # This will process each MIDI file, convert it to tokens, and save it as a .json file.
    tokenizer.tokenize_dataset(
        files_paths=midi_files,
        out_dir=tokens_dir,
        overwrite_mode=True,
        verbose=False  # Keep the output clean
    )
    print(f"Tokenized files saved in '{tokens_dir}'")

    # --- Step 5: Generate the report file ---
    report_path = output_dir / "report.txt"
    print(f"Generating report at '{report_path}'...")
    with open(report_path, "w", encoding="utf-8") as report_file:
        report_file.write("--- MidiTok Dataset Preparation Report ---\n\n")
        report_file.write(f"Source MIDI directory: {midi_path.resolve()}\n")
        report_file.write(f"Number of MIDI files found: {len(midi_files)}\n")
        report_file.write(f"Tokenizer used: {tokenizer.__class__.__name__}\n")
        report_file.write(f"Trained vocabulary size (including BPE merges): {len(tokenizer)}\n")
        report_file.write(f"Base vocabulary size: {len(tokenizer.vocab)}\n\n")

        report_file.write("--- Tokenizer Configuration ---\n")
        report_file.write(json.dumps(tokenizer.config.to_dict(serialize=True), indent=2))
        report_file.write("\n\n")

        report_file.write("--- Generation Parameters ---\n")
        report_file.write("The following parameters can be tweaked in the 'generate.py' script:\n\n")
        report_file.write(
            "- max_new_tokens (int): The maximum number of tokens to generate. (e.g., 512)\n"
        )
        report_file.write(
            "- temperature (float): Controls randomness. Lower is more deterministic, higher is more random. (e.g., 0.75)\n"
        )
        report_file.write(
            "- top_k (int): Filters the vocabulary to the K most likely next tokens. (e.g., 50)\n"
        )
        report_file.write(
            "- top_p (float): Nucleus sampling. Filters vocabulary to the smallest set of tokens whose cumulative probability exceeds P. (e.g., 0.95)\n"
        )
        report_file.write(
            "- prompt_tokens (list of int): A sequence of starting tokens to prompt the model. (e.g., [BOS_ID, BAR_ID, POS_0_ID])\n\n"
        )

        report_file.write("--- Base Vocabulary (Token String to ID) ---\n")
        # The base vocabulary is a dictionary of token_string: id
        base_vocab = tokenizer.vocab
        # Sort by ID for readability
        sorted_base_vocab = sorted(base_vocab.items(), key=lambda item: item[1])
        for token, token_id in sorted_base_vocab:
            report_file.write(f"{token_id}: {token}\n")

    print("\nDataset preparation complete!")


if __name__ == "__main__":
    prepare_dataset()
