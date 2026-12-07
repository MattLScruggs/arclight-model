from model.Tokenizer import Create_Tokenizer
import json
from pathlib import Path
import time

## Configuration

FILE_PATH = Path(__file__).resolve().parent.parent / "data" / "tokenizer_data" / "epi_1.jsonl"
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "utils" / "tokenizer"
MAX_LINES = None
SELECTED_LINES = [1, 6, 7,8, 11, 13, 17] # Example: [1, 3, 5]
VOCAB_SIZE = 32768


text_data = []
names_data=[]
lines_read = 0
line_number = 0

with open(FILE_PATH, "r", encoding="utf-8") as file:
    for line in file:
        line_number += 1
        if SELECTED_LINES is not None and line_number not in SELECTED_LINES:
            continue

        if not line.strip():
            continue

        data = json.loads(line)

        text = data.get("text")
        source_name = data.get("source").rsplit("/", 1)[-1]

        if isinstance(text, str) and text:
            text_data.append(text)
            names_data.append(source_name)
            lines_read += 1

        if SELECTED_LINES is None and MAX_LINES is not None and lines_read >= MAX_LINES:
            break

flattened_text = "\n\n".join(text_data)

print(f"Training records: {lines_read:,}")
print(f"Files used: {names_data if names_data else 'N/A'}")
print(f"Training characters: {len(flattened_text):,}")
print(f"Target vocabulary size: {VOCAB_SIZE:,}")
print()



tokenizer=Create_Tokenizer()

start_time = time.perf_counter()

tokenizer.train(
    text=flattened_text,
    vocab_size=VOCAB_SIZE,
    allowed_special={"<|endoftext|>"},
)

training_time = time.perf_counter() - start_time


OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

tokenizer.save_vocab_and_merges(
    vocab_path=OUTPUT_PATH / "vocab.json",
    bpe_merges_path=OUTPUT_PATH / "bpe_merges.json",
)


print()
print("Training complete")
print("-----------------")
print(f"Records:       {lines_read:,}")
print(f"Characters:    {len(flattened_text):,}")
print(f"Vocabulary:    {len(tokenizer.vocab):,}")
print(f"BPE merges:    {len(tokenizer.bpe_merges):,}")
print(f"Training time: {training_time:.2f} seconds")