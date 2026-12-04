from BPETokenizer import BPETokenizerSimple
import json
from pathlib import Path
import time

## Configuration

FILE_PATH = Path(__file__).parent / "data" / "tokenizer_data" / "epi_1.jsonl"
OUTPUT_PATH = Path(__file__).parent / "utils" / "tokenizer"
MAX_LINES = 3 #this is to test breakeven point for corpus size to train tokenizer on
VOCAB_SIZE = 32768


text_data = []
lines_read = 0

with open(FILE_PATH, "r", encoding="utf-8") as file:
    for line in file:
        if not line.strip():
            continue

        data = json.loads(line)

        text = data.get("text")

        if isinstance(text, str) and text:
            text_data.append(text)
            lines_read += 1

        if MAX_LINES is not None and lines_read >= MAX_LINES:
            break

flattened_text = "\n\n".join(text_data)

print(f"Training records: {lines_read:,}")
print(f"Training characters: {len(flattened_text):,}")
print(f"Target vocabulary size: {VOCAB_SIZE:,}")
print()



tokenizer=BPETokenizerSimple()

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