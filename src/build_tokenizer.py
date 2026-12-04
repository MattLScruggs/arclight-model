from BPETokenizer import BPETokenizerSimple
import json
from path import Path

FILE_PATH = Path(__file__).parent / "data" / "tokenizer_data" / "tokenizer_data.jsonl"
OUTPUT_PATH = Path(__file__).parent / "utils" / "tokenizer"

text_data = []

with open(FILE_PATH, "r", encoding="utf-8") as file:
  for line in file:
    if line.strip():
      data=json.loads(line)
      text_data.append(data['text_content'])

flattened_text = "\n\n".join(text_data)

tokenizer=BPETokenizerSimple()

tokenizer.train(text=flattened_text, vocab_size=500, allowed_special={"<|endoftext|>"})

tokenizer.save_vocab_and_merges(vocab_path=f"{OUTPUT_PATH} /vocab.json",
                                bpe_merges_path=f"{OUTPUT_PATH}/bpe_merges.txt")