from BPETokenizer import BPETokenizerSimple
from pathlib import Path


# Configuration


TOKENIZER_PATH = (
    Path(__file__).parent
    / "utils"
    / "tokenizer"
)

TEST_PASSAGE = """
The epidemiological surveillance system identified an increase in
reported respiratory infections across several geographic regions.
Public health officials initiated an investigation to determine whether
the observed increase represented an outbreak.
""".strip()


# Load tokenizer


tokenizer = BPETokenizerSimple()

tokenizer.load_vocab_and_merges(
    vocab_path=TOKENIZER_PATH / "vocab.json",
    bpe_merges_path=TOKENIZER_PATH / "bpe_merges.json",
)


# Encode


token_ids = tokenizer.encode(TEST_PASSAGE)



# Calculate tokenization efficiency


num_characters = len(TEST_PASSAGE)
num_tokens = len(token_ids)

characters_per_token = (
    num_characters / num_tokens
    if num_tokens > 0
    else 0
)

tokens_per_character = (
    num_tokens / num_characters
    if num_characters > 0
    else 0
)

num_bytes = len(TEST_PASSAGE.encode("utf-8"))

bytes_per_token = (
    num_bytes / num_tokens
    if num_tokens > 0
    else 0
)

# Verify round-trip decoding


decoded_text = tokenizer.decode(token_ids)
round_trip_match = decoded_text == TEST_PASSAGE



# Report


print("Tokenizer Evaluation")
print("--------------------")
print(f"Characters:            {num_characters:,}")
print(f"Tokens:                {num_tokens:,}")
print(f"Characters per token:  {characters_per_token:.3f}")
print(f"Tokens per character:  {tokens_per_character:.3f}")
print(f"UTF-8 bytes:            {num_bytes:,}")
print(f"Bytes per token:        {bytes_per_token:.3f}")
print(f"Round-trip successful: {round_trip_match}")

