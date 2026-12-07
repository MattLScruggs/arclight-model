from model.Tokenizer import Create_Tokenizer
from pathlib import Path


# Configuration


TOKENIZER_PATH = (
    Path(__file__).resolve().parent.parent
    / "utils"
    / "tokenizer"
)

TEST_PASSAGE = """
Coccidioidomycosis, histoplasmosis, and blastomycosis are underdiagnosed fungal diseases that 
often mimic bacterial or viral pneumonia and can cause disseminated disease and death. These diseases 
are caused by inhalation of fungal spores that have distinct geographic niches in the environment (e.g., soil or dust), 
and distribution is highly susceptible to climate changes such as expanding arid regions for coccidioidomycosis, 
the northward expansion of histoplasmosis, and areas like New York reporting cases of blastomycosis previously thought
 to be nonendemic. The national incidence of coccidioidomycosis, histoplasmosis, and blastomycosis is poorly characterized.
 Improved surveillance is necessary to better characterize coccidioidomycosis severity and to 
 improve detection of histoplasmosis and blastomycosis. These findings might guide improvements in 
 testing practices that enable timely diagnosis and treatment of fungal diseases. Clinicians and health 
 care professionals should consider coccidioidomycosis, histoplasmosis, and blastomycosis in patients with 
 community-acquired pneumonia or other acute infections of the lower respiratory tract who live in or have 
 traveled to areas where the causative fungi are known to be present in the environment. Culturally appropriate tailored 
 educational messages might help improve diagnosis and treatment. Public health response to these three diseases is 
 hindered because information gathered from states’ routine surveillance does not include data on populations at 
 risk and sources of exposure. Broader surveillance that includes expansion to other states, and more detail about potential 
 exposures and relevant host factors can describe epidemiologic trends, populations at risk, and disease prevention strategies.
""".strip()


TEST_REQUEST = """
You are a public health official tasked with investigating a potential outbreak of respiratory infections. 
Based on the characteristics of fungal infections, you need to identify the most likely fungal pathogen responsible 
for the outbreak.
""".strip()


TEST_TEXT = f"{TEST_REQUEST}\n\n{TEST_PASSAGE}"

# Load tokenizer


tokenizer = Create_Tokenizer()

tokenizer.load_vocab_and_merges(
    vocab_path=TOKENIZER_PATH / "vocab.json",
    bpe_merges_path=TOKENIZER_PATH / "bpe_merges.json",
)


# Encode


token_ids = tokenizer.encode(TEST_TEXT)



# Calculate tokenization efficiency


num_characters = len(TEST_TEXT)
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

num_bytes = len(TEST_TEXT.encode("utf-8"))

bytes_per_token = (
    num_bytes / num_tokens
    if num_tokens > 0
    else 0
)

# Verify round-trip decoding


decoded_text = tokenizer.decode(token_ids)
round_trip_match = decoded_text == TEST_TEXT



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

