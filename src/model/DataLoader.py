from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from model.Tokenizer import Create_Tokenizer


class Create_Dataset(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt)

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1:i + 1 + max_length]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def Create_Dataloader(txt, batch_size = 512, max_length = 256, stride = 256, shuffle = True, drop_last = True, num_workers = 0):
    tokenizer_path = Path(__file__).resolve().parent.parent / "utils" / "tokenizer"
    tokenizer = Create_Tokenizer()
    tokenizer.load_vocab_and_merges(
        vocab_path=tokenizer_path / "vocab.json",
        bpe_merges_path=tokenizer_path / "bpe_merges.json",
    )

    dataset = Create_Dataset(txt, tokenizer, max_length, stride)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )
    return dataloader

