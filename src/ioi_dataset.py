"""IOI (Indirect Object Identification) dataset construction for GPT-2 small.

Template (fixed length after tokenization, given single-token fillers):

    "When {A} and {B} went to the {place}, {S} gave a {obj} to"

The model is expected to predict the Indirect Object (IO) name as the next
token. The Subject name (S) is mentioned twice (once alongside the IO name,
once again right before "gave"); the IO name is mentioned once. Which of A/B
is the IO and which is S is balanced 50/50 across the dataset (an "IO first"
vs "IO second" split) so the circuit we find isn't just tracking sentence
position.

For activation patching we also build a matched "corrupted" (ABC) dataset:
the second (repeated) occurrence of the subject name is swapped for a third,
unrelated name. This breaks the token-duplication signal while leaving every
other token position identical, which is what makes position-aligned
patching valid here.

All name/place/object pools below were filtered against GPT-2's tokenizer
(gpt2, via TransformerLens) to keep only words that tokenize to a single
token when preceded by a space -- verified interactively before writing this
file. That single-token constraint is what keeps every generated prompt at
exactly the same sequence length (15 tokens including the prepended BOS
token), so no padding/attention-masking logic is needed anywhere downstream.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import torch

# ---------------------------------------------------------------------------
# Word pools (single-token under GPT-2's BPE tokenizer, verified empirically)
# ---------------------------------------------------------------------------

NAME_POOL = [
    "John", "Mary", "Tom", "James", "Dan", "Sid", "Martin", "Amy", "Jane", "Paul",
    "Kevin", "Anna", "Emma", "Sarah", "Peter", "Laura", "Alex", "Sam", "Chris",
    "Michael", "Robert", "Rachel", "Karen", "Steve", "Adam", "Emily", "Susan",
    "Kate", "Brian", "Jack", "Frank", "Grace", "Henry", "Alice", "Bob", "Carl",
    "Nancy", "Oscar", "Diana", "Kyle", "Eric", "Justin", "Andrew", "Joseph",
    "Daniel", "Lisa", "Nicole", "Julia", "Megan", "Amanda", "Ryan", "Tyler",
    "Ashley", "Jessica", "Matthew", "Brandon", "Ethan", "Olivia", "Sophia",
    "Mia", "Charlotte", "Amelia", "Harper", "Scarlett", "Victoria", "Madison",
    "Luna", "Chloe", "Riley", "Nora", "Lily", "Eleanor", "Hannah", "Ellie",
    "Stella", "Natalie", "Zoe", "Leah", "Hazel", "Violet", "Aurora", "Savannah",
    "Audrey", "Brooklyn", "Bella", "Claire", "Lucy", "Caroline", "Nova",
    "Genesis", "Kennedy", "Samantha", "Maya", "Willow", "Naomi", "Elena",
    "Allison", "Ruby", "Eva", "Autumn", "Quinn", "Ivy", "Piper", "Lydia", "Alexa",
]

PLACE_POOL = [
    "store", "school", "park", "office", "hospital", "restaurant", "station",
    "library", "market", "garden", "temple", "airport", "museum", "theater",
    "beach", "stadium", "kitchen", "bank", "church", "gym", "mall", "farm",
    "hotel", "castle", "house", "cafe", "bar", "club",
]

OBJECT_POOL = [
    "drink", "ring", "book", "ball", "bone", "cake", "coat", "desk", "doll",
    "drum", "flag", "gift", "hat", "lamp", "mask", "pen", "purse", "watch",
    "whistle", "phone", "key", "bag", "box", "cup", "plate", "towel", "brush",
    "comb", "mirror", "pillow", "blanket", "candle", "bottle", "basket",
]

# Fixed token-position offsets for the template above, INCLUDING the
# prepended BOS token (position 0). Verified against the real gpt2 tokenizer
# for multiple filler combinations -- see notes/ for the interactive check.
#   0: <|endoftext|>   8: place
#   1: When            9: ,
#   2: first name      10: repeated (S2) name
#   3: and              11: gave
#   4: second name      12: a
#   5: went             13: object
#   6: to               14: to        <-- END position (next-token prediction)
#   7: the
SEQ_LEN = 15
POS_FIRST_NAME = 2
POS_SECOND_NAME = 4
POS_PLACE = 8
POS_S2 = 10          # repeated subject-name slot, right before "gave"
POS_OBJ = 13
POS_END = 14         # final position; logits here predict the next token


@dataclass
class IOIDataset:
    prompts: list          # clean sentences (str)
    corrupted_prompts: list  # ABC-corrupted sentences (str)
    clean_tokens: torch.Tensor       # [n, SEQ_LEN]
    corrupted_tokens: torch.Tensor   # [n, SEQ_LEN]
    io_token_ids: torch.Tensor       # [n]
    s_token_ids: torch.Tensor        # [n]
    io_pos: torch.Tensor             # [n] (POS_FIRST_NAME or POS_SECOND_NAME)
    s1_pos: torch.Tensor             # [n] (the other one)
    s2_pos: int = POS_S2             # constant across the dataset
    end_pos: int = POS_END           # constant across the dataset
    meta: list = field(default_factory=list)  # per-example dict, for debugging


def build_prompt(first_name: str, second_name: str, s_name: str, place: str, obj: str) -> str:
    """`s_name` is the name repeated at the end of the sentence (the
    Subject). For clean prompts it equals first_name or second_name; for
    the ABC-corrupted counterpart it's a third, unrelated name instead."""
    return f"When {first_name} and {second_name} went to the {place}, {s_name} gave a {obj} to"


def generate_dataset(model, n_prompts: int = 200, seed: int = 0) -> IOIDataset:
    """Generate a balanced IOI dataset + matched ABC-corrupted counterpart.

    `model` must be a loaded HookedTransformer (gpt2) -- used only for
    tokenization and to sanity-check the fixed template offsets above.
    """
    rng = random.Random(seed)

    prompts, corrupted_prompts = [], []
    clean_tok_rows, corrupt_tok_rows = [], []
    io_ids, s_ids, io_positions, s1_positions = [], [], [], []
    meta = []

    checked_offsets = False

    attempts = 0
    while len(prompts) < n_prompts:
        attempts += 1
        if attempts > n_prompts * 20:
            raise RuntimeError("Too many failed attempts generating IOI prompts; check word pools.")

        io_name, s_name = rng.sample(NAME_POOL, 2)
        place = rng.choice(PLACE_POOL)
        obj = rng.choice(OBJECT_POOL)
        corrupt_name = rng.choice([n for n in NAME_POOL if n not in (io_name, s_name)])
        io_first = rng.random() < 0.5

        if io_first:
            first_name, second_name = io_name, s_name
            io_pos, s1_pos = POS_FIRST_NAME, POS_SECOND_NAME
        else:
            first_name, second_name = s_name, io_name
            io_pos, s1_pos = POS_SECOND_NAME, POS_FIRST_NAME

        clean_sentence = build_prompt(first_name, second_name, s_name, place, obj)
        corrupted_sentence = build_prompt(first_name, second_name, corrupt_name, place, obj)

        clean_tokens = model.to_tokens(clean_sentence)
        corrupt_tokens = model.to_tokens(corrupted_sentence)

        if clean_tokens.shape[1] != SEQ_LEN or corrupt_tokens.shape[1] != SEQ_LEN:
            # Should not happen given the single-token-filtered pools, but
            # skip defensively rather than crash the whole run.
            continue

        if not checked_offsets:
            str_toks = model.to_str_tokens(clean_sentence)
            assert str_toks[POS_PLACE].strip() == place
            assert str_toks[POS_S2].strip() == s_name
            assert str_toks[POS_OBJ].strip() == obj
            assert str_toks[POS_END].strip() == "to"
            assert str_toks[io_pos].strip() == io_name
            assert str_toks[s1_pos].strip() == s_name
            checked_offsets = True

        io_token_id = model.to_single_token(" " + io_name)
        s_token_id = model.to_single_token(" " + s_name)

        prompts.append(clean_sentence)
        corrupted_prompts.append(corrupted_sentence)
        clean_tok_rows.append(clean_tokens[0])
        corrupt_tok_rows.append(corrupt_tokens[0])
        io_ids.append(io_token_id)
        s_ids.append(s_token_id)
        io_positions.append(io_pos)
        s1_positions.append(s1_pos)
        meta.append({
            "io_name": io_name, "s_name": s_name, "corrupt_name": corrupt_name,
            "place": place, "obj": obj, "io_first": io_first,
        })

    return IOIDataset(
        prompts=prompts,
        corrupted_prompts=corrupted_prompts,
        clean_tokens=torch.stack(clean_tok_rows),
        corrupted_tokens=torch.stack(corrupt_tok_rows),
        io_token_ids=torch.tensor(io_ids, dtype=torch.long),
        s_token_ids=torch.tensor(s_ids, dtype=torch.long),
        io_pos=torch.tensor(io_positions, dtype=torch.long),
        s1_pos=torch.tensor(s1_positions, dtype=torch.long),
        meta=meta,
    )
