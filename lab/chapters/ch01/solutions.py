"""Solutions to Chapter 1's programming exercises. Try on your own before reading."""
import re

from mini_bpe import FIRST_MERGE, encode, merge, to_bytes, train


def encode_in_order(text, merges):
    """Exercise 7: applying the rules in their order, once for each rule."""
    ids = to_bytes(text)
    for r, pair in enumerate(merges):
        ids = merge(ids, pair, FIRST_MERGE + r)
    return ids


def split_words(text):
    """Pieces that merging does not cross: an optional space then a word, or anything else."""
    return re.findall(r" ?\w+|[^\w]", text)


def train_word_bounded(texts, vocab_size):
    """Exercise 8: we make each piece a separate document, so merging does not cross its edges."""
    return train([w for t in texts for w in split_words(t)], vocab_size)


def encode_word_bounded(text, merges):
    return [i for w in split_words(text) for i in encode(w, merges)]
