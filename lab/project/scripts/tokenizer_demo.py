"""A small teaching demo: learn BPE, encode an Arabic text, and check the round trip."""
from pathlib import Path
import argparse
import sys
import tempfile

# lets the example run from the project copy without installing an extra package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arabic_llm import ByteBPETokenizer  # noqa: E402
from ar import ar  # Arabic data by its Latin name: project/src/ar.json


TRAIN_DOCUMENTS = [
    ar("tokenizer_demo_13"),
    ar("tokenizer_demo_14"),
    ar("tokenizer_demo_15"),
    ar("tokenizer_demo_16"),
    "We build a language model from scratch.",
] * 3
SAMPLE = ar("tokenizer_demo_19")


def run_demo(output: Path) -> None:
    target = 320
    tokenizer = ByteBPETokenizer().fit(TRAIN_DOCUMENTS, target)
    ids = tokenizer.encode(SAMPLE, add_bos=True, add_eos=True)
    restored = tokenizer.decode(ids)
    print(f"target_vocab_size={target}")
    print(f"actual_vocab_size={tokenizer.vocab_size}")
    print(f"learned_merges={len(tokenizer.merges)}")
    print(f"sample={SAMPLE}")
    print(f"utf8_bytes={len(SAMPLE.encode('utf-8'))}")
    print(f"content_tokens={len(ids) - 2}")
    print(f"ids_with_bos_eos={ids}")
    if restored != SAMPLE:
        raise RuntimeError("roundtrip failed")

    # reloading is an integration test before the vocabulary is used in the embedding layer.
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(output)
    loaded = ByteBPETokenizer.load(output)
    if loaded.encode(SAMPLE, add_bos=True, add_eos=True) != ids:
        raise RuntimeError("saved tokenizer produced different IDs")
    print("roundtrip=PASS")
    print("save_load=PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, help="optional: the path of the saved JSON file")
    args = parser.parse_args()
    if args.output is not None:
        run_demo(args.output)
        print(f"saved={args.output}")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run_demo(Path(tmp) / "tokenizer.json")
        print("saved=temporary_demo_only")
