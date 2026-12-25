"""Build all of CH37 from scratch in a new folder and compare all the deterministic evidence."""
from pathlib import Path
from tempfile import TemporaryDirectory
from run_ch37 import DEFAULT_OUT, FILES, run


def main():
    with TemporaryDirectory(prefix="ch37_replay_") as directory:
        output = Path(directory)
        run(output)
        for name in FILES:
            if (output/name).read_bytes() != (DEFAULT_OUT/name).read_bytes():
                raise ValueError("CH37 replay difference: "+name)
        print(f"CH37 replay byte-identical {len(FILES)}/{len(FILES)} artifacts")


if __name__ == "__main__":
    main()
