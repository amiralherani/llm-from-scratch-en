"""Rerun the CH36 experiment in a temporary folder, leaving out the real time and the process IDs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from run_ch36 import FILES, ROOT, run


def main():
    with TemporaryDirectory(prefix="arabic_llm_ch36_") as temp:
        out = Path(temp)
        run(out)
        for name in FILES:
            if (out / name).read_bytes() != (ROOT / "artifacts" / name).read_bytes():
                raise RuntimeError("replay mismatch: " + name)
        print(f"CH36 reproducible {len(FILES)}/{len(FILES)} deterministic files")


if __name__ == "__main__":
    main()
