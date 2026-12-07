"""Compare two benchmark archives without extracting or running their contents."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

LABELS = {"NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"}


def fingerprints(path):
    with ZipFile(path) as archive:
        return Counter((folder.parent.name, sha256(archive.read(member)).hexdigest())
                       for member in archive.infolist()
                       if (folder := PurePosixPath(member.filename)).parent.name in LABELS
                       and folder.suffix.lower() in {".jpg", ".jpeg", ".png"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_a", type=Path)
    parser.add_argument("archive_b", type=Path)
    args = parser.parse_args()
    first, second = fingerprints(args.archive_a), fingerprints(args.archive_b)
    print(f"Matched {sum((first & second).values())} labeled image instances "
          f"from archives of {sum(first.values())} and {sum(second.values())}.")
    raise SystemExit(0 if first and first == second else 1)
