"""Basic dataset file inventory for initial format discovery."""

import argparse
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize dataset file counts by extension and total size."
    )
    parser.add_argument("dataset_dir", type=Path, help="Directory containing the dataset")
    args = parser.parse_args()

    if not args.dataset_dir.is_dir():
        parser.error("dataset_dir must be an existing directory")

    files = [
        path
        for path in args.dataset_dir.rglob("*")
        if path.is_file() and path.name != ".gitkeep"
    ]
    extension_counts = Counter(path.suffix.lower() or "[no extension]" for path in files)
    total_bytes = sum(path.stat().st_size for path in files)

    print("Dataset inventory")
    print("Files:", len(files))
    print("Total size (bytes):", total_bytes)
    print("Files by extension:")
    if extension_counts:
        for extension, count in sorted(extension_counts.items()):
            print(f"  {extension}: {count}")
    else:
        print("  (no files found)")


if __name__ == "__main__":
    main()
