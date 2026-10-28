"""List what is inside the TAD zip without extracting it.

Usage:
    python src/inspect_archive.py data/raw/TAD-benchmark.zip
"""
import collections
import os
import sys
import zipfile


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    z = zipfile.ZipFile(sys.argv[1])
    depth = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    files = [i for i in z.infolist() if not i.is_dir()]
    print("files:", len(files), "| uncompressed GB:", round(sum(i.file_size for i in files) / 1e9, 2))
    unsafe = [i.filename for i in files
              if i.filename.startswith("/") or ".." in i.filename.split("/") or ":" in i.filename]
    print("unsafe paths:", len(unsafe))
    print("extensions:", dict(collections.Counter(
        os.path.splitext(i.filename)[1].lower() for i in files)))
    folders = collections.Counter()
    for i in files:
        parts = i.filename.split("/")
        folders["/".join(parts[:min(len(parts) - 1, depth)])] += 1
    print("folders at depth", depth, ":", len(folders))
    for name, n in sorted(folders.items())[:80]:
        print(f"{n:7d}  {name}")


if __name__ == "__main__":
    main()
