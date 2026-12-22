# --- Local, standard-library verifier for the course source archive.
"""Check every submitted source and dependency list against the manifest."""
from pathlib import Path, PurePosixPath
import hashlib

def main():
    root = Path(__file__).resolve().parent
    errors, seen = [], set()
    for row in (root/'SHA256SUMS').read_text('utf-8').splitlines():
        expected, rel = row.split("  ", 1)
        f = (root/PurePosixPath(rel)).resolve()
        if not f.is_relative_to(root) or f in seen or not f.is_file():
            errors.append(rel)
        elif hashlib.sha256(f.read_bytes()).hexdigest() != expected:
            errors.append(rel)
        seen.add(f)
    if errors or not seen:
        raise SystemExit("Missing or modified files: " + str(errors))
    print("SHA-256 passed for", len(seen), "submitted files")

if __name__ == "__main__":
    main()
