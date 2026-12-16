"""The publication guard: everything this repository ships must be in English and free of personal data.

It reads every file git would publish (tracked, plus new files that are not ignored), their paths, and every
commit message, and fails on:

- Portuguese: accented letters, or common Portuguese words (kept here as hashes, so the guard itself
  contains none);
- personal data: drive-letter paths and email addresses outside the reserved example domains;
- words from a private list that is never committed: .local/private-words.txt (one per line, # for
  comments), or the file named by AI_RECALL_PRIVATE_WORDS.

Usage: python scripts/check_public.py [--quiet]. CI runs it on every push.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# fmt: off
PORTUGUESE_WORDS = set(["b6a0005c7e90","76daee1631fe","3b8efab1dfd1","9548a53a0c25","2d98c0c5592a","d898de0fb93b","8927ad0b336b","364689ee0a17","95e7c625f81e","fa1452136496","7dc4fd61a4f7","5974376c8269","0ecb91a89d8d","32e7340636aa","aea6748251ad","f1744bd60c12","ca012797c0da","e8e8f461e630","a60b85d409a0","61274b52db5b","9250e222c4c7","c4197364c8d5","1f4ade47160c","46070d4bf934","19b88ce550d7","9cc50439b3ae","f8671e672c0b","a4c18ee0ada5","b7e94be513e9","d38813dc9288","a599d808caaa","21209597f685","f496940cad05","db692143c30e","f7070d57bbe5","7d6a4e354a4d","4014b9bbdd8d","85660af205c9","f2ca158b1226","218fb45a4910","60a6c2661df4","7a4397519f29","74767fb71638","1e5fe046884a","fd1895db4fa7","0b883aa10f7a","73950d9acf67","f4dfb0c4f749","b89fcff1f01b","5d11ca9c1d7d","8e0eda3adc1e","e811eb783024","64ac7c0e5fad","df65e7b4f08b","9cbd50828265","2605e32da5a5","d025c5d94a79","645932c2ed7c","c57b7501cd84","86a59e0fdad7","6919d6353a2a","5239d9e7ada9","6dd87bda8f55","b6c8e484874b","0d8d50ece173","23f2f997f502","ea3dc747f154","7ac79109ee3e","1e07637c9705","6494187cf8cc","faec19c1278b","47d2c74a51c3","12ef06984986","4b152f7c6c1c","c7aa8d3434d0","5ffe5d61d17d","cdc46c92b4bf","054e24635c6f","39450f1e7bdf","41824414be8e","b4eeaba064fa","3cd478ed9e06","d5eef4b9e43c","3a3a9bc50ada","ae6cca693afe","fcbf4d637722","a71701aa189a","a24bcb7f8181","606aad8a7895","90639633ec13","ec5d7aacefdc","48056d9165f3","a24134c795fb","183dc326a23e","a626ea2fb205","02fe32772151","f1308241eb02","1d6f80d6ceaf","5eb59fe89054","1fbe1f218472","f509211b0d02","d3d3c2fd3596","e5515edad18f","7462b2ca03a6","343adcc2e3c8","3947511943c9","a51649286c7b","bbdca413d808","6cb7f444717c","0296c43c240a","71386f96281b","14855c3c9bc3","8bf1bd0c6a2c","cd0c5e431e28","601e4e3177c8","a6ca389130d3","62682f5eed48","c0fc3c713f09","cad17f931ae4","3d6db4f60b0b","0b896d0ff2a9","e73d55823a7e","6abb3e96a695","a1effe1d3a86"])
# fmt: on
# accented letters Portuguese uses, written as escapes so this file stays plain ASCII
ACCENTS = re.compile(
    "[\\u00e0-\\u00e3\\u00e7\\u00e9\\u00ea\\u00ed\\u00f3-\\u00f5\\u00fa\\u00fc\\u00c0-\\u00c3\\u00c7\\u00c9\\u00ca\\u00cd\\u00d3-\\u00d5\\u00da]"
)
# a drive letter, a colon, then a slash, a backslash, or two (JSON doubles them: a cassette recorded on Windows)
DRIVE_PATH = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:(?:\\\\|\\|/)(?=[\w.~$%-])")
# placeholders docs and messages may show after the drive letter
EXAMPLE_PATHS = ("notes", "Users/me/", "path/to/")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
EMAIL_OK = re.compile(r"(^|\.)(example\.(com|org|net)|example|test|invalid|users\.noreply\.github\.com)$", re.I)
BINARY = re.compile(r"\.(png|jpe?g|gif|ico|webp|npz|npy|whl|gz|zip|woff2?)$", re.I)
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def word_hash(w: str) -> str:
    return hashlib.sha256(unicodedata.normalize("NFC", w).lower().encode()).hexdigest()[:12]


def scan_text(where: str, text: str, privates: list[str] = ()) -> list[str]:
    problems = []
    private_res = [re.compile(r"(?<![^\W_])" + re.escape(p) + r"(?![^\W_])", re.I) for p in privates]
    for i, line in enumerate(str(text).splitlines(), 1):
        at = f"{where}:{i}"
        if ACCENTS.search(line):
            problems.append(f"{at}: an accented letter (Portuguese?): {line.strip()[:80]}")
        for w in WORD.findall(line):
            if word_hash(w) in PORTUGUESE_WORDS:
                problems.append(f'{at}: the Portuguese word "{w}"')
        if any(not re.sub(r"[\\/]+", "/", line[m.end() :]).startswith(EXAMPLE_PATHS) for m in DRIVE_PATH.finditer(line)):
            problems.append(f"{at}: a drive-letter path")
        for m in EMAIL.finditer(line):
            if not EMAIL_OK.search(m.group(1)):
                problems.append(f"{at}: a real-looking email address {m.group(0)}")
        if any(r.search(line) for r in private_res):
            problems.append(f"{at}: a word from the private list")
    return problems


def private_words() -> list[str]:
    f = Path(os.environ.get("AI_RECALL_PRIVATE_WORDS") or ROOT / ".local" / "private-words.txt")
    if not f.is_file():
        return []
    return [s.strip() for s in f.read_text(encoding="utf-8").splitlines() if s.strip() and not s.strip().startswith("#")]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout


def published_files() -> list[str]:
    out = git("ls-files", "--cached", "--others", "--exclude-standard", "-z")
    return sorted({f for f in out.split("\0") if f and (ROOT / f).is_file()})


def main(argv: list[str]) -> int:
    privates = private_words()
    problems = []
    for f in published_files():
        problems += scan_text(f"(path) {f}", f, privates)
        if BINARY.search(f):
            continue
        problems += scan_text(f, (ROOT / f).read_text(encoding="utf-8", errors="replace"), privates)
    try:
        log = git("log", "--format=%H%x00%B%x00")
    except subprocess.CalledProcessError:
        log = ""
    parts = log.split("\0")
    for sha, body in zip(parts[0::2], parts[1::2]):
        # "Name <email>" lines (trailers like Co-Authored-By) are identities the commit carries anyway
        body = "\n".join(line for line in body.splitlines() if not re.fullmatch(r"[^<]*<[^>]+>\s*", line))
        problems += scan_text(f"(commit {sha.strip()[:7]})", body, privates)
    for p in problems:
        print(p)
    if not problems and "--quiet" not in argv:
        print(
            f"publication guard: {len(published_files())} files and the commit messages are clean"
            + ("" if privates else " (no private word list here)")
        )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
