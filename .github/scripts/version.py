#!/usr/bin/env python3
"""Read, check or set the released version.

The root vcpkg.json is the source of truth. CMake reads it directly; the files
in COPIES repeat it and must match, because they name the published packages.

    version.py get          print the version
    version.py check        fail if a copy differs
    version.py set X.Y.Z    write the version everywhere
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DESKTOP = "bindings/typescript/ptensor-view/packages/desktop"

JSON_VERSION = re.compile(r'^(\s*"version"\s*:\s*")([^"]*)(")', re.M)
TS_VERSION = re.compile(r"^(\s*version:\s*')([^']*)(')", re.M)

SOURCE = ("vcpkg.json", JSON_VERSION)
COPIES = [
    (f"{DESKTOP}/package.json", JSON_VERSION),
    (f"{DESKTOP}/electrobun.config.ts", TS_VERSION),
]
SEMVER = re.compile(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)")


def read(path, pattern):
    match = pattern.search((ROOT / path).read_text(encoding="utf-8"))
    if match is None:
        sys.exit(f"{path}: no version found")
    return match.group(2)


def write(path, pattern, version):
    file = ROOT / path
    text = file.read_text(encoding="utf-8")
    text = pattern.sub(lambda m: m[1] + version + m[3], text, count=1)
    file.write_text(text, encoding="utf-8")


def require_semver(version):
    if not SEMVER.fullmatch(version):
        sys.exit(f"'{version}' is not a MAJOR.MINOR.PATCH version")


def check():
    version = read(*SOURCE)
    require_semver(version)
    wrong = [(path, read(path, pattern)) for path, pattern in COPIES]
    wrong = [(path, found) for path, found in wrong if found != version]
    for path, found in wrong:
        print(f"{path}: {found}, expected {version}", file=sys.stderr)
    if wrong:
        sys.exit(f"Run: just set-version {version}")
    return version


def main(args):
    if args == ["get"]:
        print(read(*SOURCE))
    elif args == ["check"]:
        print(check())
    elif len(args) == 2 and args[0] == "set":
        require_semver(args[1])
        for path, pattern in [SOURCE, *COPIES]:
            read(path, pattern)
        for path, pattern in [SOURCE, *COPIES]:
            write(path, pattern, args[1])
        print(check())
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
