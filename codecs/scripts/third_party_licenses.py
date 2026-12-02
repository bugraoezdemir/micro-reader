"""Write THIRD_PARTY_LICENSES.txt: the licences of everything the wheel contains.

    python scripts/third_party_licenses.py           (micro-reader-codecs: codecs/)
    python scripts/third_party_licenses.py ../core   (micro-reader-core, which links
                                                      the codecs crate as a library)

The wheel links every crate of the normal dependency graph, and three C
libraries compiled from source by ``*-sys`` crates: libzstd (zstd-sys),
libdeflate (libdeflate-sys) and OpenJPEG (openjpeg-sys), and two that build.rs
compiles from ``vendor/`` (``VENDORED``): libjpeg-turbo and jxrlib.  MIT, BSD and Apache
licences ask for their notices in binary distributions, so each component's
licence files -- the bundled C libraries' own included -- are listed and
their full texts written out, each distinct text once.  Code ported from other
projects (``PORTED``: the JPEG decoder follows libjpeg-turbo) is credited the
same way, from the licence files kept in ``licenses/``.  Run it again
whenever Cargo.lock changes; CI can check the file is current.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # codecs/
LICENSE_NAME = re.compile(r"^(licen[cs]e|copying|notice|copyright|authors)", re.IGNORECASE)
#: where the bundled C sources keep their licences, inside the -sys crates
C_LIBRARIES = {"zstd-sys": ("libzstd", "zstd"), "libdeflate-sys": ("libdeflate", "libdeflate"),
               "openjpeg-sys": ("OpenJPEG", "vendor")}
#: crates that ship no licence file -> the crate of the same authors and
#: licence whose files stand for theirs
SAME_AS = {"alloc-stdlib": "alloc-no-stdlib"}
#: crates that ship no licence file, offered under several licences -> the one used and
#: its standard text in licenses/ (crc-catalog, under lzma-rs: MIT OR Apache-2.0; used
#: under Apache-2.0, whose text names no copyright holder; Bugra 2026-11-30)
CHOSEN = {"crc-catalog": ("Apache-2.0", "licenses/Apache-2.0/LICENSE")}
#: code ported into src/ -> (where it is followed, its licence files in licenses/, the
#: statement its licence asks for)
PORTED = {"libjpeg / libjpeg-turbo": (
    "src/jpeg.rs: inverse DCT, chroma upsampling, YCbCr -> RGB",
    ["licenses/libjpeg-turbo/LICENSE.md", "licenses/libjpeg-turbo/README.ijg"],
    "This software is based in part on the work of the Independent JPEG Group.")}
#: C libraries build.rs compiles from vendor/ -> (what of it is linked, its licence
#: files, the statement its licence asks for, or "")
VENDORED = {
    "libjpeg-turbo 3.2.1": (
        "the JPEG decoder with its SIMD extensions (vendor/libjpeg-turbo)",
        ["vendor/libjpeg-turbo/LICENSE.md", "vendor/libjpeg-turbo/README.ijg"],
        "This software is based in part on the work of the Independent JPEG Group."),
    "jxrlib (Microsoft JPEG XR)": (
        "the JPEG XR codec (vendor/jxrlib)",
        ["vendor/jxrlib/LICENSE"], ""),
}
RULE ="\n" + "=" * 78 + "\n\n"


def cargo(crate: str, *args) -> str:
    return subprocess.run(["cargo", *args], cwd=crate, check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout


def license_files(directory: str, depth: int = 1) -> list:
    found = []
    for root, dirs, files in os.walk(directory):
        if root[len(directory):].count(os.sep) >= depth:
            dirs[:] = []
        for name in sorted(files):
            if LICENSE_NAME.match(name) and not name.endswith((".rs", ".py", ".toml")):
                found.append(os.path.join(root, name))
    return sorted(found)


class Texts:
    """Each distinct licence text once, numbered in order of first use."""

    def __init__(self):
        self.numbers: dict = {}

    def cite(self, files, directory) -> str:
        lines = []
        for f in files:
            with open(f, encoding="utf-8", errors="replace") as fh:
                text = fh.read().strip()
            number = self.numbers.setdefault(text, len(self.numbers) + 1)
            relative = os.path.relpath(f, directory).replace(os.sep, "/")
            lines.append(f"  {relative}: licence text [{number}]")
        return "\n".join(lines) + ("\n" if lines else "")


def main() -> int:
    crate = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else HERE
    out_path = os.path.join(crate, "THIRD_PARTY_LICENSES.txt")
    meta = json.loads(cargo(crate, "metadata", "--format-version", "1"))
    root = next(p for p in meta["packages"] if p["id"] == meta["resolve"]["root"])["name"]
    linked = set()                    # (name, version): a crate may be linked twice
    for line in cargo(crate, "tree", "-e", "normal", "--prefix", "none",
                      "--format", "{p}").splitlines():
        parts = line.replace(" (*)", "").split()
        if len(parts) >= 2 and parts[0] != root:
            linked.add((parts[0], parts[1].lstrip("v")))
    versions = dict(sorted(linked))
    packages = {(p["name"], p["version"]): p for p in meta["packages"]}
    texts, sections, missing = Texts(), [], []
    for name, version in sorted(linked):
        pkg = packages[(name, version)]
        directory = os.path.dirname(pkg["manifest_path"])
        files = license_files(directory)
        head = (f"{name} {version}\n  licence: {pkg.get('license') or '(see files)'}\n"
                f"  source: {pkg.get('repository') or 'crates.io'}\n")
        if not files and name in SAME_AS:
            sibling = packages[(SAME_AS[name], versions[SAME_AS[name]])]
            directory = os.path.dirname(sibling["manifest_path"])
            files = license_files(directory)
            head += f"  (ships no licence file; same authors and licence as {SAME_AS[name]})\n"
        if not files and name in CHOSEN:
            used, text = CHOSEN[name]
            files, directory = [os.path.join(HERE, text)], HERE
            head += f"  (ships no licence file; used under {used}, the standard text)\n"
        if not files:
            missing.append(name)
        sections.append(head + texts.cite(files, directory))
        if name in C_LIBRARIES:
            library, sub = C_LIBRARIES[name]
            c_files = license_files(os.path.join(directory, sub), depth=1)
            if not c_files:
                print(f"no licence file found for the bundled {library}", file=sys.stderr)
                return 1
            sections.append(f"{library} (C library compiled into the wheel by {name})\n"
                            + texts.cite(c_files, directory))
    builder = "build.rs" if root == "micro-reader-codecs" else "micro-reader-codecs' build.rs"
    for library, (what, files, statement) in VENDORED.items():
        sections.append(f"{library} (C library compiled into the wheel by {builder}: {what})\n"
                        + (f"  {statement}\n" if statement else "")
                        + texts.cite([os.path.join(HERE, f) for f in files], HERE))
    for library, (where, files, statement) in PORTED.items():
        sections.append(f"{library} (algorithms ported into {where})\n  {statement}\n"
                        + texts.cite([os.path.join(HERE, f) for f in files], HERE))
    body = "".join(f"{RULE}[{number}]\n\n{text}\n" for text, number in texts.numbers.items())
    out = (f"Third-party software in {root} binary distributions\n"
           f"({len(linked)} Rust crates, the C libraries libzstd, libdeflate, OpenJPEG,\n"
           "libjpeg-turbo and jxrlib, and code ported from libjpeg-turbo).\n"
           "Generated by scripts/third_party_licenses.py from Cargo.lock.  Each component\n"
           "lists its licence files; their full texts follow, each distinct text once.\n"
           + RULE + "\n".join(sections) + RULE + "LICENCE TEXTS\n" + body)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(out)
    print(f"{out_path}: {len(linked)} crates, {len(texts.numbers)} distinct licence texts, "
          f"{len(out) // 1024} KB" + (f"; no licence file in: {', '.join(missing)}" if missing else ""))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
