#!/usr/bin/env python3
"""Build a native CyInstaller release or combine the two local releases. Never uploads files."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / ".cyinstaller" / "cyinstaller.json"
CHANGELOG = ROOT / "CHANGELOG.md"
WINDOWS = os.name == "nt"
TARGET = "win-x64" if WINDOWS else "linux-x64"
EXE = ".exe" if WINDOWS else ""
ENGINE_VERSION = "0.1.1"


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def run(*args, **kwargs):
    return subprocess.run([str(x) for x in args], check=True, **kwargs)


def metadata(folder):
    return json.loads((folder / "update.json").read_text(encoding="utf-8"))


def verify(folder, version, targets):
    info = metadata(folder)
    if (info["app_id"] != "mrmybal.seedxel" or info["version"] != version
            or info["signing"] != {"mode": "github"} or set(info["assets"]) != targets):
        raise ValueError(f"Unexpected release metadata in {folder}")
    if json.loads((folder / "cyinstaller.json").read_text(encoding="utf-8")) != json.loads(
            MANIFEST.read_text(encoding="utf-8")):
        raise ValueError("The application manifest differs from the source manifest")
    expected = {"cyinstaller.json", "update.json", "SHA256SUMS.txt"}
    for target, assets in info["assets"].items():
        required = {"payload", "engine", "setup", "portable", "portable_payload"}
        if target == "linux-x64":
            required.add("deb")
        if set(assets) != required:
            raise ValueError(f"Incomplete release for {target}")
        for asset in assets.values():
            name = asset["file"]
            if Path(name).name != name or "\\" in name or name in expected:
                raise ValueError(f"Invalid asset name {name}")
            expected.add(name)
            path = folder / name
            if path.is_symlink() or path.stat().st_size != asset["size"] or digest(path) != asset["sha256"]:
                raise ValueError(f"Bad size or SHA-256 for {name}")
        prefix = f"Seedxel-{version}-{target}"
        suffixes = ["-setup.exe"] if target == "win-x64" else ["-setup.run", ".deb"]
        for suffix in suffixes:
            if not (folder / (prefix + suffix)).is_file():
                raise ValueError(f"Missing installer {prefix}{suffix}")
        ext = ".exe" if target == "win-x64" else ""
        with zipfile.ZipFile(folder / (prefix + "-portable.zip")) as archive:
            for name in ("bin/seedxel-studio" + ext, "bin/seedxel-cli" + ext,
                         "_cyinstall/cyinstall" + ext, "_cyinstall/cyinstall-ui" + ext,
                         "CyInstallerUpdate" + ext, "slang/bin/slangc" + ext):
                member = archive.getinfo(name)
                if not ext and not (member.external_attr >> 16) & 0o111:
                    raise ValueError(f"Missing execute permission on {name}")
            receipt = json.loads(archive.read("_cyinstall/app-install.json"))
            if not receipt["portable"] or receipt["app_id"] != info["app_id"] or receipt["install_dir"] != ".":
                raise ValueError("Wrong portable receipt")
    for path in folder.iterdir():
        if path.name not in expected or not path.is_file() or path.is_symlink():
            raise ValueError(f"Unexpected file in release: {path.name}")


def build(engine, build_dir, output, previous):
    cache = (build_dir / "CMakeCache.txt").read_text(encoding="utf-8")
    if "SEEDXEL_PACKAGE_BUILD:BOOL=ON" not in cache.splitlines():
        raise ValueError("Configure a separate release build with -DSEEDXEL_PACKAGE_BUILD=ON")
    match = re.search(r"^SEEDXEL_VERSION:STRING=(.+)$", cache, re.M)
    if not match:
        raise ValueError("Configure a Seedxel build first")
    version = match[1].strip()
    if not re.search(rf"^## \[{re.escape(version)}\]", CHANGELOG.read_text(encoding="utf-8"), re.M):
        raise ValueError(f"Missing changelog entry for {version}")
    if not engine.with_name("cyinstall-ui" + EXE).is_file():
        raise ValueError("Place the matching cyinstall-ui beside cyinstall")
    with tempfile.TemporaryDirectory(prefix="seedxel-payload-", dir=output.parent if WINDOWS else None) as tmp:
        payload = Path(tmp) / "app"
        # dpkg-deb requires Unix permissions, even when --out is on an NTFS mount.
        staged = Path(tmp) / "release"
        run("cmake", "--install", build_dir, "--component", "SeedxelPayload", "--prefix", payload,
            *([] if WINDOWS else ["--strip"]), stdout=subprocess.DEVNULL)
        required = ["bin/seedxel-studio" + EXE, "bin/seedxel-cli" + EXE,
                    "slang/bin/slangc" + EXE, "shaders/terrain_height.comp.spv",
                    "shaders/viewport_3d.frag.spv", "Documentation/Documentation.html",
                    "scripts/genai_bridge/seedxel_genai_worker.py", "LICENSE"]
        if WINDOWS:
            required += ["bin/msvcp140.dll", "bin/msvcp140_atomic_wait.dll", "bin/vcruntime140_1.dll"]
        for name in required:
            if not (payload / name).is_file():
                raise FileNotFoundError(f"Incomplete payload: {name}")
        # Also catch absolute __FILE__ strings from linked static libraries.
        roots = {ROOT, build_dir, Path.home()}
        prefixes = [path.as_posix().lower().encode(encoding)
                    for path in roots for encoding in ("utf-8", "utf-16le")]
        binaries = [payload / name for name in required[:2]]
        binaries.extend((payload / "python").glob("seedxel*.pyd" if WINDOWS else "seedxel*.so"))
        for binary in binaries:
            data = binary.read_bytes().lower().replace(b"\\", b"/")
            if any(prefix in data for prefix in prefixes):
                raise ValueError(f"Local build path in {binary.name}. Check source path mappings.")
        if (payload / "_cyinstall").exists():
            raise ValueError("Only CyInstaller may supply _cyinstall")
        if not WINDOWS:
            # Mounted Windows drives may report every resource as executable.
            for path in payload.rglob("*"):
                if path.is_file():
                    path.chmod(0o755 if path.parent.name == "bin" else 0o644)
        run(engine, "release", "--manifest", MANIFEST, "--changelog", CHANGELOG, "--version", version,
            "--app-dir", payload, "--out", staged, "--platform", TARGET, "--no-websetup", *previous)
        verify(staged, version, {TARGET})
        for asset in staged.iterdir():
            shutil.copy2(asset, output / asset.name)


def combine(engine, inputs, output, previous):
    version = metadata(inputs[0])["version"]
    targets = set()
    for part in inputs:
        incoming = set(metadata(part)["assets"])
        if len(incoming) != 1 or targets & incoming:
            raise ValueError("Supply one native release for each platform")
        verify(part, version, incoming)
        targets.update(incoming)
        for path in part.iterdir():
            if path.name in ("SHA256SUMS.txt", "update.json"):
                continue
            dest = output / path.name
            if not path.is_file() or path.is_symlink() or (dest.exists() and digest(path) != digest(dest)):
                raise ValueError(f"Unexpected or conflicting asset {path.name}")
            if not dest.exists():
                shutil.copy2(path, dest)
    run(engine, "release-manifest", "--manifest", output / "cyinstaller.json", "--changelog", CHANGELOG,
        "--version", version, "--assets", output, *previous)
    verify(output, version, {"win-x64", "linux-x64"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--build-dir", type=Path, help="Native CMake build with Studio and CLI")
    source.add_argument("--combine", nargs=2, type=Path, metavar=("WINDOWS", "LINUX"))
    parser.add_argument("--engine", type=Path, required=True, help="Trusted local cyinstall executable")
    parser.add_argument("--out", type=Path, required=True, help="New or empty destination")
    parser.add_argument("--previous", type=Path, help="Previous update.json after the first release")
    args = parser.parse_args()
    if platform.system() not in ("Windows", "Linux") or platform.machine().lower() not in ("amd64", "x86_64"):
        parser.error("Seedxel packages target native x64 Windows and Linux builds")
    engine = args.engine.resolve(strict=True)
    version = run(engine, "--version", capture_output=True, text=True).stdout.strip()
    if version != ENGINE_VERSION:
        parser.error(f"Expected CyInstaller {ENGINE_VERSION}, got {version}")
    if (MANIFEST.parent / "assets" / "LICENSE.txt").read_bytes().splitlines() != (ROOT / "LICENSE").read_bytes().splitlines():
        parser.error("Synchronize the installer license with LICENSE")
    run(engine, "manifest", "validate", MANIFEST)
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Choose an empty release directory")
    previous = ["--previous", args.previous.resolve(strict=True)] if args.previous else []
    if args.combine:
        combine(engine, args.combine, output, previous)
    else:
        build(engine, args.build_dir.resolve(), output, previous)
    sums = "".join(f"{digest(path)}  {path.name}\n" for path in sorted(output.iterdir())
                   if path.name != "SHA256SUMS.txt" and path.is_file())
    (output / "SHA256SUMS.txt").write_text(sums, encoding="utf-8", newline="\n")
    print(f"Verified Seedxel release in {output}")


if __name__ == "__main__":
    main()
