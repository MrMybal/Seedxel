#!/usr/bin/env python3
"""
Seedxel Release Packager (Windows & Linux)
Produces strictly separated release artifacts respecting dual licensing:
  1. dist/Seedxel-GPLv3/    -> Application binaries (seedxel-studio, seedxel-cli), compiled SPIR-V shaders,
                               Python extension module, AI training scripts, and .sxa preset library.
  2. dist/SeedxelUE-MIT.zip -> Standalone MIT-licensed Unreal Engine 5.5+ plugin (verified 0 GPL includes!).
"""
import argparse
import pathlib
import shutil
import sys
import zipfile


def plugin_sources(ue_dir: pathlib.Path):
    plugin = ue_dir / "SeedxelUE"
    yield ue_dir / "LICENSE"
    yield plugin / "README.md"
    yield plugin / "SeedxelUE.uplugin"
    for path in sorted((plugin / "Source").rglob("*")):
        if path.is_file() and path.suffix.lower() in {".h", ".hpp", ".cpp", ".cs"}:
            yield path


def verify_ue_mit_isolation(ue_dir: pathlib.Path) -> None:
    forbidden = ['"sx/', '<sx/', 'GPL-3.0', 'GNU General Public License']
    checked = 0
    for p in plugin_sources(ue_dir):
        text = p.read_text(encoding='utf-8')
        for token in forbidden:
            if token in text and p.name.lower() != 'readme.md':
                raise RuntimeError(f"MIT license isolation violation in {p}: found '{token}'")
        checked += 1
    if checked < 6:
        raise RuntimeError(f"Expected >= 6 files in SeedxelUE plugin, found {checked}")
    print(f"[OK] Checked {checked} SeedxelUE plugin files for Seedxel includes and GPL markers.")


def main() -> int:
    ap = argparse.ArgumentParser(description="Package Seedxel GPLv3 app + standalone MIT SeedxelUE plugin.")
    ap.add_argument("--repo-root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--build-dir", default="build/windows-release")
    ap.add_argument("--out-dir", default="dist")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    repo = pathlib.Path(args.repo_root).resolve()
    bdir = (repo / args.build_dir).resolve()
    odir = (repo / args.out_dir).resolve()
    ue_root = repo / "integrations" / "unreal_plugin"

    verify_ue_mit_isolation(ue_root)
    if args.verify_only:
        return 0

    odir.mkdir(parents=True, exist_ok=True)

    # 1. Package strictly standalone MIT SeedxelUE.zip
    ue_zip = odir / "SeedxelUE-MIT.zip"
    with zipfile.ZipFile(ue_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for full in plugin_sources(ue_root):
            zf.write(full, full.relative_to(ue_root))
    print(f"[OK] Packaged standalone MIT Unreal 5.5+ plugin -> {ue_zip}")

    # 2. Package GPLv3 Seedxel portable bundle
    app_dir = odir / "Seedxel-GPLv3"
    if app_dir.exists():
        shutil.rmtree(app_dir)
    (app_dir / "bin").mkdir(parents=True, exist_ok=True)
    (app_dir / "shaders").mkdir(parents=True, exist_ok=True)

    for exe_name in ("seedxel-cli.exe", "seedxel-studio.exe", "seedxel-cli", "seedxel-studio"):
        src = bdir / "bin" / exe_name
        if src.exists():
            shutil.copy2(src, app_dir / "bin" / exe_name)

    shader_src = bdir / "shaders"
    if shader_src.exists():
        for spv in shader_src.glob("*.spv"):
            shutil.copy2(spv, app_dir / "shaders" / spv.name)

    py_dir = app_dir / "python"
    (py_dir / "seedxel_ai").mkdir(parents=True)
    for module in (bdir / "python").glob("seedxel.*"):
        if module.suffix in {".pyd", ".so"}:
            shutil.copy2(module, py_dir)
    for script in (repo / "python" / "seedxel_ai").glob("*.py"):
        shutil.copy2(script, py_dir / "seedxel_ai")
    workers = app_dir / "scripts" / "genai_bridge"
    workers.mkdir(parents=True)
    for script in (repo / "scripts" / "genai_bridge").glob("*.py"):
        shutil.copy2(script, workers)
    shutil.copytree(repo / "assets" / "presets", app_dir / "assets" / "presets", dirs_exist_ok=True)
    shutil.copytree(repo / "Documentation", app_dir / "Documentation")
    for name in ("LICENSE", "README.md", "README.fr.md", "VERSION.md", "VERSION.fr.md"):
        shutil.copy2(repo / name, app_dir / name)

    print(f"[OK] Packaged GPLv3 Seedxel bundle -> {app_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
