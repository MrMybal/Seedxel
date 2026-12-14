"""Exercise a trusted native Seedxel release locally, without GitHub or installation."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Local output of scripts/build_installer.py")
    args = parser.parse_args()
    directory = args.release.resolve()
    windows = os.name == "nt"
    target = "win-x64" if windows else "linux-x64"
    ext = ".exe" if windows else ""
    manifest = json.loads((directory / "update.json").read_text(encoding="utf-8"))
    assert manifest["app_id"] == "mrmybal.seedxel"
    version = manifest["version"]
    archive = directory / f"Seedxel-{version}-{target}-portable.zip"
    with tempfile.TemporaryDirectory(prefix="seedxel-smoke-") as temp:
        work = Path(temp)
        env = dict(os.environ, CYI_SANDBOX=str(work / "sandbox"), CYI_RELEASES_DIR=str(work / "feeds"),
                   PYTHONDONTWRITEBYTECODE="1")
        for key in ("SEEDXEL_SLANGC", "SEEDXEL_SHADER_DIR", "PYTHONPATH"):
            env.pop(key, None)
        source = work / "original"
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(source)
            if not windows:
                for item in bundle.infolist():
                    if item.external_attr >> 16 & 0o111:
                        (source / item.filename).chmod(0o755)
        root = work / "Seedxel moved"
        source.rename(root)
        cli = root / "bin" / ("seedxel-cli" + ext)
        engine = root / "_cyinstall" / ("cyinstall" + ext)

        def run(*cmd):
            return subprocess.check_output(cmd, cwd=work, env=env, text=True, encoding="utf-8", timeout=120)

        for command in ("verify", "startup", "confirm"):
            result = json.loads(run(engine, "--json", command).splitlines()[-1])
            assert result["code"] == 0 and result["version"] == version, result
        raw = run(cli, "gpu-info")
        try:
            gpu = json.loads(raw)
        except ValueError as exc:
            raise RuntimeError(f"Invalid gpu-info response: {raw[:500]!r}") from exc
        assert Path(gpu["slangc"]).samefile(root / "slang" / "bin" / ("slangc" + ext)), gpu
        run(gpu["slangc"], "-version")
        test = Path(__file__).resolve().with_name("test_agent_interfaces.py")
        sdk = root / "python"
        command = [sys.executable, "-u", test, cli]
        if any(sdk.glob("seedxel*.pyd" if windows else "seedxel*.so")):
            command.append(sdk)
        subprocess.run(command, cwd=work, env=env, check=True, timeout=600)
        print(f"Verified the moved {target} portable application and its bundled workers.")


if __name__ == "__main__":
    main()
