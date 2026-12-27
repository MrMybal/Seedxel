# Package Seedxel with CyInstaller

[Français](README.fr.md) · [Integration guide](https://github.com/MrMybal/CyInstaller/blob/main/Documentation/DocData/guides/CYINSTALLER-INTEGRATION.md)

Build [Studio and the CLI](../README.md#source-and-build) on each target system. Use a Release build, Python 3.10+, CMake and the matching x64 pair `cyinstall` and `cyinstall-ui` from [CyInstaller 0.1.1](https://github.com/MrMybal/CyInstaller/releases/tag/v0.1.1). Extract the pair to `build/cyinstaller` on each machine. Run from the repository root in an x64 Visual Studio developer shell on Windows or with `dpkg-deb` installed on Linux. Use a native Linux temporary directory with Unix permissions on WSL.

## Build each platform

Use a separate build directory and an empty output folder for each release. The package build resolves tools and shaders relative to the installed application. Build third-party static libraries with source path remapping enabled, then run the commands for your platform.

```bat
cmake --preset windows-release -B build/installer-windows -DSEEDXEL_VERSION=0.2.0 -DCMAKE_BUILD_TYPE=Release -DSEEDXEL_PACKAGE_BUILD=ON -DSEEDXEL_BUILD_TESTS=OFF
cmake --build build/installer-windows
python scripts\build_installer.py --engine build\cyinstaller\cyinstall.exe --build-dir build\installer-windows --out build\release-win --previous dist/v0.1.0/update.json
```

```sh
cmake --preset linux-release -B build/installer-linux -DSEEDXEL_VERSION=0.2.0 -DCMAKE_BUILD_TYPE=Release -DSEEDXEL_PACKAGE_BUILD=ON -DSEEDXEL_BUILD_TESTS=OFF
cmake --build build/installer-linux
python3 scripts/build_installer.py --engine build/cyinstaller/cyinstall --build-dir build/installer-linux --out build/release-linux --previous dist/v0.1.0/update.json
```

The script stages only the `SeedxelPayload` CMake component. This includes the Python extension when enabled. Use its matching CPython interpreter for the SDK and put Python on PATH for Python nodes. The Unreal plugin is packaged separately. CyInstaller generates the offline setup, portable ZIP, Linux Debian package and update assets. Keep the whole output.

Test the local archive with `python tests/test_installer.py build/release-win` or `python3 tests/test_installer.py build/release-linux`. Use the same Python as the SDK build. The test extracts and moves the portable copy, verifies the receipt, then exercises MCP and the SDK with bundled workers from a different working directory.

## Assemble a local release

Bring both outputs to one machine. On Linux, run the following commands.

```sh
python3 scripts/build_installer.py --engine build/cyinstaller/cyinstall --combine build/release-win build/release-linux --out dist/v0.2.0 --previous dist/v0.1.0/update.json
cd dist/v0.2.0
sha256sum --check SHA256SUMS.txt
```

For a later release, update `SEEDXEL_VERSION`, the manuals and [CHANGELOG.md](../CHANGELOG.md). Pass `--previous path/to/previous/update.json` to **both builds and the merge**, using the previous combined manifest. Review redistribution terms and test on clean target machines. Keep `assets/LICENSE.txt` in sync with the root GPL license.

No command publishes a release or runs a GitHub workflow. GitHub trust mode verifies assets against the GitHub-hosted manifest without a publisher key. The updater requires public read access to release files. For private distribution, deliver the offline installers or portable archives directly. Do not embed credentials. Automatic checks are opt-in. Studio only launches the engine shipped in its own directory.
