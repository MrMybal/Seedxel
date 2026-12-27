# Créer les paquets Seedxel avec CyInstaller

[English](README.md) · [Guide d’intégration](https://github.com/MrMybal/CyInstaller/blob/main/Documentation/DocData/guides/CYINSTALLER-INTEGRATION.fr.md)

Compilez [Studio et la CLI](../README.fr.md#sources-et-compilation) sur chaque système cible. Utilisez une compilation Release, Python 3.10 ou plus récent, CMake et les deux exécutables x64 `cyinstall` et `cyinstall-ui` de [CyInstaller 0.1.1](https://github.com/MrMybal/CyInstaller/releases/tag/v0.1.1). Extrayez-les dans `build/cyinstaller` sur chaque machine. Depuis la racine du dépôt, utilisez une console développeur Visual Studio x64 sous Windows. Sous Linux, installez `dpkg-deb`. Sous WSL, choisissez un dossier temporaire Linux qui prend en charge les permissions Unix.

## Construire chaque version

Utilisez un dossier de compilation distinct et un dossier de sortie vide pour chaque version. Cette configuration recherche les outils et les shaders à partir du dossier de l’application installée. Compilez les bibliothèques statiques tierces en remplaçant les chemins absolus des sources, puis lancez les commandes correspondant à votre système.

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

Le script prépare le composant CMake `SeedxelPayload` avec l’extension Python si elle est activée. Utilisez la version de CPython correspondante pour le SDK et ajoutez Python au PATH pour les nœuds Python. Le plugin Unreal se distribue séparément. CyInstaller génère les installeurs hors ligne, les ZIP portables, le paquet Debian sous Linux et les fichiers de mise à jour. Conservez toute la sortie.

Testez l’archive avec `python tests/test_installer.py build/release-win` ou `python3 tests/test_installer.py build/release-linux`. Utilisez la version de Python qui a servi à la compilation du SDK. Le test extrait et déplace la copie portable, vérifie le reçu, puis teste MCP et le SDK avec les scripts embarqués depuis un dossier de travail distinct.

## Assembler une version locale

Rassemblez les deux dossiers sur une machine. Sous Linux, exécutez les commandes suivantes.

```sh
python3 scripts/build_installer.py --engine build/cyinstaller/cyinstall --combine build/release-win build/release-linux --out dist/v0.2.0 --previous dist/v0.1.0/update.json
cd dist/v0.2.0
sha256sum --check SHA256SUMS.txt
```

Pour une version ultérieure, actualisez `SEEDXEL_VERSION`, les manuels et [CHANGELOG.md](../CHANGELOG.md). Ajoutez `--previous chemin/vers/precedente/update.json` **aux deux constructions et à la fusion**, en utilisant le manifeste combiné précédent. Vérifiez les conditions de redistribution et testez sur des machines vierges. Gardez `assets/LICENSE.txt` identique à la licence GPL à la racine.

Ces commandes restent locales et ne lancent aucun workflow GitHub. Le mode GitHub vérifie les fichiers à partir du manifeste hébergé sur GitHub sans clé d’éditeur. Les mises à jour en ligne exigent un accès public en lecture aux fichiers de version. Pour une diffusion privée, transmettez directement les installeurs hors ligne ou les archives portables. N’intégrez aucun identifiant. La recherche automatique est facultative. Studio utilise exclusivement le moteur livré avec sa propre copie.
