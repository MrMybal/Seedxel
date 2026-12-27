<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel hors ligne</a><br>
      <a href="https://github.com/MrMybal/Seedxel">Dépôt GitHub</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>Création de mondes procéduraux</strong><br>
      <sub>Studio · CLI · Python · MCP</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de l’application</sub><br><a href="LICENSE"><strong>GPL-3.0-or-later</strong></a></p>
      <p><sub>Version publiée</sub><br><a href="VERSION.fr.md"><strong>0.2.0</strong></a><br><a href="https://github.com/MrMybal/Seedxel/releases/tag/v0.2.0">Télécharger</a></p>
      <sub>Windows · Linux</sub>
    </td>
  </tr>
</table>

<h1 align="center">Seedxel</h1>

Seedxel est un éditeur et un moteur en ligne de commande écrits en C++20 pour les artistes et les développeurs de mondes procéduraux. Partez d’un champ de hauteur, tracez des routes sur les versants, puis peuplez le quartier de bâtiments et d’arbres. Enregistrez le graphe pour revenir sur un choix ou calculer une autre vue par script.

> **Seedxel 0.2.0** · Explorez les intérieurs, faites pousser une forêt et rejouez la destruction d’un bâtiment. Le calcul du relief et des aperçus sur CPU utilise désormais plusieurs cœurs. Consultez les [notes de version et limites](VERSION.fr.md) et le [journal des modifications](CHANGELOG.md).

[![Rendu Seedxel d’un quartier avec des rues en pente, des arbres et un lac](Documentation/DocData/assets/unified.png)](Documentation/DocData/assets/unified.png)

*Démo Unified World Showcase de la version 0.1.0. Dans la version 0.2.0, la même graine peut produire un paysage différent.*

## Du terrain au quartier

Dans Studio, choisissez **Graph → Load Unified World Showcase**. Alternez entre la perspective et les vues par couche pour repérer les endroits où une route coupe un versant. Sélectionnez un nœud antérieur comme sortie pour examiner le relief avant la création des routes. Enregistrez le graphe au format `.sxg` pour poursuivre vos modifications.

Activez **3D Perspective** et augmentez **Section (m)** pour voir l’intérieur des bâtiments. Essayez de [faire pousser une forêt](Documentation/Documentation.html#/fr/city/forest) le long des routes ou de [déclencher une explosion](Documentation/Documentation.html#/fr/destruction/blast). Le panneau [Destruction Timeline](Documentation/Documentation.html#/fr/studio/timeline) permet de suivre l’effondrement image par image.

Les mêmes outils permettent de créer un paysage hivernal. La démo d’hydrologie fait circuler l’eau dans les vallées et ajoute une couverture neigeuse selon la saison.

[![Cours d’eau et lacs de la démonstration hivernale](Documentation/DocData/assets/winter.png)](Documentation/DocData/assets/winter.png)

- **Terrains et volumes** — Simulez l’érosion du sol et du socle rocheux, faites apparaître les strates et les éboulis et générez des cascades. Peignez des masques dans la vue 3D, chargez le terrain par tuiles ou sculptez des grottes avec des champs de distance signée.
- **Villes et paysages** — Tracez des routes ou générez des réseaux avec ronds-points, viaducs, tunnels, voies ferrées et quais. Appliquez des règles CGA aux îlots et aux façades modulaires percées de portes et fenêtres. Aménagez les intérieurs, puis placez des fermes, des pylônes et des forêts qui vieillissent avec les années.
- **Rendu et simulation** — Visualisez la scène avec Vulkan ou le moteur optionnel Cyveyl, réglez la lumière et la pluie, puis simulez la circulation, la foule, les fluides ou les tissus. Détruisez des bâtiments par explosion, séisme, incendie ou inondation. Exportez les animations en USD et en textures d’animation de sommets.
- **Échanges** — Importez des fichiers FBX et Blender, échangez des maillages GLB, OBJ et USDA et exportez des cartes EXR ou une scène GLB avec textures PBR. Envoyez les mises à jour au plugin Unreal Engine 5.5+ par Live Link sur `127.0.0.1:47821`.
- **Automatisation** — Lancez `seedxel-cli mcp` sur les flux standard ou appelez `session.invoke("graph.list_operators")` dans le SDK Python. Le [guide des agents](Documentation/Documentation.html#/fr/automation) couvre l’édition, le rendu et Live Link. Le [guide Python](Documentation/Documentation.html#/fr/python) explique comment utiliser les modèles facultatifs.

---

## Installation

| Système x64 | Installation hors ligne | Version portable |
| --- | --- | --- |
| Windows | [Setup.exe](https://github.com/MrMybal/Seedxel/releases/download/v0.2.0/Seedxel-0.2.0-win-x64-setup.exe) | [ZIP](https://github.com/MrMybal/Seedxel/releases/download/v0.2.0/Seedxel-0.2.0-win-x64-portable.zip) |
| Linux | [Setup.run](https://github.com/MrMybal/Seedxel/releases/download/v0.2.0/Seedxel-0.2.0-linux-x64-setup.run) · [Debian](https://github.com/MrMybal/Seedxel/releases/download/v0.2.0/Seedxel-0.2.0-linux-x64.deb) | [ZIP](https://github.com/MrMybal/Seedxel/releases/download/v0.2.0/Seedxel-0.2.0-linux-x64-portable.zip) |

Utilisez un pilote Vulkan 1.3, y compris pour le rendu hors écran. Studio nécessite une session graphique. Le [manuel](Documentation/Documentation.html#/fr/overview) se lit sans compilation. Ouvrez `Documentation/Documentation.html` depuis le disque en gardant `DocData` à côté. GitHub affiche le code source du fichier HTML.

Avec un paquet CyInstaller, lancez le programme d’installation hors ligne (`-setup.exe` sous Windows ou `-setup.run` sous Linux), installez le paquet Debian ou extrayez tout le ZIP `-portable.zip` dans un dossier accessible en écriture. Lancez `bin/seedxel-studio` et gardez `_cyinstall` à côté de `bin`. Les copies portables conservent les réglages dans `UserData` et les projets dans `Projects`. Consultez [les mises à jour et la récupération](Documentation/Documentation.html#/fr/studio/updates) et [la création des paquets](.cyinstaller/README.fr.md).

**Depuis la version 0.1.0**, sauvegardez les graphes et les exports, puis choisissez **Help → Check for updates…** dans Studio. Pour une copie portable, vous pouvez aussi lancer `CyInstallerUpdate`. [Recalculez une copie du graphe](Documentation/Documentation.html#/fr/troubleshooting/upgrade) avant de remplacer les fichiers d’origine. Le relief, les rivières et la végétation peuvent changer à graine identique.

Sous Linux, rendez le fichier `.run` exécutable avant de le lancer. Si vous avez installé le paquet Debian, mettez-le à jour avec le nouveau `.deb`. L’extension Python fournie nécessite CPython 3.12 x64.

## Sources et compilation

Prévoyez Git, CMake 3.25 ou supérieur pour les préréglages au format 6, Ninja et un compilateur C++20. Installez Python 3.10 ou supérieur avec ses fichiers de développement pour compiler l’extension facultative. La première configuration télécharge les dépendances manquantes et le compilateur Slang. Vous pouvez faire pointer `SEEDXEL_SLANG_DIR` vers une installation locale contenant `bin/slangc`.

```sh
git clone https://github.com/MrMybal/Seedxel.git
cd Seedxel
```

### Windows x64

Exécutez ces commandes dans une invite de développement x64 de Visual Studio 2022.

```bat
cmake --preset windows-release
cmake --build --preset windows-release
ctest --preset windows-release --output-on-failure
build\windows-release\bin\seedxel-cli.exe gpu-info
build\windows-release\bin\seedxel-studio.exe
```

### Linux x64

Installez les paquets de développement pour le fenêtrage SDL et Vulkan de votre distribution. La [liste des paquets Ubuntu](.github/ci.yml.example) peut servir de point de départ.

```sh
cmake --preset linux-release
cmake --build --preset linux-release
ctest --preset linux-release --output-on-failure
./build/linux-release/bin/seedxel-cli gpu-info
./build/linux-release/bin/seedxel-studio
```

<details>
<summary>Compilation sans interface et bibliothèques facultatives</summary>

Utilisez `headless-release` dans les trois commandes de préréglage pour omettre Studio. Ajoutez `-DSEEDXEL_BUILD_PYTHON=OFF` à la configuration pour exclure l’extension. CMake recherche CyMCPSDK et CyUI dans les dépôts voisins avant de télécharger les révisions indiquées. Utilisez `FETCHCONTENT_SOURCE_DIR_<NAME>` pour fournir des sources locales.

La [configuration des dépendances](cmake/SeedxelDeps.cmake) détecte les bibliothèques moteur facultatives sous `SEEDXEL_CYNGINE_ROOT`. L’[exemple de compilation autonome](.github/ci.yml.example) répertorie les options pour les désactiver. Exécutez la suite de tests complète en local sur un appareil compatible Vulkan.

</details>

### Effectuer un rendu sans Studio

Ajoutez le dossier `bin` de la compilation au PATH ou utilisez le chemin complet de l’exécutable.

```sh
seedxel-cli render-3d unified --out town.png --width 1024 --height 768 --export-glb town.glb
seedxel-cli demo --graph valley.sxg --out terrain.png --exr height.exr --glb ground.glb
seedxel-cli cook valley.sxg --preview slope.png --viz 2
```

La première commande exporte la [scène complète](Documentation/Documentation.html#/fr/exports/scene). La deuxième enregistre le terrain modifiable et son maillage. Si vous rouvrez un ancien graphe, [vérifiez les réglages de génération et d’import](Documentation/Documentation.html#/fr/troubleshooting/upgrade) avant de remplacer vos exports.

Ouvrez uniquement des graphes de confiance. Un nœud `python.wrangle` peut exécuter du code Python local.

---

## Licence

Seedxel est distribué sous [licence publique générale GNU, version 3 ou ultérieure](LICENSE) (`GPL-3.0-or-later`). Le [plugin indépendant SeedxelUE](integrations/unreal_plugin/SeedxelUE/README.md) conserve sa [licence MIT](integrations/unreal_plugin/LICENSE) et appelle la CLI dans un processus séparé.

### Composants

Cet index complète les notices intégrales distribuées avec les composants.

| Bibliothèque · sources | Licence · texte | Utilisation |
| --- | --- | --- |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 / MIT](https://github.com/KhronosGroup/Vulkan-Headers/blob/main/LICENSE.md) | Déclarations Vulkan, conditions selon les fichiers |
| [volk](https://github.com/zeux/volk) · [VMA](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) | [MIT](https://github.com/zeux/volk/blob/master/LICENSE.md) · [MIT](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/blob/v3.2.1/LICENSE.txt) | Chargement de Vulkan et mémoire GPU |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/master/LICENSE) | Compilation des shaders pendant la construction et à l’exécution |
| [stb](https://github.com/nothings/stb) · [ufbx](https://github.com/ufbx/ufbx) | [MIT ou domaine public](https://github.com/nothings/stb/blob/master/LICENSE) · [MIT ou Unlicense](https://github.com/ufbx/ufbx/blob/v0.18.0/LICENSE) | Écriture PNG et import FBX |
| [TinyEXR](https://github.com/syoyo/tinyexr) · [miniz](https://github.com/syoyo/tinyexr/tree/v1.0.9/deps/miniz) | [BSD-3-Clause, OpenEXR](https://github.com/syoyo/tinyexr/blob/v1.0.9/tinyexr.h) · [MIT](https://github.com/syoyo/tinyexr/blob/v1.0.9/deps/miniz/miniz.c) | Échanges EXR et compression |
| [CyMCPSDK](https://github.com/MrMybal/CyMCPSDK) · [nlohmann/json](https://github.com/nlohmann/json) | [MIT](https://github.com/MrMybal/CyMCPSDK/blob/HEAD/LICENSE) · [MIT](https://github.com/nlohmann/json/blob/HEAD/LICENSE.MIT) | MCP, sérialisation des graphes et outils JSON |
| [cpp-httplib](https://github.com/yhirose/cpp-httplib) · [PicoSHA2](https://github.com/okdshin/PicoSHA2) · [libcurl](https://curl.se/libcurl/) | [MIT](https://github.com/yhirose/cpp-httplib/blob/HEAD/LICENSE) · [MIT](https://github.com/okdshin/PicoSHA2/blob/HEAD/LICENSE) · [curl](https://curl.se/docs/copyright.html) | Dépendances du SDK, modules HTTP facultatifs |
| [SDL3](https://github.com/libsdl-org/SDL) · [Dear ImGui](https://github.com/ocornut/imgui) · [CyUI](https://github.com/MrMybal/CyUI) | [zlib](https://github.com/libsdl-org/SDL/blob/release-3.2.10/LICENSE.txt) · [MIT](https://github.com/ocornut/imgui/blob/HEAD/LICENSE.txt) · [MIT](https://github.com/MrMybal/CyUI/blob/HEAD/LICENSE) | Fenêtres, saisie et composants de Studio |
| [Python](https://www.python.org/) · [nanobind](https://github.com/wjakob/nanobind) · [robin-map](https://github.com/Tessil/robin-map) | [PSF](https://docs.python.org/3/license.html) · [BSD-3-Clause](https://github.com/wjakob/nanobind/blob/v2.5.0/LICENSE) · [MIT](https://github.com/Tessil/robin-map/blob/HEAD/LICENSE) | Extension et scripts facultatifs |
| [CySokl](https://github.com/MrMybal/CySokl) · [CySkalyr](https://github.com/MrMybal/CySkalyr) · [Cyphys](https://github.com/MrMybal/Cyphys) · [Cyprism](https://github.com/MrMybal/Cyprism) · [CyVekyr](https://github.com/MrMybal/CyVekyr) · [CyKine](https://github.com/MrMybal/CyKine) | [MIT](https://opensource.org/license/mit) | Adaptateurs facultatifs de calcul, physique, maillage, navigation et animation |
| [CyNNL](https://github.com/MrMybal/CyNNL) · [CyNSD](https://github.com/MrMybal/CyNSD) · [CyNCH](https://github.com/MrMybal/CyNCH) · [CyNFS](https://github.com/MrMybal/CyNFS) · [CyNSB](https://github.com/MrMybal/CyNSB) | [MIT](https://opensource.org/license/mit) | Bibliothèques facultatives d’apprentissage et de simulation |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0) | [MIT](Documentation/DocData/CyDoc.LICENSE.txt) | Lecteur hors ligne et génération du manuel |
| [Marked](https://github.com/markedjs/marked) · [Prism](https://github.com/PrismJS/prism) · [esbuild](https://github.com/evanw/esbuild) | [MIT + Markdown BSD-3-Clause](https://github.com/markedjs/marked/blob/v17.0.6/LICENSE.md) · [MIT](https://github.com/PrismJS/prism/blob/HEAD/LICENSE) · [MIT](https://github.com/evanw/esbuild/blob/HEAD/LICENSE.md) | Génération du manuel uniquement |

## Références

- [Guide de Studio](Documentation/Documentation.html#/fr/studio/graph) · [CLI](Documentation/Documentation.html#/fr/cli/cook) · [Python](Documentation/Documentation.html#/fr/python/preview)
- [Préréglages](assets/presets) · [Notes de version](VERSION.fr.md) · [Signaler un problème](https://github.com/MrMybal/Seedxel/issues)
