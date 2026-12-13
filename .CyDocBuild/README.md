# Rebuild the Seedxel manual

Use Node.js 22+ and a built [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0) checkout. Run `npm ci` and `npm run build` inside that checkout first. From the Seedxel root, with the two checkouts side by side, run

```sh
node .CyDocBuild/build.mjs build
node .CyDocBuild/build.mjs check
```

Append the path to the built CyDoc directory as the last argument if needed. Both commands write the export and its license notice. Edit the English sources first, then update the French text and matching revision, page, heading and media IDs. Keep all of `Documentation/` together. The HTML reader works directly from disk.
