import { copyFile, readFile } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const workspace = fileURLToPath(new URL('.', import.meta.url));
const root = resolve(process.argv[3] || resolve(workspace, '../../CyDoc'));
const action = process.argv[2] || 'build';
if (!['build', 'check'].includes(action)) throw new Error('Expected build or check');
const pkg = JSON.parse(await readFile(resolve(root, 'package.json'), 'utf8'));
if (pkg.name !== 'cydoc' || pkg.version !== '0.2.0') {
  throw new Error('Use a built CyDoc 0.2.0 checkout or unpacked package');
}
const result = spawnSync(process.execPath, [resolve(root, 'tools/cli.mjs'), action, 'cydoc.config.json'],
  { cwd: workspace, stdio: 'inherit' });
if (result.error) throw result.error;
if (result.status !== 0) process.exit(result.status ?? 1);
await copyFile(resolve(root, 'LICENSE'), resolve(workspace, '../Documentation/DocData/CyDoc.LICENSE.txt'));
