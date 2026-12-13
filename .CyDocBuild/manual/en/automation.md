---
id: automation
title: Automate a session
description: Discover operator parameters and keep a graph alive with MCP.
section: User guide
order: 5
revision: 1
---

## Discover operations {#discover}

Run `seedxel-cli describe` to list operations and their argument schemas. To inspect the node types, create a UTF-8 file named `args.json` containing only `{}`. Then run

```sh
seedxel-cli invoke graph.list_operators args.json
```

Find `terrain.generate_gpu` and inspect the names and defaults under `params`. The **operation** `graph.add_node` edits a graph. The **operator** `terrain.generate_gpu` identifies a node in that graph.

## Keep changes across calls {#session}

Each `invoke` process starts with its own demo graph. To keep edits, configure a trusted local MCP client to launch the absolute path to `seedxel-cli` with the single argument `mcp` and the **stdio** transport. Leave standard output for protocol messages.

1. Call `graph.get` with `{}`. Locate the ID of the terrain generator.
2. Call `graph.set_param` to change the seed. For node 1 use `{"node_id":1,"param":"seed","value":1338}`. Substitute the ID you found.
3. Call `graph.cook` with `{}` to evaluate the output. Check `ok`, then call `graph.get` again to retrieve the changed graph before closing the session.

Use a dedicated working directory. The session can write exports and run graph code. Only load trusted graphs and limit the client’s access to the files it needs.

For control within a script, see [Python sessions](doc:python#preview).
