# Plugin protocol example

`uppercase_plugin.py` demonstrates the framed plugin protocol SDK. It is a
developer example, not an installable DataForge plugin. Desktop V1.1 only runs
entrypoints explicitly allowlisted by the first-party registry; it does not
load or execute this example or plugins from arbitrary repositories.

From the repository root, with the project source on `PYTHONPATH`, run:

```sh
PYTHONPATH=src python examples/plugins/uppercase_plugin.py
```

The program waits for a DataForge protocol peer on standard input/output. It
does not open a network listener or make network requests.
