# AlphaCOGANT API

Use the [standalone quickstart](../quickstart.md) to install the package and
run a local example. This index routes readers to the current interface
contracts.

| Interface | Where to start |
| --- | --- |
| Python package imports | [Python reference](../api_reference.md) for model types, numerical functions, and source-bound trace helpers. |
| Local Python client and JSONL | [Agent API](../agent_api.md) for `alphacogant.api.Client`, `handle_request`, `alphacogant request`, and the response schema and limits. Use `alphacogant capabilities` to discover callable methods. |
| Command line | [CLI and output behavior](../agent_api.md#use-cli-envelopes-and-publish-files-without-partial-writes) for arguments, files, and status codes. The [CLI parser](../../src/alphacogant/__main__.py) defines the commands. |
| Finite GNN and COGANT interchange | [Bridge contract](../cogant_bridge.md) for model import, matrix export, and trace replay, with [reviewed upstream revisions](../upstream_compatibility.md). |

## Maintainer interfaces

The [architecture guide](../architecture.md) maps internal package
responsibilities and the [model contract](../generative_model_contract.md)
defines the model arrays and observation filtering. The
[artifact inventory](../methods_and_artifacts.md) and
[rendering guide](../rendering_and_validation.md) own manuscript tokens,
figures, and trusted local preflight. These maintenance operations run
through project scripts, outside the bounded request protocol.

- [Generated API index](index.md)
