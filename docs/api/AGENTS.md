# API documentation maintenance

Follow the [documentation guide](../AGENTS.md). Keep this directory as
the entry point for callers and link to the existing contract owners.

- Update Python import and signature guidance in the
  [Python reference](../api_reference.md). Verify package exports against
  [`__init__.py`](../../src/alphacogant/__init__.py).
- Update request schemas, errors, limits, or CLI behavior in the
  [agent API guide](../agent_api.md). Check the
  [method registry](../../src/alphacogant/api.py) and
  [CLI parser](../../src/alphacogant/__main__.py).
- Keep internal package responsibilities in the
  [architecture guide](../architecture.md), and local artifact production in
  the [rendering guide](../rendering_and_validation.md).
