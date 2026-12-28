# Handwritten Note Router

**Developer tool** · Source under review

Review handwritten notes and prepare routing decisions for local collections.

[Current scope](docs/STATUS.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md)

## Try a small example

Start with [`samples/folio-evidence-request-v0.sample.json`](samples/folio-evidence-request-v0.sample.json).

Trace a sample request to a proposed destination without sending it. Check the extracted text, confidence and recipient. Actual delivery requires a separately matched integration revision.

## Scope and data

Use fictional notes for local review. Integrations with Planner and Prompt Vault have no configured revision, so verified delivery remains unavailable.

Use fictional inputs in a separate workspace. Keep credentials, personal data, exports and backups outside the checkout.

## Check the source

Use a dedicated Python environment that meets the [project requirements](pyproject.toml). Install the Python `build` frontend in that environment before building a wheel. Start in a clean checkout at the repository root.

```sh
python -m build --wheel
```

These checks cover selected components. See [validation boundaries](docs/STATUS.md) before using the results to assess a release.

## License

[Source-available evaluation](LICENSE) applies to the original project material. Third-party components retain their own terms.
