# Handwritten Note Router · Current scope

Review handwritten notes and prepare routing decisions for local collections.

Use fictional notes for local review. Integrations with Planner and Prompt Vault have no configured revision, so verified delivery remains unavailable.

## Validation boundaries

Start with the [source instructions](../README.md) and the [example or implementation](../samples/folio-evidence-request-v0.sample.json). Compare the observed result with the expected behavior before relying on it.

Run `python scripts/check-public-source.py` with Python 3.10 or later for an offline link and inventory check. It does not install dependencies, start a service or validate application behavior.

## Roadmap and limits

The status labels below come from source or project notes. A TODO records an idea without a delivery date or commitment.

- **Disabled** · Planner and Prompt Vault destination revisions are unconfigured. [Source](../note_router/operational/destinations.py)

## Test references

- [`tests/test_backup.py`](../tests/test_backup.py)
- [`tests/test_backup_v02_compat.py`](../tests/test_backup_v02_compat.py)
- [`tests/test_canonical_cli.py`](../tests/test_canonical_cli.py)

## Reporting results

Record the commit, operating system, tool versions, exact command and observed output. Distinguish source checks from interactive use, installation and release qualification. Mark checks that require unavailable inputs as unverified.
