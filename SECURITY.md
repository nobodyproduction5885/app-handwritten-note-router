# Security policy for Handwritten Note Router

## Reporting a problem

Use [GitHub private reporting](https://github.com/nobodyproduction5885/app-handwritten-note-router/security/advisories/new) if the repository offers it. If the form is unavailable, open an issue asking only for a private contact. Keep technical details private until a channel is agreed.

Include the affected commit, operating system, dependency versions, impact and a minimal example using fictional data. Remove credentials, identifying details, logs containing personal paths and private project files. Never post sensitive material in a public issue.

## Review scope

Reports about the current default branch are useful for this source edition. No release support window or response time is guaranteed. See the [project limits](docs/STATUS.md).

Use fictional notes for local review. Integrations with Planner and Prompt Vault have no configured revision, so verified delivery remains unavailable.

Use an isolated copy for evaluation. Inspect installation scripts and dependencies before enabling them. Keep local listeners on loopback unless you have reviewed authentication and network access. Protect backups independently from the checkout.

## Optional image support

The base installation does not require Pillow. Keep the image extra disabled when working only with text. If you need images, use trusted samples and check the installed Pillow version against [the ImageMath advisory](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9). The advisory lists 13.1.0 as the fixed version. Avoid the affected evaluator and update when a patched build is available.
