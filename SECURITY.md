# Security Policy

## Supported versions

Only the latest release on the default branch is supported.

## Reporting a vulnerability

Please report suspected vulnerabilities privately to the repository owner
through GitHub's private vulnerability reporting (Security tab) rather than
opening a public issue. Include reproduction steps and impact. You should
receive an acknowledgement within a few days; please allow reasonable time
for a fix before public disclosure.

## Scope notes

tiny-inference-runtime is standard-library-only Python with no network access, no
subprocess execution, and no credential handling. Inputs are local files
supplied by the operator; parsers validate sizes and value ranges and raise
`ValueError` on malformed input rather than guessing. Treat any file from an
untrusted source as untrusted data regardless.
