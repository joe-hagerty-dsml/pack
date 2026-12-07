# Security policy

## Scope

`pack` is a numerical library. It does not authenticate users, store
credentials, or open network connections. The realistic security concerns are
supply chain and untrusted input.

## Reporting a vulnerability

Report privately through GitHub's
[security advisories](https://github.com/joe-hagerty-dsml/pack/security/advisories/new)
rather than a public issue. Expect an acknowledgment within a week.

## What is in scope

- Code execution through deserialization of untrusted inputs
- Dependency vulnerabilities reachable from library code paths
- Resource exhaustion reachable from documented API calls

## What is not

- Denial of service from deliberately pathological array sizes
- Numerical inaccuracy (report those as defects; see [docs/uat.md](docs/uat.md))
- Issues in optional accelerator backends, which belong upstream
