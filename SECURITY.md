# Security policy

WarmCtx is a localhost, single-user tool. It is not designed to be exposed to an untrusted network
or to isolate tenants from each other.

## Reporting a vulnerability

Please use GitHub's private vulnerability reporting on this repository (Security → Report a
vulnerability) or contact the maintainer through the GitHub profile linked in `pyproject.toml`.
Do not open a public issue for a security problem.

Include the WarmCtx version, llama-server build, reproduction steps, and impact. We aim to
acknowledge reports within a few days.

## Things to know

- **KV snapshots are sensitive.** A snapshot is equivalent to the cached conversation/document
  state. Snapshot files and the WarmCtx SQLite metadata live in plaintext under your cache and
  engine directories. Use full-disk encryption, restrict file permissions, and purge sessions you
  no longer need. Deleting a chat in your client does not delete WarmCtx snapshots.
- **No authentication.** WarmCtx binds to `127.0.0.1` by default. It rejects foreign `Host` headers
  on loopback to reduce DNS-rebinding risk, but binding `--host 0.0.0.0` exposes an unauthenticated
  inference proxy and snapshot admin API to the network. Do not do that on an untrusted network.
- **Upstream credentials.** `--upstream-api-key` / `WARMCTX_UPSTREAM_API_KEY` is sent only to the
  configured `llama-server` URL as a Bearer token and is not logged. Prefer the environment variable
  if process arguments are visible to other users.
- **Prompt logging.** WarmCtx logs session ids (which may be client-supplied), token counts,
  timings, and verification outcomes. It does not log prompt text. The managed llama-server log is
  written by llama.cpp and may contain prompt fragments at debug verbosity; review that file.
- **Arbitrary snapshot paths are not accepted.** WarmCtx only writes/deletes its own `wc-*.bin`
  files in the configured engine directory and rejects path separators in filenames.
