# Security Policy

## Supported versions

hf-fetch-model is pre-1.0 and ships fixes on the latest released line only.
Security fixes land on `main` and in the next patch release; there is no
back-porting to older `0.x` minors. Pin with `~0.14` (or the current minor)
and upgrade promptly when a patch ships.

| Version | Supported          |
| ------- | ------------------ |
| latest `0.14.x` | :white_check_mark: |
| older `0.x`     | :x:                |

## Reporting a vulnerability

**Please do not open a public GitHub issue for security problems.**

Report privately through GitHub's **[Security Advisories](https://github.com/mi-for-the-rust-of-us/hf-fetch-model/security/advisories/new)**
("Report a vulnerability" on the repository's *Security* tab). This opens a
private channel visible only to the maintainers.

Please include, as far as you can:

- the affected version (`hf-fm --version`) and platform,
- a description of the issue and its impact,
- a minimal reproduction — ideally the exact command, repo ID, or crafted
  input file that triggers it,
- whether the input came from an untrusted source.

You can expect an initial acknowledgement within a few days. Once a fix is
prepared we will coordinate a release and credit you in the advisory and
`CHANGELOG.md` unless you prefer to remain anonymous.

## Threat model — what is in scope

hf-fetch-model does two security-relevant things: it makes **authenticated
network requests** to the HuggingFace Hub and CDN, and it **parses tensor
files** (`.safetensors` / `.gguf` / `.npz` / `.pth`) that may have originated
from an untrusted repository, both from the local cache and, since v0.11,
straight from the Hub over HTTP Range requests.

In scope:

- **Malformed or malicious tensor files** crashing the process, exhausting
  memory, or escaping their parse boundaries during `inspect`, whether the
  file is read from the cache (`--cached`) or remotely. The format parsers
  live in the [`anamnesis`](https://crates.io/crates/anamnesis) dependency,
  which enforces input-size caps (e.g. a 100 MiB cap on a PTH `data.pkl`
  before the pickle VM runs, a 1 MiB cap on an NPZ header, per-opcode caps on
  pickle string allocations). A parser DoS or memory-safety issue is a valid
  report against this project even when the root cause is upstream; we will
  coordinate with anamnesis.
- **Remote reads that grow beyond a header**: a remote `inspect` that
  downloads far more than the metadata it needs, or a `peek` (including its
  gzip decoding) that reads past its size cap.
- **Path traversal** when materializing downloaded files or reading cached
  ones (a repo whose file list contains `../` escapes).
- **Credential leakage** — a token (from `--token`, `HF_TOKEN`, or the token
  file `hf auth login` writes) appearing in logs, error messages, panics, or
  written to disk, or sent anywhere but `https://huggingface.co`.
- **TLS / transport** weaknesses in how requests are made.

Out of scope:

- The contents or trustworthiness of models hosted on the Hub themselves.
- Heuristic antivirus false positives on the locally-compiled binary (the tool
  is distributed as source via `cargo install`; see the
  [FAQ](docs/FAQ.md#is-the-hf-fm-binary-code-signed-why-did-my-antivirus-flag-it)).
- Denial of service that requires already-privileged local access.

## Hardening already in place

- `unsafe_code = "forbid"` for the whole crate (the `[lints.rust]` table in
  `Cargo.toml`).
- Input-size caps in the format parsers (via `anamnesis`).
- Every request is addressed to the fixed endpoint `https://huggingface.co`,
  whose redirects lead to its CDN, never to an `HF_ENDPOINT` from the
  environment. The token is dropped on the cross-host redirect to the CDN,
  and hf-fm's own clients mark the `Authorization` header sensitive so it
  stays out of `Debug` output.
- Names the Hub sends are checked before they become cache paths: an etag
  or commit hash must be one plain file name, and a listed filename must stay
  inside its snapshot directory (no `..`, no absolute path), or the download
  stops with `FetchError::UnsafeName` before anything is written.
- Caps on every remote read: a remote `inspect` stops at 32 MiB transferred
  or 256 range requests, and `peek` stops at its `--max` size (10 MiB by
  default), counted after gzip decoding.
- Per-file and total download timeouts, exponential backoff with jitter, and
  resumable partial downloads guarded by etag / size / schema invariants.
- A `cargo audit` CI job that fails the build on any RUSTSEC advisory, a
  `cargo-deny` job that checks licences, banned crates and sources (crates.io
  only), and Dependabot for routine and security dependency updates.
- Floors on the TLS stack: `Cargo.toml` requires `rustls` 0.23.49 and
  `rustls-webpki` 0.103.16 directly, with no features and no code behind
  them, so no dependency graph containing hf-fm can resolve a TLS stack with
  the defects fixed there (RUSTSEC-2026-0346 to -0349 and -0382, the last
  being certificate verification that may accept distrusted intermediates).
  A lockfile alone would protect only the binary: Cargo never reads a
  dependency's `Cargo.lock`, so a library consumer is reached by a
  requirement or not at all.
- Post-quantum key exchange first (since v0.14.1): the same `rustls` floor,
  0.23.49, makes every connection hf-fm, `hf-hub` and `hf-xet` make offer
  the hybrid `X25519MLKEM768` (`X25519` plus ML-KEM-768) ahead of the
  classical groups, against "record now, decrypt later". Before, hf-fm's
  published builds offered it last and got it only from servers that asked
  for it, as HuggingFace's do; now any server that supports it gets it
  without asking. A server without it gets a classical group, P-384 first.
  The server certificates remain classical, and hf-fm is not CNSA 2.0
  compliant: that suite asks for ML-KEM-1024, ML-DSA certificates and
  AES-256 only ([details](docs/FAQ.md#are-hf-fms-connections-post-quantum)).
  `tests/tls.rs` fails if the
  order is lost: it reads, on a loopback socket, the `ClientHello` that
  hf-fm's client, `hf-hub`'s two clients and `hf-xet`'s send (`hf-xet`
  through a mock Hub), so nothing leaves the machine. `deny.toml` keeps
  one `reqwest` and one `rustls` in the graph, bans `ring`, `native-tls`
  and OpenSSL, and denies the FIPS features, so a dependency change that
  would alter the order fails CI by name.
- `Cargo.lock` committed for reproducible builds; the release workflow
  packages and publishes with `--locked`, so a lockfile that disagrees with
  `Cargo.toml` stops the release.
- Releases publish through crates.io Trusted Publishing (OIDC), so no
  long-lived registry token exists to steal. The publish job runs only from a
  `v*` tag, after maintainer approval, and compiles nothing: building and
  testing happen in a separate job that cannot mint a publish token. Every
  third-party GitHub Action is pinned to a full commit SHA.
