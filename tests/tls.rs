// SPDX-License-Identifier: MIT OR Apache-2.0

//! The TLS key-exchange order every hf-fm connection starts from.
//!
//! `reqwest` builds each client (hf-fm's, `hf-hub`'s and `hf-xet`'s) from
//! `rustls::crypto::aws_lc_rs::default_provider()` unless a process-wide
//! provider was installed. From `rustls` 0.23.48 that provider offers the
//! hybrid `X25519MLKEM768` first, and `Cargo.toml` floors `rustls` at 0.23.49;
//! this test fails if a lockfile or provider change ever loses the order.

use rustls::NamedGroup;

#[test]
fn default_provider_offers_the_post_quantum_hybrid_first() {
    let provider = rustls::crypto::aws_lc_rs::default_provider();
    let groups: Vec<NamedGroup> = provider.kx_groups.iter().map(|g| g.name()).collect();
    assert_eq!(
        groups.first(),
        Some(&NamedGroup::X25519MLKEM768),
        "key-exchange groups in offer order: {groups:?}"
    );
    // The classical fallback stays, for a server without the hybrid.
    assert!(
        groups.contains(&NamedGroup::X25519),
        "key-exchange groups in offer order: {groups:?}"
    );
}
