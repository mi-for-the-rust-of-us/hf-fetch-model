// SPDX-License-Identifier: MIT OR Apache-2.0

//! The TLS key-exchange order every hf-fm connection starts from.
//!
//! `reqwest` builds each client (hf-fm's, `hf-hub`'s and `hf-xet`'s) from
//! `rustls::crypto::aws_lc_rs::default_provider()` unless a process-wide
//! provider was installed. From `rustls` 0.23.48 that provider offers the
//! hybrid `X25519MLKEM768` first, and `Cargo.toml` floors `rustls` at 0.23.49.
//!
//! The first test reads that provider's order directly. The others check
//! what real clients put on the wire: a loopback listener reads the
//! `ClientHello` each one sends, which lists its key-exchange groups in
//! offer order before any certificate is involved, then hangs up. Nothing
//! leaves the machine. They cover hf-fm's [`build_client`] and the two
//! clients `hf-hub` builds for itself, so a `reqwest` or `hf-hub` that
//! picked another provider, or configured its own `rustls`, would fail here.
//! `hf-xet`'s clients cannot be reached without a mock Hub; its builders
//! set no TLS option, and `deny.toml` keeps a single `reqwest` and a single
//! `rustls` in the graph, so they share the path tested here.
//!
//! [`build_client`]: hf_fetch_model::build_client

#![allow(clippy::panic, clippy::unwrap_used, clippy::expect_used)]

use std::net::{SocketAddr, TcpListener};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use rustls::NamedGroup;
use rustls::server::Acceptor;

/// How long a test waits for a client's `ClientHello` before failing.
const HELLO_TIMEOUT: Duration = Duration::from_secs(10);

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

/// What the listener read from one connection: the key-exchange groups its
/// `ClientHello` offers, in order, or why it could not read them.
type Hello = Result<Vec<NamedGroup>, String>;

/// Listens on a loopback port and, for each connection, sends what its
/// `ClientHello` offers, then hangs up.
///
/// The listener thread ends when the receiver is dropped.
fn client_hello_listener() -> (SocketAddr, mpsc::Receiver<Hello>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind a loopback port");
    let addr = listener.local_addr().expect("read the bound address");
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { return };
            let _ = stream.set_read_timeout(Some(HELLO_TIMEOUT));
            let mut acceptor = Acceptor::default();
            // EXPLICIT: the acceptor keeps the partial `ClientHello` between
            // reads; each pass feeds it more bytes until the message is whole.
            let hello: Hello = loop {
                match acceptor.read_tls(&mut stream) {
                    // BORROW: explicit .to_owned(), the message travels to the test thread
                    Ok(0) => break Err("the client closed before a whole ClientHello".to_owned()),
                    Err(e) => break Err(format!("failed to read the ClientHello: {e}")),
                    Ok(_) => {}
                }
                match acceptor.accept() {
                    Ok(Some(accepted)) => {
                        let hello = accepted.client_hello();
                        // BORROW: explicit .to_vec(), the groups outlive the connection
                        break Ok(hello.named_groups().unwrap_or_default().to_vec());
                    }
                    // EXPLICIT: the `ClientHello` is not whole yet; read again.
                    Ok(None) => {}
                    Err((e, _alert)) => break Err(format!("failed to parse the ClientHello: {e}")),
                }
            };
            // Dropping `stream` here hangs up: the client's request fails,
            // which is all these tests expect of it.
            if tx.send(hello).is_err() {
                return;
            }
        }
    });
    (addr, rx)
}

/// Waits for the next `ClientHello` and asserts it offers the hybrid first.
fn assert_next_hello_offers_hybrid_first(rx: &mpsc::Receiver<Hello>, client: &str) {
    let hello = rx.recv_timeout(HELLO_TIMEOUT).unwrap_or_else(|e| {
        panic!("{client}: no connection reached the loopback listener ({e}); an HTTPS proxy in the environment would explain it")
    });
    let groups = hello.unwrap_or_else(|e| panic!("{client}: {e}"));
    assert_eq!(
        groups.first(),
        Some(&NamedGroup::X25519MLKEM768),
        "{client}: key-exchange groups in offer order: {groups:?}"
    );
}

#[tokio::test]
async fn build_client_offers_the_post_quantum_hybrid_first() {
    let (addr, rx) = client_hello_listener();
    // A placeholder token, so the test never reads the machine's own; it
    // could not leave anyway, since the handshake never completes.
    let client =
        hf_fetch_model::build_client(Some("hf_placeholder")).expect("build hf-fm's client");
    let result = client.get(format!("https://{addr}/")).send().await;
    assert!(
        result.is_err(),
        "the listener hangs up after the ClientHello"
    );
    assert_next_hello_offers_hybrid_first(&rx, "hf-fm build_client");
}

#[tokio::test]
async fn hf_hub_clients_offer_the_post_quantum_hybrid_first() {
    let (addr, rx) = client_hello_listener();
    // No `.client(..)`: `hf-hub` builds both of its own clients, the main
    // one and the no-redirect one that sends a download's first `HEAD`. Its
    // cache points at Cargo's scratch directory for tests, never the real
    // one; a download that fails at the handshake writes nothing.
    let hub = hf_hub::HFClient::builder()
        .endpoint(format!("https://{addr}"))
        .token("hf_placeholder")
        .retry_max_attempts(0)
        .cache_dir(std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("tls-hf-hub-cache"))
        .build()
        .expect("build hf-hub's client");
    let repo = hub.model("owner", "name");

    let info = repo.info().send().await;
    assert!(info.is_err(), "the listener hangs up after the ClientHello");
    assert_next_hello_offers_hybrid_first(&rx, "hf-hub main client");

    let download = repo.download_file().filename("config.json").send().await;
    assert!(
        download.is_err(),
        "the listener hangs up after the ClientHello"
    );
    assert_next_hello_offers_hybrid_first(&rx, "hf-hub no-redirect client");
}
