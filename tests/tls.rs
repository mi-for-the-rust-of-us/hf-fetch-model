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
//! leaves the machine. They cover hf-fm's [`build_client`], the two clients
//! `hf-hub` builds for itself, and `hf-xet`'s, so a `reqwest`, `hf-hub` or
//! `hf-xet` that picked another provider, or configured its own `rustls`,
//! would fail here.
//!
//! `hf-xet` is reached the way a download reaches it: a mock Hub, in plain
//! HTTP on loopback, answers `hf-hub`'s `HEAD` with an `x-xet-hash` and its
//! token request with a CAS address that is the listener. `hf-xet` keeps a
//! cache directory (from `HF_XET_CACHE`, else `HF_HOME`) and writes to it
//! before connecting, and the environment cannot be changed safely inside
//! a running test, so that test runs again as a child process of this test
//! binary, with both variables pointing at a scratch directory.
//!
//! [`build_client`]: hf_fetch_model::build_client

#![allow(clippy::panic, clippy::unwrap_used, clippy::expect_used)]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::path::Path;
use std::process::Command;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use rustls::NamedGroup;
use rustls::server::Acceptor;

/// How long a test waits for a client's `ClientHello` before failing.
const HELLO_TIMEOUT: Duration = Duration::from_secs(10);

/// Set in the environment of the child process that runs
/// [`xet_child_probe`]; without it, that test does nothing.
const XET_PROBE_ENV: &str = "HF_FM_TLS_XET_PROBE";

/// Printed by [`xet_child_probe`] once its assertion has passed, so the
/// parent can tell a real pass from a probe that returned early.
const XET_PROBE_PASSED: &str = "hf-xet CAS ClientHello offers X25519MLKEM768 first";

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
    assert_hello_offers_hybrid_first(rx.recv_timeout(HELLO_TIMEOUT), client);
}

/// Asserts that a received `ClientHello` offers the hybrid first.
fn assert_hello_offers_hybrid_first(received: Result<Hello, mpsc::RecvTimeoutError>, client: &str) {
    let hello = received.unwrap_or_else(|e| {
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
        .cache_dir(Path::new(env!("CARGO_TARGET_TMPDIR")).join("tls-hf-hub-cache"))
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

/// The commit the mock Hub resolves every revision to.
const MOCK_COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
/// The Xet hash the mock Hub gives the requested file.
const MOCK_XET_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// Serves, in plain HTTP on loopback, the two answers that send a download
/// to `hf-xet`: the file's `HEAD` with an `x-xet-hash`, and a read token
/// whose CAS address is `cas`. Anything else gets a 404.
fn mock_hub(cas: SocketAddr) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind a loopback port");
    let addr = listener.local_addr().expect("read the bound address");
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { return };
            let _ = stream.set_read_timeout(Some(HELLO_TIMEOUT));
            let mut request = Vec::new();
            let mut chunk = [0_u8; 4096];
            // EXPLICIT: accumulates the request head across reads until its blank line.
            while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                let read = stream.read(&mut chunk).unwrap_or(0);
                let Some(bytes) = chunk.get(..read).filter(|b| !b.is_empty()) else {
                    break;
                };
                request.extend_from_slice(bytes);
            }
            let head = String::from_utf8_lossy(&request);
            let line = head.lines().next().unwrap_or_default();
            let response = if line.starts_with("HEAD ") && line.contains("/resolve/") {
                format!(
                    "HTTP/1.1 200 OK\r\nx-repo-commit: {MOCK_COMMIT}\r\netag: \"{MOCK_XET_HASH}\"\r\n\
                     x-linked-etag: \"{MOCK_XET_HASH}\"\r\nx-xet-hash: {MOCK_XET_HASH}\r\n\
                     x-linked-size: 4\r\ncontent-length: 4\r\nconnection: close\r\n\r\n"
                )
            } else if line.starts_with("GET ") && line.contains("/xet-read-token/") {
                let body = format!(
                    r#"{{"accessToken":"placeholder","exp":4102444800,"casUrl":"https://{cas}"}}"#
                );
                format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                     connection: close\r\n\r\n{body}",
                    body.len()
                )
            } else {
                // BORROW: explicit .to_owned(), the arms above build owned strings
                "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                    .to_owned()
            };
            let _ = stream.write_all(response.as_bytes());
        }
    });
    addr
}

#[test]
fn hf_xet_client_offers_the_post_quantum_hybrid_first() {
    let home = Path::new(env!("CARGO_TARGET_TMPDIR")).join("tls-xet-home");
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(&home).expect("create the scratch HF_HOME");
    let exe = std::env::current_exe().expect("locate this test binary");
    let output = Command::new(exe)
        .args(["xet_child_probe", "--exact", "--ignored", "--nocapture"])
        .env(XET_PROBE_ENV, "1")
        .env("HF_HOME", &home)
        .env("HF_XET_CACHE", home.join("xet"))
        .output()
        .expect("run the child test");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    // A filter matching nothing, or a probe that returned early, would also
    // exit 0: require the line it prints after its assertion.
    assert!(
        output.status.success() && stdout.contains(XET_PROBE_PASSED),
        "child test failed\n--- stdout\n{stdout}\n--- stderr\n{stderr}"
    );
    let _ = std::fs::remove_dir_all(&home);
}

/// The `hf-xet` half of [`hf_xet_client_offers_the_post_quantum_hybrid_first`],
/// run by it in a child process whose `HF_HOME` and `HF_XET_CACHE` point at a
/// scratch directory. Run any other way, it returns at once, so `--ignored`
/// can never send `hf-xet` to the real cache.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "run by hf_xet_client_offers_the_post_quantum_hybrid_first in a child process"]
async fn xet_child_probe() {
    if std::env::var_os(XET_PROBE_ENV).is_none() || std::env::var_os("HF_XET_CACHE").is_none() {
        return;
    }
    let (cas, rx) = client_hello_listener();
    let hub = mock_hub(cas);
    let home = std::env::var_os("HF_HOME").expect("the parent sets HF_HOME");
    let client = hf_hub::HFClient::builder()
        .endpoint(format!("http://{hub}"))
        .token("hf_placeholder")
        .retry_max_attempts(0)
        .cache_dir(Path::new(&home).join("hub"))
        .build()
        .expect("build hf-hub's client");
    let repo = client.model("owner", "name");
    let download = tokio::spawn(async move {
        repo.download_file()
            .filename("model.safetensors")
            .send()
            .await
    });
    let received = tokio::task::spawn_blocking(move || rx.recv_timeout(HELLO_TIMEOUT))
        .await
        .expect("wait for the CAS ClientHello");
    download.abort();
    assert_hello_offers_hybrid_first(received, "hf-xet CAS client");
    println!("{XET_PROBE_PASSED}");
}
