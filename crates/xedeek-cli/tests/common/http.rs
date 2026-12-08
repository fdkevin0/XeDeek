//! Shared loopback HTTP/1.1 test server and `xedeek` subprocess helpers for
//! `qualify_integration` and `bench_serve_integration`.

use std::convert::Infallible;
use std::future::Future;
use std::net::SocketAddr;
use std::process::{Command as StdCommand, Output};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http_body_util::Full;
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{header, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::Value;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use xedeek_cli::{OpenAiQualifyClient, ResponseMode};

pub struct LoopbackHttpServer {
    addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
}

impl LoopbackHttpServer {
    pub async fn start<F, Fut>(handler: F) -> Self
    where
        F: Fn(Request<Incoming>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Response<Full<Bytes>>, Infallible>> + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback TcpListener");
        let addr = listener.local_addr().expect("listener local_addr");
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
        let handler = Arc::new(handler);

        tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    _ = &mut shutdown_rx => break,
                    accepted = listener.accept() => {
                        let Ok((stream, _)) = accepted else { break };
                        let h = Arc::clone(&handler);
                        tokio::spawn(async move {
                            let io = TokioIo::new(stream);
                            let svc = service_fn(move |req| h(req));
                            let _ = http1::Builder::new().serve_connection(io, svc).await;
                        });
                    }
                }
            }
        });

        Self {
            addr,
            shutdown_tx: Some(shutdown_tx),
        }
    }

    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for LoopbackHttpServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

pub fn json_response(status: StatusCode, body: &Value) -> Response<Full<Bytes>> {
    let raw = serde_json::to_vec(body).expect("serialize JSON response");
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from(raw)))
        .expect("build JSON HTTP response")
}

pub fn sse_response(payload: String) -> Response<Full<Bytes>> {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(Full::new(Bytes::from(payload)))
        .expect("build SSE HTTP response")
}

pub fn make_client(
    url: &str,
    model: &str,
    api_key: Option<&str>,
    mode: ResponseMode,
) -> OpenAiQualifyClient {
    OpenAiQualifyClient::new(
        url,
        model,
        Duration::from_secs(10),
        api_key.map(str::to_owned),
        mode,
    )
    .expect("build OpenAI client")
}

pub async fn run_xedeek_args(args: Vec<String>) -> Output {
    tokio::task::spawn_blocking(move || {
        StdCommand::new(env!("CARGO_BIN_EXE_xedeek"))
            .args(&args)
            .env_clear()
            .output()
            .expect("spawn xedeek")
    })
    .await
    .expect("join xedeek command")
}
