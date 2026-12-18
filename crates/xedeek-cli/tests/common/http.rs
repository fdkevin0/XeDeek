//! Shared loopback HTTP/1.1 test server and HTTP client/response helpers for `xedeek-cli` tests.

use std::convert::Infallible;
use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::client::conn::http1 as client_http1;
use hyper::server::conn::http1 as server_http1;
use hyper::service::service_fn;
use hyper::{header, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;
use xedeek_cli::HttpDaemonClient;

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
                            let _ = server_http1::Builder::new().serve_connection(io, svc).await;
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

    pub fn addr(&self) -> SocketAddr {
        self.addr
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

pub fn bytes_response(
    status: StatusCode,
    content_type: &str,
    body: impl Into<Bytes>,
) -> Response<Full<Bytes>> {
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, content_type)
        .body(Full::new(body.into()))
        .expect("build HTTP response")
}

pub fn json_response(status: StatusCode, body: &Value) -> Response<Full<Bytes>> {
    let raw = serde_json::to_vec(body).expect("serialize JSON response");
    bytes_response(status, "application/json", raw)
}

pub fn sse_response(payload: impl Into<Bytes>) -> Response<Full<Bytes>> {
    bytes_response(StatusCode::OK, "text/event-stream", payload)
}

pub fn not_found() -> Response<Full<Bytes>> {
    json_response(
        StatusCode::NOT_FOUND,
        &json!({ "error": { "message": "not found" } }),
    )
}

pub fn check_bearer(req: &Request<Incoming>, expected: &str) -> Option<Response<Full<Bytes>>> {
    let auth = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());
    (auth != Some(format!("Bearer {expected}").as_str())).then(|| {
        json_response(
            StatusCode::UNAUTHORIZED,
            &json!({ "error": { "message": "unauthorized" } }),
        )
    })
}

pub async fn read_json_body(req: Request<Incoming>) -> Value {
    let raw = req
        .into_body()
        .collect()
        .await
        .expect("read request body")
        .to_bytes();
    serde_json::from_slice(&raw).unwrap_or(Value::Null)
}

pub async fn http_get_json(addr: SocketAddr, path: &str) -> (StatusCode, Value) {
    let stream = TcpStream::connect(addr).await.expect("TCP connect");
    let (mut sender, conn) = client_http1::handshake(TokioIo::new(stream))
        .await
        .expect("HTTP/1.1 handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let req = Request::builder()
        .method("GET")
        .uri(format!("http://localhost{path}"))
        .header(header::HOST, "localhost")
        .body(Full::new(Bytes::new()))
        .expect("build GET request");
    let resp = sender.send_request(req).await.expect("send GET request");
    let status = resp.status();
    let body = resp
        .into_body()
        .collect()
        .await
        .expect("read body")
        .to_bytes();
    (status, serde_json::from_slice(&body).expect("parse JSON"))
}

pub fn make_client(url: &str, api_key: Option<&str>) -> HttpDaemonClient {
    HttpDaemonClient::new(url, Duration::from_secs(10), api_key.map(str::to_owned))
        .expect("build HTTP daemon client")
}
