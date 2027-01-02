//! Minimal, zero-extra-crate RFC 6455 WebSocket client over `tokio` + `tokio-rustls`.
//!
//! Uses only crates already locked in `pony-speak` (`tokio`, `tokio-rustls`,
//! `rustls`, `rustls-native-certs`, `rustls-pki-types`, `base64`, `url`, `uuid`).

use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use log::warn;
use rustls::RootCertStore;
use rustls_pki_types::ServerName;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;
use url::Url;
use uuid::Uuid;

const OP_CONT: u8 = 0x0;
const OP_TEXT: u8 = 0x1;
const OP_BINARY: u8 = 0x2;
const OP_CLOSE: u8 = 0x8;
const OP_PING: u8 = 0x9;
const OP_PONG: u8 = 0xA;

/// Maximum single WebSocket frame payload accepted from a remote peer (1 MiB).
const MAX_WS_FRAME_BYTES: usize = 1024 * 1024;
/// Maximum reassembled fragmented WebSocket message size (8 MiB).
const MAX_WS_MESSAGE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, PartialEq, Eq)]
pub enum WsMessage {
    Text(String),
    Binary(Vec<u8>),
    Ping(Vec<u8>),
    Close,
}

trait AsyncStream: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> AsyncStream for T {}

pub struct WsReader {
    reader: BufReader<tokio::io::ReadHalf<Box<dyn AsyncStream>>>,
}

pub struct WsWriter {
    writer: tokio::io::WriteHalf<Box<dyn AsyncStream>>,
}

/// Connect to a `ws://` or `wss://` endpoint with custom headers and return
/// split async reader/writer halves.
pub async fn connect_ws(url_str: &str, headers: &[(&str, &str)]) -> Result<(WsWriter, WsReader)> {
    let url = Url::parse(url_str).with_context(|| format!("invalid WebSocket URL '{url_str}'"))?;
    let scheme = url.scheme();
    let use_tls = match scheme {
        "wss" => true,
        "ws" => false,
        other => bail!("unsupported WebSocket scheme '{other}'"),
    };

    let host = url
        .host_str()
        .ok_or_else(|| anyhow!("WebSocket URL missing host"))?
        .to_string();
    let port = url
        .port_or_known_default()
        .unwrap_or(if use_tls { 443 } else { 80 });
    let addr = format!("{host}:{port}");

    let tcp = TcpStream::connect(&addr)
        .await
        .with_context(|| format!("TCP connect to {addr} failed"))?;
    let _ = tcp.set_nodelay(true);

    let mut stream: Box<dyn AsyncStream> = if use_tls {
        let mut root_store = RootCertStore::empty();
        let native = rustls_native_certs::load_native_certs();
        if !native.errors.is_empty() {
            warn!(
                "WebSocket TLS: encountered {} error(s) loading native root certificates",
                native.errors.len()
            );
        }
        let mut added = 0usize;
        for cert in native.certs {
            if root_store.add(cert).is_ok() {
                added += 1;
            }
        }
        if added == 0 {
            bail!("Failed to load any system root certificates for TLS WebSocket connection");
        }
        let tls_config = rustls::ClientConfig::builder()
            .with_root_certificates(root_store)
            .with_no_client_auth();
        let connector = TlsConnector::from(Arc::new(tls_config));
        let server_name = ServerName::try_from(host.clone())
            .map_err(|_| anyhow!("invalid TLS server name '{host}'"))?;
        let tls = connector
            .connect(server_name, tcp)
            .await
            .with_context(|| format!("TLS handshake with {host} failed"))?;
        Box::new(tls)
    } else {
        Box::new(tcp)
    };

    // Build HTTP/1.1 WebSocket Upgrade request.
    let mut path = url.path().to_string();
    if path.is_empty() {
        path.push('/');
    }
    if let Some(q) = url.query() {
        path.push('?');
        path.push_str(q);
    }

    let key_bytes = *Uuid::new_v4().as_bytes();
    let ws_key = base64::engine::general_purpose::STANDARD.encode(key_bytes);

    let host_header = if (use_tls && port == 443) || (!use_tls && port == 80) {
        host.clone()
    } else {
        format!("{host}:{port}")
    };

    let mut req = format!(
        "GET {path} HTTP/1.1\r\n\
         Host: {host_header}\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: {ws_key}\r\n\
         Sec-WebSocket-Version: 13\r\n"
    );
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");

    stream
        .write_all(req.as_bytes())
        .await
        .context("failed to write WebSocket handshake")?;
    stream.flush().await?;

    let (read_half, write_half) = tokio::io::split(stream);
    let mut reader = BufReader::new(read_half);

    // Read HTTP status line & headers until empty line.
    let mut status_line = String::new();
    let n = reader
        .read_line(&mut status_line)
        .await
        .context("failed to read WebSocket handshake status")?;
    if n == 0 {
        bail!("WebSocket server closed connection during handshake");
    }
    let status_trimmed = status_line.trim();
    if !status_trimmed.contains(" 101 ") {
        bail!("WebSocket handshake rejected: {status_trimmed}");
    }

    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .await
            .context("failed to read WebSocket handshake headers")?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
    }

    Ok((WsWriter { writer: write_half }, WsReader { reader }))
}

impl WsWriter {
    pub async fn send_text(&mut self, text: &str) -> Result<()> {
        self.send_frame(OP_TEXT, text.as_bytes()).await
    }

    pub async fn send_binary(&mut self, data: &[u8]) -> Result<()> {
        self.send_frame(OP_BINARY, data).await
    }

    pub async fn send_pong(&mut self, payload: &[u8]) -> Result<()> {
        self.send_frame(OP_PONG, payload).await
    }

    pub async fn close(&mut self) -> Result<()> {
        let _ = self.send_frame(OP_CLOSE, &[]).await;
        let _ = self.writer.shutdown().await;
        Ok(())
    }

    async fn send_frame(&mut self, opcode: u8, payload: &[u8]) -> Result<()> {
        let frame = encode_client_frame(opcode, payload, mask_key());
        self.writer.write_all(&frame).await?;
        self.writer.flush().await?;
        Ok(())
    }
}

impl WsReader {
    pub async fn next_message(&mut self) -> Result<Option<WsMessage>> {
        let mut frag_opcode: Option<u8> = None;
        let mut frag_buf: Vec<u8> = Vec::new();

        loop {
            let mut hdr = [0u8; 2];
            match self.reader.read_exact(&mut hdr).await {
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
                Err(e) => return Err(e.into()),
            }

            let fin = (hdr[0] & 0x80) != 0;
            let opcode = hdr[0] & 0x0F;
            let masked = (hdr[1] & 0x80) != 0;
            let len7 = (hdr[1] & 0x7F) as u64;

            let payload_len_u64 = if len7 == 126 {
                let mut ext = [0u8; 2];
                self.reader.read_exact(&mut ext).await?;
                u16::from_be_bytes(ext) as u64
            } else if len7 == 127 {
                let mut ext = [0u8; 8];
                self.reader.read_exact(&mut ext).await?;
                u64::from_be_bytes(ext)
            } else {
                len7
            };

            if payload_len_u64 > MAX_WS_FRAME_BYTES as u64 {
                bail!(
                    "WebSocket frame payload length {} exceeds maximum allowed {} bytes",
                    payload_len_u64,
                    MAX_WS_FRAME_BYTES
                );
            }
            let payload_len = payload_len_u64 as usize;

            let mask = if masked {
                let mut m = [0u8; 4];
                self.reader.read_exact(&mut m).await?;
                Some(m)
            } else {
                None
            };

            let mut payload = vec![0u8; payload_len];
            if payload_len > 0 {
                self.reader.read_exact(&mut payload).await?;
            }
            if let Some(m) = mask {
                for (i, b) in payload.iter_mut().enumerate() {
                    *b ^= m[i % 4];
                }
            }

            match opcode {
                OP_PING => return Ok(Some(WsMessage::Ping(payload))),
                OP_PONG => continue,
                OP_CLOSE => return Ok(Some(WsMessage::Close)),
                OP_TEXT | OP_BINARY => {
                    if fin {
                        return decode_data_message(opcode, payload).map(Some);
                    }
                    frag_opcode = Some(opcode);
                    frag_buf = payload;
                }
                OP_CONT => {
                    if frag_buf.len().saturating_add(payload.len()) > MAX_WS_MESSAGE_BYTES {
                        bail!(
                            "Fragmented WebSocket message exceeds maximum allowed {} bytes",
                            MAX_WS_MESSAGE_BYTES
                        );
                    }
                    frag_buf.extend_from_slice(&payload);
                    if fin {
                        let op = frag_opcode
                            .take()
                            .ok_or_else(|| anyhow!("unexpected WebSocket continuation frame"))?;
                        let full = std::mem::take(&mut frag_buf);
                        return decode_data_message(op, full).map(Some);
                    }
                }
                other => bail!("unsupported WebSocket opcode 0x{other:x}"),
            }
        }
    }
}

fn decode_data_message(opcode: u8, payload: Vec<u8>) -> Result<WsMessage> {
    match opcode {
        OP_TEXT => Ok(WsMessage::Text(
            String::from_utf8(payload).context("WebSocket text frame is not valid UTF-8")?,
        )),
        OP_BINARY => Ok(WsMessage::Binary(payload)),
        other => bail!("unexpected data opcode 0x{other:x}"),
    }
}

fn mask_key() -> [u8; 4] {
    let bytes = *Uuid::new_v4().as_bytes();
    [bytes[0], bytes[1], bytes[2], bytes[3]]
}

pub(crate) fn encode_client_frame(opcode: u8, payload: &[u8], mask: [u8; 4]) -> Vec<u8> {
    let len = payload.len();
    let mut out = Vec::with_capacity(len + 14);
    out.push(0x80 | (opcode & 0x0F));
    if len < 126 {
        out.push(0x80 | (len as u8));
    } else if len <= u16::MAX as usize {
        out.push(0x80 | 126);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0x80 | 127);
        out.extend_from_slice(&(len as u64).to_be_bytes());
    }
    out.extend_from_slice(&mask);
    for (i, &b) in payload.iter().enumerate() {
        out.push(b ^ mask[i % 4]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_masked_text_and_medium_binary_frames() {
        let mask = [0x11, 0x22, 0x33, 0x44];
        let frame = encode_client_frame(OP_TEXT, b"hello", mask);
        assert_eq!(frame[0], 0x81);
        assert_eq!(frame[1], 0x80 | 5);
        assert_eq!(&frame[2..6], &mask);
        let unmasked: Vec<u8> = frame[6..]
            .iter()
            .enumerate()
            .map(|(i, b)| b ^ mask[i % 4])
            .collect();
        assert_eq!(unmasked, b"hello");

        // 3200-byte binary frame uses 16-bit extended length (126).
        let pcm = vec![0x5Au8; 3200];
        let bin_frame = encode_client_frame(OP_BINARY, &pcm, mask);
        assert_eq!(bin_frame[0], 0x82);
        assert_eq!(bin_frame[1], 0x80 | 126);
        assert_eq!(u16::from_be_bytes([bin_frame[2], bin_frame[3]]), 3200);
        assert_eq!(bin_frame.len(), 2 + 2 + 4 + 3200);
    }

    #[test]
    fn rejects_oversized_frame_length_without_allocating() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build runtime");
        rt.block_on(async {
            let (client_stream, mut server_stream) = tokio::io::duplex(64);
            let boxed: Box<dyn AsyncStream> = Box::new(client_stream);
            let (read_half, _write_half) = tokio::io::split(boxed);
            let mut reader = WsReader {
                reader: BufReader::new(read_half),
            };

            // FIN=1, opcode=BINARY (0x82), MASK=0, len=127 (0x7F), 64-bit huge length.
            let mut header = vec![0x82u8, 0x7Fu8];
            header.extend_from_slice(&(u64::MAX / 2).to_be_bytes());
            server_stream.write_all(&header).await.unwrap();
            server_stream.flush().await.unwrap();

            let err = reader
                .next_message()
                .await
                .expect_err("oversized frame must be rejected");
            assert!(
                err.to_string().contains("exceeds maximum allowed"),
                "unexpected error: {err}"
            );
        });
    }
}
