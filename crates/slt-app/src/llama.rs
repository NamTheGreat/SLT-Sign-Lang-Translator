//! Minimal HTTP/1.1 client for local `llama-server` OpenAI-compatible gloss-to-English cleanup.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct LlamaConfig {
    pub endpoint: String,
    pub model: String,
    pub timeout_ms: u64,
}

impl Default for LlamaConfig {
    fn default() -> Self {
        Self {
            endpoint: "http://127.0.0.1:8080/v1/chat/completions".to_string(),
            model: "local".to_string(),
            timeout_ms: 8_000,
        }
    }
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    temperature: f32,
    max_tokens: u32,
    messages: [ChatMessage<'a>; 2],
}

#[derive(Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    content: String,
}

fn parse_http_url(url: &str) -> Result<(String, u16, String), String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("only plain http:// endpoints are supported: {url}"))?;
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/v1/chat/completions"),
    };
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) => {
            let port = p
                .parse::<u16>()
                .map_err(|_| format!("invalid port in endpoint: {url}"))?;
            (h.to_string(), port)
        }
        None => (authority.to_string(), 80),
    };
    if host.is_empty() {
        return Err(format!("empty host in endpoint: {url}"));
    }
    Ok((host, port, path.to_string()))
}

fn decode_chunked(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel_crlf) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            return Err("malformed chunked HTTP body".to_string());
        };
        let size_str = std::str::from_utf8(&raw[pos..pos + rel_crlf])
            .map_err(|_| "invalid chunk size encoding".to_string())?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_str, 16)
            .map_err(|_| format!("invalid hex chunk size: {size_str}"))?;
        pos += rel_crlf + 2;
        if size == 0 {
            break;
        }
        if pos + size > raw.len() {
            return Err("truncated chunked HTTP body".to_string());
        }
        out.extend_from_slice(&raw[pos..pos + size]);
        pos += size + 2; // skip trailing \r\n
    }
    Ok(out)
}

/// Translates an ASL gloss token sequence into a natural English sentence via local `llama-server`.
pub fn translate_gloss(cfg: &LlamaConfig, gloss: &[String]) -> Result<String, String> {
    if gloss.is_empty() {
        return Ok(String::new());
    }

    let (host, port, path) = parse_http_url(&cfg.endpoint)?;
    let gloss_line = gloss.join(" ");
    let user_prompt = format!("ASL gloss: {gloss_line}");

    let req = ChatRequest {
        model: &cfg.model,
        temperature: 0.2,
        max_tokens: 64,
        messages: [
            ChatMessage {
                role: "system",
                content: "Convert the given ASL gloss words into one concise, natural English sentence. Output only the English sentence with no commentary.",
            },
            ChatMessage {
                role: "user",
                content: &user_prompt,
            },
        ],
    };
    let body = serde_json::to_string(&req).map_err(|e| format!("serialize error: {e}"))?;

    let addr = format!("{host}:{port}")
        .to_socket_addrs()
        .map_err(|e| format!("DNS/address error for {host}:{port}: {e}"))?
        .next()
        .ok_or_else(|| format!("could not resolve {host}:{port}"))?;

    let timeout = Duration::from_millis(cfg.timeout_ms.max(500));
    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| format!("cannot connect to llama-server at {host}:{port}: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let http_req = format!(
        "POST {path} HTTP/1.1\r\n\
         Host: {host}:{port}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {body}",
        body.len()
    );
    stream
        .write_all(http_req.as_bytes())
        .map_err(|e| format!("write error: {e}"))?;

    let mut resp = Vec::new();
    stream
        .read_to_end(&mut resp)
        .map_err(|e| format!("read error: {e}"))?;

    let split = resp
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "invalid HTTP response (missing header separator)".to_string())?;
    let headers = std::str::from_utf8(&resp[..split]).unwrap_or("");
    let status_line = headers.lines().next().unwrap_or("");
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    if !(200..300).contains(&status_code) {
        return Err(format!("llama-server HTTP {status_code}: {status_line}"));
    }

    let raw_body = &resp[split + 4..];
    let is_chunked = headers
        .lines()
        .any(|l| l.to_ascii_lowercase().contains("transfer-encoding: chunked"));
    let json_bytes = if is_chunked {
        decode_chunked(raw_body)?
    } else {
        raw_body.to_vec()
    };

    let parsed: ChatResponse =
        serde_json::from_slice(&json_bytes).map_err(|e| format!("invalid JSON response: {e}"))?;
    let text = parsed
        .choices
        .into_iter()
        .next()
        .map(|c| c.message.content.trim().to_string())
        .unwrap_or_default();
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    fn spawn_mock_server(response: String) -> (String, thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let n = sock.read(&mut buf).unwrap_or(0);
            let _ = sock.write_all(response.as_bytes());
            String::from_utf8_lossy(&buf[..n]).into_owned()
        });
        (format!("http://{addr}/v1/chat/completions"), handle)
    }

    #[test]
    fn empty_gloss_returns_empty_without_network() {
        let cfg = LlamaConfig {
            endpoint: "http://127.0.0.1:1/v1/chat/completions".into(),
            ..Default::default()
        };
        assert_eq!(translate_gloss(&cfg, &[]).unwrap(), "");
    }

    #[test]
    fn translates_gloss_against_local_http_server() {
        let json = r#"{"choices":[{"message":{"content":"  I would like some water. \n"}}]}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{json}",
            json.len()
        );
        let (endpoint, handle) = spawn_mock_server(resp);
        let cfg = LlamaConfig {
            endpoint,
            ..Default::default()
        };

        let gloss = vec!["ME".into(), "WANT".into(), "WATER".into()];
        let out = translate_gloss(&cfg, &gloss).unwrap();
        assert_eq!(out, "I would like some water.");

        let raw_req = handle.join().unwrap();
        assert!(raw_req.contains("POST /v1/chat/completions HTTP/1.1"));
        assert!(raw_req.contains("ME WANT WATER"));
    }

    #[test]
    fn decodes_chunked_response_and_reports_http_errors() {
        let json = r#"{"choices":[{"message":{"content":"Hello there."}}]}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{json}\r\n0\r\n\r\n",
            json.len()
        );
        let (endpoint, handle) = spawn_mock_server(resp);
        let cfg = LlamaConfig {
            endpoint,
            ..Default::default()
        };
        assert_eq!(
            translate_gloss(&cfg, &["HELLO".into()]).unwrap(),
            "Hello there."
        );
        let _ = handle.join();

        let (err_endpoint, err_handle) = spawn_mock_server(
            "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n".into(),
        );
        let err_cfg = LlamaConfig {
            endpoint: err_endpoint,
            ..Default::default()
        };
        let err = translate_gloss(&err_cfg, &["HELLO".into()]).unwrap_err();
        assert!(err.contains("503"));
        let _ = err_handle.join();
    }
}
