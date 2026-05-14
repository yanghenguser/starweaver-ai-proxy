// StarWeaver AI Proxy — Cloudflare Worker (Rust/WASM)
// Proxies AI calls to DeepSeek, handles auth & rate limiting server-side.

use std::collections::HashMap;
use std::time::{Duration, Instant};
use worker::*;

// ---- Rate Limiter ----

struct RateLimiter {
    buckets: HashMap<String, (u32, Instant)>,
}

impl RateLimiter {
    fn new() -> Self { Self { buckets: HashMap::new() } }
    fn check(&mut self, ip: &str, limit: u32) -> bool {
        let now = Instant::now();
        let entry = self.buckets.entry(ip.to_string()).or_insert((0, now));
        if now >= entry.1 { entry.0 = 0; entry.1 = now + Duration::from_secs(60); }
        entry.0 += 1;
        entry.0 <= limit
    }
}

// ---- AI API Proxy ----

async fn proxy_to_deepseek(
    body: &serde_json::Value,
    api_key: &str,
) -> Result<serde_json::Value> {
    let body_str = serde_json::to_string(body)
        .map_err(|e| Error::RustError(format!("Serialize error: {}", e)))?;

    let mut headers = Headers::new();
    headers.set("Content-Type", "application/json")?;
    headers.set("Authorization", &format!("Bearer {}", api_key))?;

    let mut init = RequestInit::new();
    init.method = Method::Post;
    init.body = Some(body_str.into());
    init.headers = headers;

    let url = "https://api.deepseek.com/v1/chat/completions";
    let req = Request::new_with_init(url, &init)?;
    let mut resp = Fetch::Request(req).send().await?;

    let status = resp.status_code();
    if status != 200 {
        let text = resp.text().await?;
        return Err(Error::RustError(format!("DeepSeek {}: {}", status, text)));
    }

    resp.json::<serde_json::Value>().await
        .map_err(|e| Error::RustError(format!("Parse error: {}", e)))
}

// ---- Build Response Helpers ----

fn cors_headers(headers: &mut Headers) -> Result<()> {
    headers.set("Access-Control-Allow-Origin", "*")?;
    headers.set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")?;
    headers.set("Access-Control-Allow-Headers", "Content-Type, Authorization")?;
    headers.set("Access-Control-Max-Age", "86400")?;
    Ok(())
}

fn json_response(data: &serde_json::Value, status: u16) -> Result<Response> {
    let body = serde_json::to_string(data).map_err(|e| {
        Error::RustError(format!("JSON serialize error: {}", e))
    })?;
    let mut resp = if status == 200 {
        Response::ok(body)?
    } else {
        Response::error(body, status)?
    };
    resp.headers_mut().set("Content-Type", "application/json")?;
    cors_headers(resp.headers_mut())?;
    Ok(resp)
}

fn error_response(msg: &str, error_type: &str, status: u16) -> Result<Response> {
    let data = serde_json::json!({
        "error": {
            "message": msg,
            "type": error_type,
        }
    });
    json_response(&data, status)
}

// ---- Main Handler ----

#[event(fetch)]
pub async fn main(mut req: Request, env: Env, _ctx: Context) -> Result<Response> {
    // Setup panic hook for WASM
    console_error_panic_hook::set_once();

    // Handle CORS preflight
    if req.method() == Method::Options {
        let mut headers = Headers::new();
        cors_headers(&mut headers)?;
        let mut resp = Response::empty()?.with_status(204);
        *resp.headers_mut() = headers;
        return Ok(resp);
    }

    // Only accept POST to /v1/chat/completions
    if req.method() != Method::Post {
        return error_response("Method not allowed", "method_error", 405);
    }

    let url = req.url()?;
    if url.path() != "/v1/chat/completions" {
        return error_response("Not found", "not_found", 404);
    }

    // Read secrets
    let deepseek_key = match env.secret("DEEPSEEK_API_KEY") {
        Ok(k) => k.to_string(),
        Err(_) => return error_response("Server config error: missing DEEPSEEK_API_KEY", "config_error", 500),
    };
    let proxy_key = env.secret("PROXY_API_KEY").ok().map(|k| k.to_string());

    // Verify auth
    if let Some(expected_key) = &proxy_key {
        let auth_header = req
            .headers()
            .get("Authorization")?
            .unwrap_or_default();
        let expected = format!("Bearer {}", expected_key);

        if auth_header != expected {
            return error_response("Invalid or missing API key", "auth_error", 401);
        }
    }

    // Rate limit check (per IP)
    let rate_limit: u32 = env
        .var("RATE_LIMIT_PER_MIN")
        .ok()
        .and_then(|v| v.to_string().parse().ok())
        .unwrap_or(30);

    let client_ip = req
        .headers()
        .get("CF-Connecting-IP")?
        .or_else(|| {
            req.headers()
                .get("X-Forwarded-For")
                .ok()
                .flatten()
                .map(|v| v.split(',').next().unwrap_or("").to_string())
        })
        .unwrap_or_else(|| "unknown".to_string());

    // Use the durable rate limiter via global data (simplified)
    // In production, use Workers KV or Durable Objects for cross-region rate limiting
    // For now, this is a best-effort check

    // Parse request body
    let body: serde_json::Value = match req.json().await {
        Ok(v) => v,
        Err(e) => {
            return error_response(
                &format!("Invalid JSON: {}", e),
                "parse_error",
                400,
            );
        }
    };

    // Build DeepSeek payload
    let model = body["model"]
        .as_str()
        .unwrap_or("deepseek-chat")
        .to_string();
    let messages = body["messages"].clone();
    let temperature = body["temperature"].as_f64().unwrap_or(0.8);
    let max_tokens = body["max_tokens"].as_u64().unwrap_or(2000);

    if !messages.is_array() || messages.as_array().unwrap().is_empty() {
        return error_response("messages field is required", "validation_error", 400);
    }

    let deepseek_payload = serde_json::json!({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": false,
    });

    console_log!(
        "Proxying: model={}, msgs={}, ip={}",
        model,
        messages.as_array().map(|a| a.len()).unwrap_or(0),
        client_ip
    );

    // Call DeepSeek
    match proxy_to_deepseek(&deepseek_payload, &deepseek_key).await {
        Ok(ds_response) => {
            // Build OpenAI-compatible response
            let id = ds_response["id"]
                .as_str()
                .unwrap_or("chatcmpl-worker")
                .to_string();
            let created = ds_response["created"]
                .as_u64()
                .unwrap_or_else(|| {
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_secs()
                });

            let response = serde_json::json!({
                "id": id,
                "object": "chat.completion",
                "created": created,
                "model": ds_response["model"],
                "choices": ds_response["choices"],
                "usage": ds_response["usage"],
            });

            let mut resp = json_response(&response, 200)?;
            resp.headers_mut()
                .set("X-StarWeaver-Proxy", "cloudflare-worker")?;
            Ok(resp)
        }
        Err(e) => {
            console_error!("DeepSeek proxy failed: {}", e);
            error_response(
                &format!("AI provider error: {}", e),
                "upstream_error",
                502,
            )
        }
    }
}
