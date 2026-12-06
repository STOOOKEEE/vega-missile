//! API keys (`name key` per line), constant-time Bearer check and per-key concurrency limits.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use axum::http::{header, HeaderMap};
use subtle::ConstantTimeEq;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use super::error::ApiError;

/// Keys shorter than this are refused: they could be guessed.
const MIN_KEY_LEN: usize = 16;
/// Name used in logs and limits when `--no-auth` is on.
const ANONYMOUS: &str = "anonymous";
const BEARER: &str = "Bearer ";

pub struct Auth {
    /// `None`: no authentication (loopback only, checked by the caller).
    keys: Option<Vec<ApiKey>>,
    limits: HashMap<String, Arc<Semaphore>>,
    max_concurrent: usize,
}

struct ApiKey {
    name: String,
    secret: Vec<u8>,
}

/// An authenticated caller holding one of its concurrent-request slots.
pub struct Caller {
    pub name: String,
    /// Frees the slot when the request ends.
    _permit: OwnedSemaphorePermit,
}

impl Auth {
    /// Reads a key file: one `name key` per line, `#` comments and blank lines ignored.
    pub fn from_file(path: &Path, max_concurrent: usize) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let keys = parse_keys(&text).with_context(|| format!("parse {}", path.display()))?;
        Self::new(Some(keys), max_concurrent)
    }

    pub fn disabled(max_concurrent: usize) -> Result<Self> {
        Self::new(None, max_concurrent)
    }

    fn new(keys: Option<Vec<ApiKey>>, max_concurrent: usize) -> Result<Self> {
        ensure!(max_concurrent > 0, "the per-key concurrent request limit must be at least 1");
        let names: Vec<String> = match &keys {
            Some(keys) => keys.iter().map(|k| k.name.clone()).collect(),
            None => vec![ANONYMOUS.to_string()],
        };
        let limits = names.into_iter().map(|name| (name, Arc::new(Semaphore::new(max_concurrent)))).collect();
        Ok(Self { keys, limits, max_concurrent })
    }

    pub fn key_count(&self) -> Option<usize> {
        self.keys.as_ref().map(Vec::len)
    }

    /// Takes one of the concurrent-request slots of `name` (from [`Auth::authenticate`]).
    pub fn admit(&self, name: String) -> Result<Caller, ApiError> {
        let permit = self.limits[&name]
            .clone()
            .try_acquire_owned()
            .map_err(|_| ApiError::rate_limited(format!("at most {} concurrent requests per key", self.max_concurrent)))?;
        Ok(Caller { name, _permit: permit })
    }

    /// Name of the key the request carries (every key is compared, in constant time).
    pub fn authenticate(&self, headers: &HeaderMap) -> Result<String, ApiError> {
        let Some(keys) = &self.keys else { return Ok(ANONYMOUS.to_string()) };
        let token = headers
            .get(header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix(BEARER))
            .ok_or_else(|| ApiError::unauthorized("missing API key (Authorization: Bearer ...)"))?;
        let mut found = None;
        for key in keys {
            if bool::from(key.secret.ct_eq(token.trim().as_bytes())) {
                found = Some(key.name.clone());
            }
        }
        found.ok_or_else(|| ApiError::unauthorized("invalid API key"))
    }
}

fn parse_keys(text: &str) -> Result<Vec<ApiKey>> {
    let mut keys: Vec<ApiKey> = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line_no = index + 1;
        let mut fields = line.split_whitespace();
        let (Some(name), Some(secret), None) = (fields.next(), fields.next(), fields.next()) else {
            bail!("line {line_no}: expected `name key`");
        };
        ensure!(secret.len() >= MIN_KEY_LEN, "line {line_no}: key of {name} is shorter than {MIN_KEY_LEN} characters");
        ensure!(name != ANONYMOUS, "line {line_no}: the name {ANONYMOUS} is reserved");
        ensure!(keys.iter().all(|k| k.name != name), "line {line_no}: duplicate name {name}");
        ensure!(keys.iter().all(|k| k.secret != secret.as_bytes()), "line {line_no}: duplicate key");
        keys.push(ApiKey { name: name.to_string(), secret: secret.as_bytes().to_vec() });
    }
    ensure!(!keys.is_empty(), "no key found");
    Ok(keys)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    fn headers(token: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(header::AUTHORIZATION, HeaderValue::from_str(&format!("Bearer {token}")).unwrap());
        headers
    }

    #[test]
    fn parses_and_checks_keys() {
        let keys = parse_keys("# friends\nhermes test-key-hermes-01234\n\nmac test-key-mac-0123456789\n").unwrap();
        let auth = Auth::new(Some(keys), 1).unwrap();
        assert_eq!(auth.authenticate(&headers("test-key-mac-0123456789")).unwrap(), "mac");
        assert!(auth.authenticate(&headers("test-key-mac-012345678")).is_err());
        assert!(auth.authenticate(&HeaderMap::new()).is_err());
        let first = auth.admit("hermes".into()).unwrap();
        assert!(auth.admit("hermes".into()).is_err());
        assert!(auth.admit("mac".into()).is_ok());
        drop(first);
        assert!(auth.admit("hermes".into()).is_ok());
    }

    #[test]
    fn rejects_bad_key_files() {
        assert!(parse_keys("solo").is_err());
        assert!(parse_keys("a short").is_err());
        assert!(parse_keys("a 0123456789abcdef\na 0123456789abcdeg").is_err());
        assert!(parse_keys("# empty").is_err());
    }
}
