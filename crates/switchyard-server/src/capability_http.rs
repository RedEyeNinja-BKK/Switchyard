// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One pooled HTTP client per declared capability deadline.
//!
//! A capability engine's deadline is declared per client, so the pool is keyed by it. Two
//! clients that declare the same deadline share one connection pool; a client that declares
//! none uses the default.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use reqwest::Client;

/// Deadline used by a capability client that declares none.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);

/// Clients keyed by their declared deadline.
///
/// Built lazily: a deployment that serves no capability pays for no connection pool, and a
/// deadline that is never used opens no sockets.
#[derive(Clone, Default)]
pub(crate) struct ClientSet {
    clients: Arc<Mutex<BTreeMap<u64, Client>>>,
}

impl ClientSet {
    /// The client for `timeout_seconds`, building it on first use.
    pub(crate) fn get(&self, timeout_seconds: Option<u64>) -> Result<Client, String> {
        let seconds = timeout_seconds.unwrap_or(DEFAULT_TIMEOUT.as_secs());
        // A declared zero is a mistake, not an instant deadline: reqwest treats a zero
        // timeout as "no timeout at all", which would silently remove the bound the
        // operator asked for.
        let seconds = if seconds == 0 {
            DEFAULT_TIMEOUT.as_secs()
        } else {
            seconds
        };
        let mut clients = self.clients.lock();
        if let Some(client) = clients.get(&seconds) {
            return Ok(client.clone());
        }
        let client = Client::builder()
            .timeout(Duration::from_secs(seconds))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|error| {
                format!("could not build a capability HTTP client with a {seconds}s deadline: {error}")
            })?;
        clients.insert(seconds, client.clone());
        Ok(client)
    }
}
