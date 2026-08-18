//! Cognitum smoke test.
//!
//! Verifies the toolchain, the SDK wiring, and your API key against the live
//! gateway at https://api.cognitum.one.
//!
//! Run with:  COGNITUM_API_KEY=cog_... cargo run

use std::sync::Arc;

use cognitum_one::agentic::{
    StaticApiKeyCredentialProvider, StaticApiKeyCredentialProviderOptions,
};
use cognitum_one::meta_llm::{MetaLlmClient, MetaLlmClientConfig};

const BASE_URL: &str = "https://api.cognitum.one";

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let key = std::env::var("COGNITUM_API_KEY").map_err(|_| {
        "COGNITUM_API_KEY is not set. Create a key at https://cognitum.one/auth/signup \
         (dashboard -> settings), then: export COGNITUM_API_KEY=cog_..."
    })?;
    println!("api key: {}... ({} chars)", &key[..key.len().min(8)], key.len());

    // StaticApiKeyCredentialProvider reads COGNITUM_API_KEY itself and sends it
    // as X-API-Key (ADR-0003).
    let credentials = StaticApiKeyCredentialProvider::new(
        "meta-llm",
        BASE_URL,
        BASE_URL,
        StaticApiKeyCredentialProviderOptions::default(),
    )?;

    let mut config = MetaLlmClientConfig::new(BASE_URL);
    config.credential_provider = Some(Arc::new(credentials));
    let llm = MetaLlmClient::new(config)?;

    // These hit /v1/health and /v1/models — the canonical routes that are
    // actually live. (The root cloud Client's catalog/orders/mcp/brain
    // resources still call legacy paths and 404; see the notes in the repo.)
    let health = llm.health().await?;
    println!("health: {:#?}", health.data);

    let models = llm.models().await?;
    println!("models: {:#?}", models.data);

    Ok(())
}
