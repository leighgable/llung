// llung-core/src/media/image.rs
//
// Lightweight image transfer: the `/llung/img/1.0.0` request-response
// protocol shared by every node and the relay. Scope is deliberately
// narrow — PEER AVATARS and MESSAGE IMAGE ATTACHMENTS:
//
// - Blobs are bounded (MAX_IMAGE_BYTES, 8 MiB — real photos, not just
//   avatars). Anything bigger travels by other means later; the relay
//   is a €5 VPS, not a CDN. Model attachments keep the smaller
//   MAX_MODEL_IMAGE_BYTES cap (vision APIs reject big data URLs).
// - Puts are validated (size cap, sha256(cid) == data, image/* only) on
//   BOTH sides, so a junk-spewing peer can't fill the store.
// - `Put` is an upload to whoever serves it (relay cache, or a peer that
//   asked); `Get` fetches by content id.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// libp2p stream protocol for image transfer.
pub const IMAGE_PROTOCOL: &str = "/llung/img/1.0.0";
/// Hard cap per transferred image (attachments + avatars). Shared by
/// every node AND the relay — both sides validate against it, so it
/// can only change with a coordinated rebuild.
pub const MAX_IMAGE_BYTES: usize = 8 * 1024 * 1024;
/// What a model backend accepts as an inline image attachment. Kept
/// separate from the transfer cap: Anthropic et al. reject multi-MB
/// base64 data URLs even though the p2p transfer carries them fine.
pub const MAX_MODEL_IMAGE_BYTES: usize = 512 * 1024;
/// Codec bound for the image protocol: payload + cid/mime/CBOR
/// headroom. Explicit on BOTH sides — the cbor defaults (1 MiB req /
/// 10 MiB resp) would silently cut larger puts.
pub const IMAGE_WIRE_MAX: u64 = MAX_IMAGE_BYTES as u64 + 64 * 1024;

/// The cbor codec every image behaviour (client AND relay) must use,
/// so request/response size limits match the validated payload cap.
pub fn image_codec()
-> libp2p::request_response::cbor::codec::Codec<ImageRequest, ImageResponse> {
    libp2p::request_response::cbor::codec::Codec::default()
        .set_request_size_maximum(IMAGE_WIRE_MAX)
        .set_response_size_maximum(IMAGE_WIRE_MAX)
}
/// identify agent_version a relay server advertises; clients use it to
/// pick whom to cache images on / fetch images from.
pub const RELAY_AGENT_VERSION: &str = "/llung/relay/1.0.0";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImageRequest {
    /// Upload a small image into the peer's/relay's cache.
    Put {
        cid: String,
        mime_type: String,
        data: Vec<u8>,
    },
    /// Fetch a cached image by content id.
    Get { cid: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImageResponse {
    PutAck { accepted: bool, reason: Option<String> },
    Got { mime_type: String, data: Vec<u8> },
    NotFound,
}

/// sha256 hex digest — the same content id `generate_cid_from_bytes`
/// produces elsewhere in the codebase.
pub fn image_cid(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Validation every receiver applies before storing or acking a Put.
/// Returns the rejection reason, if invalid.
pub fn validate_image_put(cid: &str, mime_type: &str, data: &[u8]) -> Result<(), String> {
    if data.is_empty() {
        return Err("empty image".into());
    }
    if data.len() > MAX_IMAGE_BYTES {
        return Err(format!(
            "{} bytes exceeds the {}-byte lightweight cap",
            data.len(),
            MAX_IMAGE_BYTES
        ));
    }
    if !mime_type.starts_with("image/") {
        return Err(format!("not an image mime: {mime_type}"));
    }
    if image_cid(data) != cid {
        return Err("cid does not match the image data".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_accepts_good_puts() {
        let data = b"fake-png-bytes";
        let cid = image_cid(data);
        assert!(validate_image_put(&cid, "image/png", data).is_ok());
    }

    #[test]
    fn validate_rejects_junk() {
        let data = b"fake-png-bytes";
        let cid = image_cid(data);
        assert!(validate_image_put("deadbeef", "image/png", data).is_err());
        assert!(validate_image_put(&cid, "text/plain", data).is_err());
        assert!(validate_image_put(&cid, "image/png", &[]).is_err());
        let big = vec![0u8; MAX_IMAGE_BYTES + 1];
        assert!(validate_image_put(&image_cid(&big), "image/png", &big).is_err());
    }

    #[test]
    fn request_response_round_trip_through_cbor_shape() {
        let req = ImageRequest::Put {
            cid: "abc".into(),
            mime_type: "image/png".into(),
            data: vec![1, 2, 3],
        };
        let json = serde_json::to_value(&req).unwrap();
        let back: ImageRequest = serde_json::from_value(json).unwrap();
        assert_eq!(req, back);
        let resp = ImageResponse::NotFound;
        let back: ImageResponse =
            serde_json::from_value(serde_json::to_value(&resp).unwrap()).unwrap();
        assert_eq!(resp, back);
    }
}
