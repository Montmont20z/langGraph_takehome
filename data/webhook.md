# Webhooks and Delivery Logs

PulseStack sends real-time event notifications to registered HTTPS endpoints using HTTP POST requests.

## Signature Verification
- Every webhook request includes an `X-PulseStack-Signature` header containing an HMAC-SHA256 hex digest of the raw request payload signed with your endpoint signing secret.
- Reject any webhook payload whose computed HMAC signature does not match the header value.

## Retries and Delivery Log Retention
- If your endpoint responds with a non-2xx status code or times out after 10 seconds, PulseStack retries delivery with exponential backoff up to 5 attempts over 24 hours.
- Webhook delivery logs, including request payloads, response status codes, and latency metrics, are retained for 30 days on Free and Pro plans, and for 90 days on Enterprise plans.