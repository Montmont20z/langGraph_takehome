# Authentication

The PulseStack API supports two authentication methods for programmatic access: API Keys and OAuth 2.0 Client Credentials.

## API Keys
- API keys are scoped to a single workspace and can be generated in the Developer Dashboard.
- Live keys use the prefix `ps_live_` and sandbox keys use the prefix `ps_test_`.
- Pass your API key in the `Authorization` header using the Bearer scheme: `Authorization: Bearer ps_live_your_key`.
- API keys do not expire automatically, but administrators can rotate or revoke them immediately from the dashboard.

## OAuth 2.0 Client Credentials
- Multi-tenant integrations should use the OAuth 2.0 Client Credentials flow via `POST /v1/oauth/token`.
- Exchange your `client_id` and `client_secret` for a short-lived JWT access token.
- OAuth access tokens expire after 3600 seconds (1 hour) and must be refreshed by requesting a new token.