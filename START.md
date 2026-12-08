# 🚀 Quick Start 

## Claude Code: 

Get Claude Code talking to your local harness in three steps:

1. **Install Claude Code**
   ```bash
   npm install -g @anthropic-ai/claude-code
   ```

2. **Redirect to Harness**
   Point Claude Code to your local server instance. Since the harness manages the actual API keys, you can use the pilot key  for test but better apply an official one in hours::
   ```bash
   export ANTHROPIC_BASE_URL=http://<gatewayip>:8000
   export ANTHROPIC_API_KEY=sk-api03-pilot-key
   ```

3. **Launch**
   ```bash
   claude
   ```

## 🔒 HTTPS & SSL Setup

For secure connections or specific integration requirements, the harness supports HTTPS. 

**How to enable:**
Place `cert.pem` and `key.pem` in the project root directory. The `scripts/run.sh` script automatically detects these files and configures the server for SSL.

**Generate self-signed certificates:**
If you don't have certificates, you can generate them using OpenSSL:
```bash
openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem -sha256 -days 365 -nodes
```

**Trust the Certificate:**
To avoid SSL warnings when using a self-signed certificate, add it to your system's trusted store:
```bash
sudo cp cert.pem /usr/local/share/ca-certificates/cwcodebot.crt
sudo update-ca-certificates
```
Additionally, for Python-based tools and some clients, set the CA bundle environment variables:
```bash
export REQUESTS_CA_BUNDLE=$(pwd)/cert.pem
export SSL_CERT_FILE=$(pwd)/cert.pem
```
