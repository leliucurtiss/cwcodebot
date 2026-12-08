from fastapi.responses import JSONResponse

class LoggingMiddleware:
    def __init__(self, app, logger):
        self.app = app
        self.logger = logger

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = scope["method"]
        path = scope["path"]
        
        status_code = [None]
        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                status_code[0] = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as e:
            self.logger.error(f"Request failed: {method} {path} - Error: {e}")
            raise e
        finally:
            if status_code[0] and status_code[0] >= 400:
                self.logger.error(f"Error Response: {method} {path} - Status: {status_code[0]}")

class APIKeyMiddleware:
    def __init__(self, app, authorized_keys: list[str], logger=None, excluded_paths: list[str] = None):
        self.app = app
        self.authorized_keys = authorized_keys
        self.logger = logger
        self.excluded_paths = excluded_paths or []

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if path == "/" or any(path.startswith(p) for p in self.excluded_paths):
            await self.app(scope, receive, send)
            return

        if not self.authorized_keys:
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        auth_header = headers.get(b"authorization", b"").decode("utf-8")
        api_key_header = headers.get(b"x-api-key", b"").decode("utf-8")

        provided_key = None
        if auth_header.startswith("Bearer "):
            provided_key = auth_header[7:].strip()
        elif api_key_header:
            provided_key = api_key_header.strip()

        if not provided_key or provided_key not in self.authorized_keys:
            if self.logger:
                self.logger.warning(f"Unauthorized access attempt: provided_key='{provided_key}', authorized_keys={self.authorized_keys}")
            else:
                print(f"Unauthorized access attempt: provided_key='{provided_key}'")
            
            response = JSONResponse(
                status_code=401,
                content={"error": "Unauthorized", "detail": "Invalid or missing API key"},
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)
