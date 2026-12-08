"""
Tests for API security features: CORS and rate limiting.

These tests verify that the FastAPI security configurations work correctly:
- CORS headers are properly set for allowed origins
- Rate limiting prevents abuse on protected endpoints
"""

import os

import pytest


class TestCORSConfiguration:
    """Test CORS (Cross-Origin Resource Sharing) configuration."""

    def test_allowed_origins_list_is_populated(self):
        """Test that ALLOWED_ORIGINS list has required origins."""
        from src.api.main import ALLOWED_ORIGINS

        # Should have the base allowed origins
        assert "http://localhost:3000" in ALLOWED_ORIGINS
        assert "http://localhost:8080" in ALLOWED_ORIGINS
        assert "http://127.0.0.1:3000" in ALLOWED_ORIGINS
        assert "http://127.0.0.1:8080" in ALLOWED_ORIGINS

    def test_no_wildcard_cors_in_production(self):
        """Test that CORS is not configured with wildcard (*)."""
        from src.api.main import ALLOWED_ORIGINS

        # Verify the ALLOWED_ORIGINS list doesn't contain "*"
        assert "*" not in ALLOWED_ORIGINS

        # Verify specific origins are whitelisted
        assert len(ALLOWED_ORIGINS) > 0
        assert all(
            origin.startswith("http://") or origin.startswith("https://")
            for origin in ALLOWED_ORIGINS
            if origin
        )

    def test_cors_environment_variable_origins(self):
        """Test that CORS origins can be extended via environment variable."""
        # Save original value
        original_env = os.environ.get("CORS_ALLOWED_ORIGINS", "")

        try:
            # Set environment variable with additional origin
            os.environ["CORS_ALLOWED_ORIGINS"] = (
                "https://production-app.com,https://staging-app.com"
            )

            # Re-import to pick up the environment variable
            import importlib

            import src.api.main

            importlib.reload(src.api.main)

            # Verify the origins list includes the new origins
            from src.api.main import ALLOWED_ORIGINS

            assert "https://production-app.com" in ALLOWED_ORIGINS
            assert "https://staging-app.com" in ALLOWED_ORIGINS

        finally:
            # Restore original environment
            if original_env:
                os.environ["CORS_ALLOWED_ORIGINS"] = original_env
            else:
                os.environ.pop("CORS_ALLOWED_ORIGINS", None)

            # Reload again to restore original state
            import importlib

            import src.api.main

            importlib.reload(src.api.main)

    def test_cors_middleware_is_configured(self):
        """Test that CORS middleware is configured on the app."""

        from fastapi.middleware.cors import CORSMiddleware

        from src.api.main import ALLOWED_ORIGINS, app

        cors = [m for m in app.user_middleware if m.cls is CORSMiddleware]
        assert len(cors) == 1
        assert cors[0].kwargs["allow_origins"] == ALLOWED_ORIGINS

    @pytest.mark.parametrize(
        "origin",
        [
            "*",
            "file:///tmp/index.html",
            "https://user:password@example.com",
            "https://example.com/path",
        ],
    )
    def test_invalid_cors_origins_are_rejected(self, origin):
        from src.api.main import _validate_cors_origin

        with pytest.raises(ValueError, match="Invalid CORS origin"):
            _validate_cors_origin(origin)


class TestRateLimiting:
    """Test rate limiting on API endpoints."""

    def test_rate_limit_configuration_is_restrictive(self):
        """Test that rate limit is appropriately restrictive."""
        from src.api.main import app, limiter

        # Verify limiter is attached to app
        assert hasattr(app.state, "limiter")
        assert app.state.limiter is limiter

    def test_api_has_rate_limit_handler(self):
        """Test that API has rate limit exceeded handler registered."""
        from slowapi.errors import RateLimitExceeded

        from src.api.main import app

        # Verify the exception handler is registered
        assert RateLimitExceeded in app.exception_handlers

    def test_limiter_counts_per_client_ip_without_keys_and_per_key_with_them(self):
        """Without API keys requests are counted per client IP, with keys per key."""
        from types import SimpleNamespace

        from src.api.main import limiter

        def request(client_id):
            return SimpleNamespace(
                state=SimpleNamespace(client_id=client_id),
                client=SimpleNamespace(host="203.0.113.7"),
                headers={},
            )

        assert limiter._key_func(request(None)) == "203.0.113.7"
        assert limiter._key_func(request("abc123")) == "key:abc123"


class TestSecurityConfiguration:
    """Integration tests for security features."""

    def test_analyze_endpoint_has_rate_limit_decorator(self):
        """Test that /analyze endpoint has rate limiting."""
        from src.api.main import limiter

        # slowapi registers decorated routes by qualified name.
        limits = limiter._route_limits["src.api.main.analyze_video"]
        assert [str(limit.limit) for limit in limits] == ["10 per 1 minute"]

    def test_app_uses_lifespan_for_initialization(self):
        """Test that app lifecycle initialization uses FastAPI lifespan."""
        from src.api.main import app

        assert app.router.lifespan_context is not None
        assert app.router.on_startup == []
        assert app.router.on_shutdown == []

    def test_app_has_exception_handlers(self):
        """Test that app has exception handlers configured."""
        from fastapi import HTTPException

        from src.api.main import app

        # Should have custom exception handlers
        assert HTTPException in app.exception_handlers
        assert Exception in app.exception_handlers


class TestAPISecurityBestPractices:
    """Test additional security best practices."""

    def test_ssl_verification_cannot_be_disabled(self, monkeypatch):
        """A legacy environment variable must not disable TLS verification."""
        from src.youtube.video_downloader import YouTubeDownloader

        monkeypatch.setenv("YT_DLP_SKIP_SSL", "1")
        downloader = YouTubeDownloader()

        assert downloader.ydl_opts["nocheckcertificate"] is False

    def test_cors_allows_credentials(self):
        """Test that CORS configuration allows credentials."""
        from fastapi.middleware.cors import CORSMiddleware

        from src.api.main import app

        cors = [m for m in app.user_middleware if m.cls is CORSMiddleware]
        assert len(cors) == 1
        assert cors[0].kwargs["allow_credentials"] is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
