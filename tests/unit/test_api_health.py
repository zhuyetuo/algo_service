import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


@pytest.fixture(scope="module")
def client():
    with patch("main.init_db", new_callable=AsyncMock), \
         patch("main.close_db", new_callable=AsyncMock), \
         patch("main.start_scheduler"), \
         patch("main.stop_scheduler"):
        import main
        from fastapi.testclient import TestClient
        with TestClient(main.app) as c:
            yield c


def _make_session_mock():
    mock_session = AsyncMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=None)
    mock_session.execute = AsyncMock()
    mock_cm = MagicMock()
    mock_cm.return_value = mock_session
    return mock_cm


def _make_httpx_mock(status_code=200):
    mock_http = AsyncMock()
    mock_http.__aenter__ = AsyncMock(return_value=mock_http)
    mock_http.__aexit__ = AsyncMock(return_value=None)
    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    mock_http.post = AsyncMock(return_value=mock_resp)
    return mock_http


class TestHealthEndpoint:
    def test_health_default_edge_mode_no_tdengine(self, client):
        """默认端侧模式下 TDengine 已弃用屏蔽，不应发起 TDengine HTTP 请求且状态为 ok。"""
        mock_cm = _make_session_mock()
        with patch("main.AsyncSessionLocal", mock_cm), \
             patch("httpx.AsyncClient") as mock_client_cls:
            response = client.get("/health")
            mock_client_cls.assert_not_called()

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["mysql"] == "ok"
        assert body["tdengine"] == "disabled"
        assert "disabled" in body["behavior_inference"]
        assert body["skin_model"]["available"] is True

    def test_health_mysql_down(self, client):
        mock_cm = MagicMock()
        mock_session = AsyncMock()
        mock_session.__aenter__ = AsyncMock(side_effect=Exception("connection refused"))
        mock_session.__aexit__ = AsyncMock(return_value=None)
        mock_cm.return_value = mock_session

        with patch("main.AsyncSessionLocal", mock_cm):
            response = client.get("/health")

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "degraded"
        assert body["mysql"] != "ok"

    def test_health_legacy_tdengine_enabled_and_down(self, client):
        """若显式开启旧版服务端推理，TDengine 不可达时返回 degraded。"""
        from config import settings
        mock_cm = _make_session_mock()
        mock_http = AsyncMock()
        mock_http.__aenter__ = AsyncMock(side_effect=Exception("timeout"))
        mock_http.__aexit__ = AsyncMock(return_value=None)

        with patch.object(settings, "enable_server_behavior_inference", True), \
             patch("main.AsyncSessionLocal", mock_cm), \
             patch("httpx.AsyncClient", return_value=mock_http):
            response = client.get("/health")

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "degraded"
        assert body["tdengine"] != "ok"
