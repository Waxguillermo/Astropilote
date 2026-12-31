"""Tests for the standalone read-only AstroPilote MCP server (`astropilote-mcp` / `sky_server`)."""

from __future__ import annotations

import asyncio
import json

from mcp import Client

from astropilote.mcp import sky_server
from astropilote.mcp.common import invoke


def _run(coro):
    return asyncio.run(coro)


def test_sky_mcp_server_exposes_typed_astronomy_tools() -> None:
    async def check() -> None:
        async with Client(sky_server.mcp) as sky:
            sky_tools = {t.name: t for t in (await sky.list_tools()).tools}
            assert set(sky_tools) == {
                "search_catalog",
                "get_object",
                "geocode",
                "night",
                "weather",
                "visibility",
            }
            assert sky_tools["night"].input_schema["properties"]["lat"]["type"] == "number"
            assert "obs_date" in sky_tools["night"].input_schema["required"]

    _run(check())


def test_sky_geocode_via_mcp(monkeypatch) -> None:
    monkeypatch.setattr(
        sky_server.world_tools,
        "geocode",
        lambda place_name: {"found": True, "place_name": place_name, "lat": 39.74, "lon": -104.99},
    )

    async def check() -> None:
        async with Client(sky_server.mcp) as client:
            await client.list_tools()
            result = await client.call_tool("geocode", {"place_name": "Denver"})
            assert not result.is_error
            assert result.structured_content == {
                "ok": True,
                "data": {"found": True, "place_name": "Denver", "lat": 39.74, "lon": -104.99},
            }

    _run(check())


def test_sky_night_via_mcp(monkeypatch) -> None:
    monkeypatch.setattr(
        sky_server.sky_tools,
        "night",
        lambda **kwargs: {"date": kwargs["obs_date"], "days": kwargs["days"]},
    )

    async def check() -> None:
        async with Client(sky_server.mcp) as client:
            await client.list_tools()
            result = await client.call_tool(
                "night", {"lat": 48.4, "lon": 2.7, "obs_date": "2026-11-17", "days": 2}
            )
            assert result.structured_content == {
                "ok": True,
                "data": {"date": "2026-11-17", "days": 2},
            }

    _run(check())


def test_sky_rejects_invalid_coordinates_and_calendar_dates() -> None:
    async def check() -> None:
        async with Client(sky_server.mcp) as client:
            await client.list_tools()
            bad_lat = await client.call_tool(
                "night", {"lat": 120.0, "lon": 2.7, "obs_date": "2026-11-17"}
            )
            assert bad_lat.is_error

            bad_date = await client.call_tool(
                "night", {"lat": 45.76, "lon": 4.84, "obs_date": "2026-13-45"}
            )
            assert bad_date.is_error

    _run(check())


def test_invoke_types_value_errors_and_hides_unexpected_exceptions() -> None:
    def bad_value() -> None:
        raise ValueError("days must be positive")

    def bad_json() -> None:
        json.loads("{not-json-secret")

    def crash() -> None:
        raise KeyError("internal-secret")

    refused = invoke(bad_value)
    assert refused.is_error
    assert refused.structured_content["error"]["code"] == "INVALID_ARGUMENT"
    assert refused.structured_content["error"]["message"] == "days must be positive"

    decode_failed = invoke(bad_json)
    assert decode_failed.is_error
    assert decode_failed.structured_content["error"]["code"] == "TOOL_EXECUTION_ERROR"
    assert decode_failed.structured_content["error"]["details"]["exception"] == "JSONDecodeError"
    assert "not-json-secret" not in json.dumps(decode_failed.structured_content)

    crashed = invoke(crash)
    assert crashed.is_error
    assert crashed.structured_content["error"]["code"] == "TOOL_EXECUTION_ERROR"
    assert "internal-secret" not in json.dumps(crashed.structured_content)
    assert json.loads(crashed.content[0].text) == crashed.structured_content


def test_invoke_redirects_stdout_prints_to_stderr(capsys) -> None:
    def noisy_tool() -> dict[str, str]:
        print("bootstrap progress should never leak to stdout")
        return {"status": "ok"}

    result = invoke(noisy_tool)
    captured = capsys.readouterr()
    assert not result.is_error
    assert captured.out == ""
    assert "bootstrap progress should never leak to stdout" in captured.err


def test_settings_derives_index_paths_from_custom_data_dir(tmp_path) -> None:
    from astropilote.config import Settings

    custom = tmp_path / "astro-cache"
    cfg = Settings(DATA_DIR=custom)
    assert cfg.data_dir == custom
    assert cfg.sqlite_index_path == custom / "index" / "astropilote.sqlite3"
    assert cfg.bm25_path == custom / "index" / "bm25"
    assert cfg.vectors_path == custom / "index" / "vectors.npz"


def test_server_json_manifest_matches_pyproject_and_readme() -> None:
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    pkg_version = pyproject["project"]["version"]
    manifest = json.loads((root / "server.json").read_text(encoding="utf-8"))
    readme = (root / "README.md").read_text(encoding="utf-8")

    assert manifest["name"] == "io.github.waxguillermo/astropilote"
    assert manifest["version"] == pkg_version
    assert manifest["packages"][0]["registryType"] == "pypi"
    assert manifest["packages"][0]["identifier"] == "astropilote"
    assert manifest["packages"][0]["version"] == pkg_version
    assert f"mcp-name: {manifest['name']}" in readme
