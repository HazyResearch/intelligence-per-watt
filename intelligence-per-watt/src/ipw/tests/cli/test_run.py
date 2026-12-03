"""Tests for cli/run.py -- ipw run CLI command."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from ipw.cli import cli
from ipw.cli.run import _default_mcp_tool_spec_for_dataset, _is_cloud_model, _resolve_openhands_mcp_tools


class TestIsCloudModel:
    """Test cloud model detection logic."""

    def test_anthropic_prefix_is_cloud(self) -> None:
        assert _is_cloud_model("anthropic/claude-opus-4-6", "http://localhost:8000") is True

    def test_gemini_prefix_is_cloud(self) -> None:
        assert _is_cloud_model("gemini/gemini-3.1-pro", "http://localhost:8000") is True

    def test_openai_prefix_with_localhost_is_local(self) -> None:
        # openai/ prefix + localhost = local vLLM server, not cloud OpenAI
        assert _is_cloud_model("openai/gpt-oss-120b", "http://localhost:8000") is False

    def test_openai_prefix_with_custom_url_is_cloud(self) -> None:
        # openai/ prefix + non-local URL = cloud OpenAI
        assert _is_cloud_model("openai/gpt-5.4", "http://my-server:8000") is True

    def test_bare_model_with_localhost_is_local(self) -> None:
        assert _is_cloud_model("llama3.2:1b", "http://localhost:8000") is False

    def test_azure_prefix_is_cloud(self) -> None:
        assert _is_cloud_model("azure/gpt-4", "http://localhost:8000") is True

    def test_vertex_ai_prefix_is_cloud(self) -> None:
        assert _is_cloud_model("vertex_ai/gemini-pro", "http://localhost:8000") is True

    def test_openai_prefix_with_127_is_local(self) -> None:
        # 127.0.0.1 = localhost = local server
        assert _is_cloud_model("openai/gpt-5-mini", "http://127.0.0.1:8000") is False


class TestRunCmd:
    """Test ipw run CLI command."""

    @pytest.fixture()
    def runner(self) -> CliRunner:
        return CliRunner()

    def test_help_text(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["run", "--help"])
        assert result.exit_code == 0
        assert "--agent" in result.output
        assert "--model" in result.output
        assert "--dataset" in result.output
        assert "--export-format" in result.output

    def test_missing_required_agent(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["run", "--model", "test", "--dataset", "gaia"])
        assert result.exit_code != 0
        assert "agent" in result.output.lower() or "Missing" in result.output

    def test_missing_required_model(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["run", "--agent", "react", "--dataset", "gaia"])
        assert result.exit_code != 0

    def test_missing_required_dataset(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["run", "--agent", "react", "--model", "test"])
        assert result.exit_code != 0

    @patch("ipw.execution.exporters.export_summary_json")
    @patch("ipw.execution.exporters.export_jsonl")
    @patch("ipw.execution.agentic_runner.AgenticRunner")
    def test_export_format_parsing(
        self,
        mock_runner_cls: MagicMock,
        mock_export_jsonl: MagicMock,
        mock_export_summary: MagicMock,
        runner: CliRunner,
        tmp_path,
    ) -> None:
        """Verify the run command accepts --export-format and processes it."""
        # The run command imports many things lazily. Rather than mocking
        # the entire internal chain, just confirm the CLI parses the argument
        # without crashing on unknown agents.
        result = runner.invoke(
            cli,
            [
                "run",
                "--agent", "nonexistent-agent",
                "--model", "test-model",
                "--dataset", "gaia",
                "--export-format", "jsonl",
            ],
        )
        # Should fail with "Unknown agent" not a crash
        assert result.exit_code != 0
        assert "Unknown agent" in result.output or "nonexistent-agent" in result.output

    def test_help_includes_concurrency(self, runner: CliRunner) -> None:
        """Verify --concurrency appears in help text."""
        result = runner.invoke(cli, ["run", "--help"])
        assert result.exit_code == 0
        assert "--concurrency" in result.output

    def test_help_includes_dataset_kwargs(self, runner: CliRunner) -> None:
        """Verify --dataset-kwargs appears in help text."""
        result = runner.invoke(cli, ["run", "--help"])
        assert result.exit_code == 0
        assert "--dataset-kwargs" in result.output

    def test_help_includes_agent_kwargs(self, runner: CliRunner) -> None:
        """Verify --agent-kwargs appears in help text."""
        result = runner.invoke(cli, ["run", "--help"])
        assert result.exit_code == 0
        assert "--agent-kwargs" in result.output

    def test_default_deepresearch_tools_include_search_and_bash(self) -> None:
        tools = _default_mcp_tool_spec_for_dataset("browsecomp")

        assert tools is not None
        assert "web_search" in tools
        assert "bash" in tools

    def test_web_search_provider_passes_through(self) -> None:
        tools = _resolve_openhands_mcp_tools([{"type": "web_search", "provider": "firecrawl"}])

        assert tools["web_search"].provider == "firecrawl"

    def test_unknown_web_search_provider_is_a_cli_error(self) -> None:
        import click

        with pytest.raises(click.ClickException, match="mcp_tools.web_search"):
            _resolve_openhands_mcp_tools([{"type": "web_search", "provider": "bing"}])

    def test_summary_records_web_search_provider(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from ipw.cli.run import _summarize_agent_kwargs

        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        monkeypatch.delenv("SPECSTREAM_API_KEY", raising=False)
        monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
        tools = _resolve_openhands_mcp_tools(["web_search", "think"])

        summary = _summarize_agent_kwargs({"mcp_tools": tools})

        assert summary["mcp_tools"] == ["think", "web_search"]
        assert summary["web_search_provider"] == "firecrawl"

    def test_specstream_provider_passes_through(self) -> None:
        tools = _resolve_openhands_mcp_tools([{"type": "web_search", "provider": "specstream"}])

        assert tools["web_search"].provider == "specstream"

    def test_summary_records_specstream_provider(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from ipw.cli.run import _summarize_agent_kwargs

        for key in ("TAVILY_API_KEY", "FIRECRAWL_API_KEY", "FIRECRAWL_API_URL"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("SPECSTREAM_API_KEY", "ss-test")
        tools = _resolve_openhands_mcp_tools(["web_search"])

        summary = _summarize_agent_kwargs({"mcp_tools": tools})

        assert summary["web_search_provider"] == "specstream"

    def test_default_coding_tools_include_file_write(self) -> None:
        tools = _default_mcp_tool_spec_for_dataset("swebench")

        assert tools is not None
        assert "file_write" in tools
        assert "code_interpreter" in tools

    def test_chat_datasets_do_not_get_default_tools(self) -> None:
        assert _default_mcp_tool_spec_for_dataset("wildchat") is None
