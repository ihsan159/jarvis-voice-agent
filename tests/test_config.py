from jarvis.config import Settings, parse_allowlist


def test_parse_allowlist():
    assert parse_allowlist("Notepad=notepad.exe; calc = calc.exe;bad;=x") == {
        "notepad": "notepad.exe",
        "calc": "calc.exe",
    }


def test_from_env(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text("JARVIS_LLM_MODEL=claude-sonnet-5-5\nJARVIS_LLM_FALLBACKS=false\nJARVIS_HISTORY_TURNS=3\n")
    for key in ("JARVIS_LLM_MODEL", "JARVIS_LLM_FALLBACKS", "JARVIS_HISTORY_TURNS"):
        monkeypatch.delenv(key, raising=False)
    s = Settings.from_env(env)
    assert s.llm_model == "claude-sonnet-5-5"
    assert s.llm_fallbacks is False
    assert s.history_turns == 3
    assert s.llm_effort == "low"


def test_defaults_without_env_file(monkeypatch, tmp_path):
    monkeypatch.delenv("JARVIS_LLM_MODEL", raising=False)
    s = Settings.from_env(tmp_path / "missing.env")
    assert s.llm_model == "claude-opus-5-5"
    assert "notepad" in s.app_allowlist
