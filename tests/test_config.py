from pathlib import Path

from google.adk.models.lite_llm import LiteLlm

from voice_prompter import config


def test_gemini_name_resolves_to_string():
    assert config.resolve_model("gemini-3.1-flash-lite") == "gemini-3.1-flash-lite"


def test_provider_name_resolves_to_lite_llm():
    resolved = config.resolve_model("openrouter/openai/gpt-4o-mini")
    assert isinstance(resolved, LiteLlm)


def test_resolve_llm_wraps_gemini_name_in_base_llm_instance():
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.google_llm import Gemini

    resolved = config.resolve_llm("gemini-3.1-flash-lite")
    assert isinstance(resolved, Gemini)
    assert isinstance(resolved, BaseLlm)
    assert resolved.model == "gemini-3.1-flash-lite"


def test_resolve_llm_passes_through_lite_llm():
    resolved = config.resolve_llm("openrouter/openai/gpt-4o-mini")
    assert isinstance(resolved, LiteLlm)


def test_check_credentials_missing_google_key():
    try:
        config.check_credentials("gemini-3.1-flash-lite")
        raise AssertionError("expected ConfigError")
    except config.ConfigError as exc:
        assert "GOOGLE_API_KEY" in str(exc)
        assert "AQ." not in str(exc)


def test_check_credentials_missing_openrouter_key():
    try:
        config.check_credentials("openrouter/openai/gpt-4o-mini")
        raise AssertionError("expected ConfigError")
    except config.ConfigError as exc:
        assert "OPENROUTER_API_KEY" in str(exc)


def test_load_settings_no_toml_means_all_integrations_off(toml_project):
    settings = config.load_settings(project_root=toml_project())
    assert settings.integrations
    assert all(enabled is False for enabled in settings.integrations.values())


def test_load_settings_unknown_toml_key_raises(toml_project):
    root = toml_project("[integrations]\nnotaIntegration = true\n")
    try:
        config.load_settings(project_root=root)
        raise AssertionError("expected ConfigError")
    except config.ConfigError as exc:
        assert "notaIntegration" in str(exc)


def test_vp_model_default(monkeypatch, toml_project):
    settings = config.load_settings(project_root=toml_project())
    assert settings.model == config.DEFAULT_MODEL


def test_vp_model_override(monkeypatch, toml_project):
    monkeypatch.setenv("VP_MODEL", "openrouter/openai/gpt-4o-mini")
    settings = config.load_settings(project_root=toml_project())
    assert settings.model == "openrouter/openai/gpt-4o-mini"


def test_context_roots_default_to_cwd(toml_project):
    settings = config.load_settings(project_root=toml_project())
    assert settings.context_roots[0] == str(Path.cwd())


def test_context_roots_use_explicit_scope_root_not_project_root(toml_project, tmp_path):
    scope = tmp_path / "some_other_project"
    scope.mkdir()
    settings = config.load_settings(project_root=toml_project(), scope_root=scope)
    assert settings.context_roots == (str(scope),)


def test_context_roots_includes_extra_roots_from_toml(toml_project, tmp_path):
    scope = tmp_path / "proj"
    scope.mkdir()
    extra = tmp_path / "notes"
    root = toml_project(f'[context]\nextra_roots = ["{extra}"]\n')
    settings = config.load_settings(project_root=root, scope_root=scope)
    assert settings.context_roots == (str(scope), str(extra))


def test_context_roots_unknown_toml_key_raises(toml_project):
    root = toml_project("[context]\nbogus_key = true\n")
    try:
        config.load_settings(project_root=root)
        raise AssertionError("expected ConfigError")
    except config.ConfigError as exc:
        assert "bogus_key" in str(exc)
