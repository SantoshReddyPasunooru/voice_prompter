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


def test_clarification_mode_defaults_to_auto(toml_project):
    settings = config.load_settings(project_root=toml_project())
    assert settings.clarification_mode == "auto"
    assert settings.clarification_mode == config.DEFAULT_CLARIFICATION_MODE


def test_clarification_mode_env_var_overrides_everything(monkeypatch, toml_project, tmp_path):
    monkeypatch.setenv("VP_CLARIFICATION_MODE", "off")
    scope = tmp_path / "proj"
    scope.mkdir()
    (scope / "voice_prompter.toml").write_text('[clarification]\nmode = "always"\n')
    settings = config.load_settings(project_root=toml_project(), scope_root=scope)
    assert settings.clarification_mode == "off"


def test_clarification_mode_invalid_env_var_raises(monkeypatch, toml_project):
    monkeypatch.setenv("VP_CLARIFICATION_MODE", "sometimes")
    try:
        config.load_settings(project_root=toml_project())
        raise AssertionError("expected ConfigError")
    except config.ConfigError as exc:
        assert "sometimes" in str(exc)


def test_clarification_mode_per_project_override_wins_over_global(tmp_path):
    project_root = tmp_path / "voice_prompter"
    project_root.mkdir()
    (project_root / "pyproject.toml").write_text('[project]\nname = "tmp"\n')
    (project_root / "voice_prompter.toml").write_text('[clarification]\nmode = "auto"\n')

    scope = tmp_path / "target_project"
    scope.mkdir()
    (scope / "voice_prompter.toml").write_text('[clarification]\nmode = "off"\n')

    settings = config.load_settings(project_root=project_root, scope_root=scope)
    assert settings.clarification_mode == "off"


def test_clarification_mode_falls_back_to_global_toml(tmp_path):
    project_root = tmp_path / "voice_prompter"
    project_root.mkdir()
    (project_root / "pyproject.toml").write_text('[project]\nname = "tmp"\n')
    (project_root / "voice_prompter.toml").write_text('[clarification]\nmode = "always"\n')

    scope = tmp_path / "target_project"
    scope.mkdir()  # no voice_prompter.toml of its own

    settings = config.load_settings(project_root=project_root, scope_root=scope)
    assert settings.clarification_mode == "always"


def test_clarification_mode_unknown_toml_key_raises(toml_project):
    root = toml_project("[clarification]\nbogus_key = true\n")
    try:
        config.load_settings(project_root=root)
        raise AssertionError("expected ConfigError")
    except config.ConfigError as exc:
        assert "bogus_key" in str(exc)


def test_clarifier_style_defaults_to_options(toml_project):
    settings = config.load_settings(project_root=toml_project())
    assert settings.clarifier_style == "options"
    assert settings.clarifier_style == config.DEFAULT_CLARIFIER_STYLE


def test_clarifier_style_env_var_overrides_toml(monkeypatch, toml_project, tmp_path):
    monkeypatch.setenv("VP_CLARIFIER_STYLE", "voice")
    scope = tmp_path / "proj"
    scope.mkdir()
    (scope / "voice_prompter.toml").write_text('[clarification]\nstyle = "options"\n')
    settings = config.load_settings(project_root=toml_project(), scope_root=scope)
    assert settings.clarifier_style == "voice"


def test_clarifier_style_invalid_env_var_raises(monkeypatch, toml_project):
    monkeypatch.setenv("VP_CLARIFIER_STYLE", "sometimes")
    try:
        config.load_settings(project_root=toml_project())
        raise AssertionError("expected ConfigError")
    except config.ConfigError as exc:
        assert "sometimes" in str(exc)


def test_clarifier_style_per_project_toml_override(tmp_path):
    project_root = tmp_path / "voice_prompter"
    project_root.mkdir()
    (project_root / "pyproject.toml").write_text('[project]\nname = "tmp"\n')
    (project_root / "voice_prompter.toml").write_text('[clarification]\nstyle = "options"\n')

    scope = tmp_path / "target_project"
    scope.mkdir()
    (scope / "voice_prompter.toml").write_text('[clarification]\nstyle = "voice"\n')

    settings = config.load_settings(project_root=project_root, scope_root=scope)
    assert settings.clarifier_style == "voice"


def test_clarification_mode_and_style_are_independent(monkeypatch, toml_project):
    # mode and style live in the same [clarification] toml section but are
    # genuinely orthogonal settings -- setting one shouldn't affect the other.
    root = toml_project('[clarification]\nmode = "always"\nstyle = "voice"\n')
    settings = config.load_settings(project_root=root)
    assert settings.clarification_mode == "always"
    assert settings.clarifier_style == "voice"


def test_browser_enabled_by_default(toml_project):
    settings = config.load_settings(project_root=toml_project())
    assert settings.browser_enabled is True
    assert settings.browser_deny_list == config.DEFAULT_BROWSER_DENY_LIST


def test_browser_can_be_disabled_via_toml(toml_project):
    root = toml_project("[browser]\nenabled = false\n")
    settings = config.load_settings(project_root=root)
    assert settings.browser_enabled is False


def test_browser_deny_list_extends_the_default(toml_project, tmp_path):
    scope = tmp_path / "proj"
    scope.mkdir()
    (scope / "voice_prompter.toml").write_text('[browser]\ndeny_list = ["internal.example.com"]\n')
    settings = config.load_settings(project_root=toml_project(), scope_root=scope)
    assert "internal.example.com" in settings.browser_deny_list
    assert "mail.google.com" in settings.browser_deny_list  # default still present


def test_browser_unknown_toml_key_raises(toml_project):
    root = toml_project("[browser]\nbogus_key = true\n")
    try:
        config.load_settings(project_root=root)
        raise AssertionError("expected ConfigError")
    except config.ConfigError as exc:
        assert "bogus_key" in str(exc)


def test_notes_disabled_by_default(toml_project):
    settings = config.load_settings(project_root=toml_project())
    assert settings.notes_enabled is False


def test_notes_can_be_enabled_via_toml(toml_project):
    root = toml_project("[notes]\nenabled = true\n")
    settings = config.load_settings(project_root=root)
    assert settings.notes_enabled is True


def test_notes_unknown_toml_key_raises(toml_project):
    root = toml_project("[notes]\nbogus_key = true\n")
    try:
        config.load_settings(project_root=root)
        raise AssertionError("expected ConfigError")
    except config.ConfigError as exc:
        assert "bogus_key" in str(exc)


def test_memory_enabled_by_default(toml_project):
    settings = config.load_settings(project_root=toml_project())
    assert settings.memory_enabled is True


def test_memory_can_be_disabled_via_toml(toml_project):
    root = toml_project("[memory]\nenabled = false\n")
    settings = config.load_settings(project_root=root)
    assert settings.memory_enabled is False


def test_scope_toml_overrides_project_toml_for_new_sections(tmp_path):
    project_root = tmp_path / "voice_prompter"
    project_root.mkdir()
    (project_root / "pyproject.toml").write_text('[project]\nname = "tmp"\n')
    (project_root / "voice_prompter.toml").write_text("[notes]\nenabled = false\n")

    scope = tmp_path / "target_project"
    scope.mkdir()
    (scope / "voice_prompter.toml").write_text("[notes]\nenabled = true\n")

    settings = config.load_settings(project_root=project_root, scope_root=scope)
    assert settings.notes_enabled is True
