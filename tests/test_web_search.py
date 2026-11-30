from voice_prompter.tools.web_search import build_google_search_tools


def test_build_google_search_tools_returns_one_tool():
    tools = build_google_search_tools()
    assert len(tools) == 1


def test_google_search_tool_bypasses_the_multi_tools_limit():
    # Every agent in this pipeline already has custom function tools
    # (read_file_tool, search_files_tool, ...) -- ADK's built-in tools
    # don't mix with those by default, so this has to be True, not the
    # library's own default (False).
    (tool,) = build_google_search_tools()
    assert tool.bypass_multi_tools_limit is True


def test_build_google_search_tools_returns_a_fresh_instance_each_time():
    # Not the shared `google_search` singleton ADK exports -- that one
    # defaults bypass_multi_tools_limit to False.
    (first,) = build_google_search_tools()
    (second,) = build_google_search_tools()
    assert first is not second
