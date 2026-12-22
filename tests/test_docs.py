from pathlib import Path


README = Path(__file__).parents[1] / "README.md"


def test_readme_documents_macos_setup_and_e2e_commands():
    text = README.read_text(encoding="utf-8")
    macos = text.split("## macOS", 1)[1].split("\n## ", 1)[0]
    assert "python3.11 -m venv .venv-tests" in macos
    assert "Python 3.11 or newer" in macos
    assert text.index("python3.11 -m venv .venv-tests") < text.index(".venv-tests/bin/python")
    assert "Development](#development)" in macos
    assert "plugins validate" in macos
    assert "mktemp -d" in macos
    assert '(\n  HERMES_HOME="$(mktemp -d ' in macos
    assert 'HERMES_HOME="$(mktemp -d ' in macos
    assert "|| exit 1" in macos
    assert "  export HERMES_HOME" in macos
    assert "hermes-loopguard/upstream" not in macos
    assert "../sandbox" not in macos
