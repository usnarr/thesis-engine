import getpass
from collections.abc import Callable
from pathlib import Path

import pytest
from filing_site import EMAIL, Harness, write_config
from golden import record
from recording import Leak, check_private, list_private
from rows import make_sec_list
from web import Web

from thesischeck import companies
from thesischeck.config import CONFIG_ENV, Config, Edgar

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "agent",
    [
        f"Recorder Test {EMAIL}",
        f"Recorder Test ({EMAIL})",
        f"Recorder Test <{EMAIL}>",
        f"Recorder Test<{EMAIL}>",
        f"Recorder Test, mailto:{EMAIL}.",
        f"Recorder Test contact={EMAIL}",
        f"Recorder/{EMAIL}",
        f"Recorder|{EMAIL}|1.0",
    ],
)
def test_lists_agent_and_bare_address_when_agent_holds_an_address(config: Config, agent: str):
    cfg = config.model_copy(update={"edgar": Edgar(user_agent=agent)})

    assert {agent, EMAIL} <= set(list_private(cfg, None))


def test_lists_repo_path_with_both_separators(config: Config):
    assert {str(ROOT), ROOT.as_posix()} <= set(list_private(config, None))


@pytest.mark.parametrize(
    ("make_text", "kind"),
    [
        (lambda: str(Path.home()), "home path"),
        (lambda: ROOT.as_posix(), "repo path"),
        (getpass.getuser, "user name"),
        (lambda: f"Recorder Test {EMAIL}", "user agent"),
        (lambda: EMAIL, "address"),
        (lambda: "made-up-key", "API key"),
    ],
)
def test_names_kind_without_string_when_data_holds_private_string(
    config: Config, monkeypatch: pytest.MonkeyPatch, make_text: Callable[[], str], kind: str
):
    for name in ("LOGNAME", "USER", "LNAME", "USERNAME"):
        monkeypatch.setenv(name, "zq-recorder-user")
    monkeypatch.setenv("HOME", "/zq-recorder-home")
    monkeypatch.setenv("USERPROFILE", "/zq-recorder-home")
    cfg = config.model_copy(update={"edgar": Edgar(user_agent=f"Recorder Test {EMAIL}")})
    text = make_text()

    with pytest.raises(Leak) as error:
        check_private("page", text.encode(), list_private(cfg, "made-up-key"))

    assert kind in str(error.value)
    assert text not in str(error.value)


@pytest.mark.parametrize(
    ("agent", "name"),
    [
        (f"Recorder Test {EMAIL}", "Recorder Test"),
        (f"Recorder Test ({EMAIL})", "Recorder Test"),
        (f"Recorder Test<{EMAIL}>", "Recorder Test"),
        (f"Recorder Test, mailto:{EMAIL}.", "Recorder Test"),
        (f"Recorder Test contact={EMAIL}", "Recorder Test"),
        (f"{EMAIL} Recorder Test", "Recorder Test"),
        (f"Recorder|{EMAIL}|1.0", "Recorder"),
        (EMAIL, None),
    ],
)
def test_lists_name_without_address_when_agent_holds_both(
    config: Config, agent: str, name: str | None
):
    cfg = config.model_copy(update={"edgar": Edgar(user_agent=agent)})

    kinds = list_private(cfg, None)

    assert [text for text, kind in kinds.items() if kind == "name in the user agent"] == (
        [name] if name else []
    )


PRIVATE = {f"Recorder Test {EMAIL}": "user agent", EMAIL: "address", "Recorder Test": "name"}
USER, HOST = EMAIL.split("@")
HIDDEN = {
    "JSON escape": rf'{{"a": ["{USER}\u0040{HOST}"]}}',
    "JSON key": rf'{{"{USER}\u0040{HOST}": 1}}',
    "JSON value with a duplicate key": rf'{{"a": "{USER}\u0040{HOST}", "a": "x"}}',
    "JSON string with HTML": rf'{{"a": "{USER}\u003cb\u003e@\u003c/b\u003e{HOST}"}}',
    "JSON string with percent": rf'{{"a": "{USER}\u002540{HOST}"}}',
    "entity": f"<html><body>{USER}&#64;{HOST}</body></html>",
    "hexadecimal entity": f"<html><body>{USER}&#x40;{HOST}</body></html>",
    "named entity": f"<html><body>{USER}&commat;{HOST}</body></html>",
    "entity in an attribute": f'<html><a href="mailto:{USER}&#64;{HOST}">x</a></html>',
    "entity in a comment": f"<html><!-- {USER}&#64;{HOST} --></html>",
    "title": f"<html><title>{USER}<b>@</b>{HOST}</title></html>",
    "percent": f"<html><body>{USER}%40{HOST}</body></html>",
    "percent as entity": f"<html><body>{USER}&#37;40{HOST}</body></html>",
    "tags": f"<html><body>{USER}<b>@</b>{HOST}</body></html>",
    "tags in capitals": f"<html><body>{USER.upper()}<b>@</b>{HOST.upper()}</body></html>",
    "bytes that are not UTF-8": f"<html><body>\xe9 {USER}&#64;{HOST}</body></html>",
}


@pytest.mark.parametrize("name", HIDDEN)
def test_refuses_data_when_an_encoded_form_holds_address(name: str):
    with pytest.raises(Leak, match=r"private string \(address\)"):
        check_private("page", HIDDEN[name].encode("latin-1"), PRIVATE)


@pytest.mark.parametrize(
    "text",
    [
        "RECORDER  test",
        "Recorder\r\n\tTest",
        "<p>Recorder&nbsp;Test</p>",
        "Recorder%20Test",
        r'{"a": "Recorder\nTest"}',
    ],
)
def test_refuses_data_when_name_has_other_case_or_white_space(text: str):
    with pytest.raises(Leak, match=r"private string \(name\)"):
        check_private("page", text.encode(), PRIVATE)


def test_finds_name_with_an_accent_when_page_is_not_utf_8():
    page = "<html><body>Zq Jos\xe9</body></html>".encode("cp1252")

    with pytest.raises(Leak, match="user name"):
        check_private("page", page, {"zq jos\xe9": "user name"})


def test_finds_name_in_utf_8_when_another_byte_of_the_page_is_wrong():
    page = "<html><body>Zq Jos\xe9</body></html>".encode() + b"\xe9"

    with pytest.raises(Leak, match="user name"):
        check_private("page", page, {"zq jos\xe9": "user name"})


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be", "utf-32"])
@pytest.mark.parametrize("text", [f'{{"a": "{EMAIL}"}}', f"<html>{EMAIL}</html>"])
def test_refuses_data_when_it_holds_nul_bytes(encoding: str, text: str):
    with pytest.raises(Leak, match="page holds a NUL byte"):
        check_private("page", b"caf\xc3\xa9 " + text.encode(encoding), PRIVATE)


@pytest.mark.parametrize(
    "data",
    [
        b"<p>&#" + b"9" * 5000 + b";</p>",
        b"[" * 200_000 + b"]" * 200_000,
        b'{"n": ' + b"9" * 5000 + b', "a": "zq"}',
    ],
    ids=["long entity", "deep JSON", "long JSON number"],
)
def test_refuses_data_when_it_cannot_be_decoded(data: bytes):
    with pytest.raises(Leak, match="page cannot be searched"):
        check_private("page", data, PRIVATE)


@pytest.mark.parametrize(
    "path",
    [
        path
        for folder in ("golden", "fixtures")
        for kind in ("csv", "json")
        for path in ROOT.glob(f"tests/{folder}/*/*.{kind}")
    ],
    ids=lambda path: f"{path.parent.parent.name}/{path.parent.name}/{path.name}",
)
def test_accepts_recorded_file_when_it_holds_no_private_string(path: Path):
    check_private(path.name, path.read_bytes(), PRIVATE)


@pytest.mark.parametrize(
    "text",
    [
        None,
        f'[edgar]\nuser_agnet = "Recorder Test {EMAIL}"\n',
        f'[edgar]\n"Recorder Test {EMAIL}" = 1\n',
        f'[edgar."Recorder Test {EMAIL}"]\n',
        f'["Recorder Test {EMAIL}"]\n["Recorder Test {EMAIL}"]\n',
    ],
    ids=["missing file", "value", "key", "table", "duplicate table"],
)
def test_names_variable_without_path_or_value_when_config_is_wrong(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    text: str | None,
):
    path = tmp_path / "zq-recorder-user"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    monkeypatch.setenv(CONFIG_ENV, str(path))

    assert record.main(["--edgar"]) == 1

    error = capsys.readouterr().err
    assert CONFIG_ENV in error
    assert path.name not in error
    assert tmp_path.name not in error
    assert EMAIL not in error


def test_names_field_without_value_when_fred_key_is_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    path = tmp_path / "tc.toml"
    write_config(path, f"Recorder Test {EMAIL}")
    with path.open("a", encoding="utf-8") as file:
        file.write('\n[fred]\napi_key_env = "zq-made-up-key"\n')
    monkeypatch.setenv(CONFIG_ENV, str(path))

    assert record.main(["--fred"]) == 1

    output = capsys.readouterr()
    [line] = output.err.splitlines()
    assert "fred.api_key_env" in line
    assert "zq-made-up-key" not in output.out + output.err


def test_prints_one_line_without_a_write_when_a_page_holds_private_string(
    tmp_path: Path,
    web: Web,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    Harness(tmp_path, web, monkeypatch)
    web.pages[companies.SEC_TICKERS_URL] = make_sec_list([("NVDA", "1045810", EMAIL)])
    golden_dir = tmp_path / "golden"
    monkeypatch.setattr(record, "GOLDEN_DIR", golden_dir)

    assert record.main(["--edgar", "NVDA"]) == 1

    [line] = capsys.readouterr().err.splitlines()
    assert line == (
        "company_tickers.json would hold a private string (address). It was not written."
    )
    assert not golden_dir.exists()
