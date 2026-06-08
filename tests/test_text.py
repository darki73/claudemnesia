"""Text hygiene — strip harness-injected wrappers, recognize standalone markers."""

from claudemnesia.domain.text import clean_text, is_marker


def test_clean_text_strips_noise_tags():
    out = clean_text("real content <system-reminder>ignore me</system-reminder> tail")
    assert "system-reminder" not in out and "ignore me" not in out
    assert "real content" in out and "tail" in out


def test_clean_text_strips_multiple_tags():
    out = clean_text("<command-name>/x</command-name>hello<command-args>y</command-args>")
    assert out == "hello"


def test_clean_text_trims_whitespace():
    assert clean_text("  hi  ") == "hi"


def test_is_marker_matches_interrupt():
    assert is_marker("[Request interrupted by user]")
    assert is_marker("[Request interrupted by user for tool use]")


def test_is_marker_rejects_real_text():
    assert not is_marker("normal text")
    assert not is_marker("[Request interrupted] and then more text")  # not standalone
