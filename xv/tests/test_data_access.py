"""Tests for the arXiv URL functions."""

import pytest

from xv.data_access import arxiv_url


@pytest.mark.parametrize(
    "uri, identifier",
    [
        ("0704.0001", "0704.0001"),
        ("2202.01037", "2202.01037"),
        ("2202.01037v2", "2202.01037v2"),
        ("arXiv:2202.01037", "2202.01037"),
        ("arxiv:2202.01037v3", "2202.01037v3"),
        ("hep-th/9901001", "hep-th/9901001"),
        ("arXiv:math.GT/0309136", "math.GT/0309136"),
        ("cond-mat.str-el/0309136", "cond-mat.str-el/0309136"),
        ("10.48550/arXiv.2202.01037", "2202.01037"),
        ("doi:10.48550/arXiv.2202.01037", "2202.01037"),
        ("doi://10.48550/arxiv.hep-th/9901001", "hep-th/9901001"),
        (" 0704.0001 ", "0704.0001"),
    ],
)
def test_arxiv_url_of_an_identifier(uri, identifier):
    assert arxiv_url(uri) == f"https://arxiv.org/abs/{identifier}"
    assert arxiv_url(uri, "pdf") == f"https://arxiv.org/pdf/{identifier}"
    assert arxiv_url(uri, "html") == f"https://ar5iv.labs.arxiv.org/html/{identifier}"


def test_arxiv_url_changes_the_resource_of_a_url():
    url = "https://arxiv.org/abs/0704.0001"
    assert arxiv_url(url, "pdf") == "https://arxiv.org/pdf/0704.0001"
    html = arxiv_url(url, "html")
    assert html == "https://ar5iv.labs.arxiv.org/html/0704.0001"
    assert arxiv_url(html, "abs") == url


@pytest.mark.parametrize(
    "uri",
    [
        "10.1000/182",
        "doi:10.1038/nature12373",
        "10.3233",
        "issues/1234567",  # no 34th month
        "1999.1234",
        "hep-th/9913001",
        "-/9901001",
        "\u0660\u0667\u0660\u0664.\u0660\u0660\u0660\u0661",  # 0704.0001, not in ASCII
    ],
)
def test_what_is_not_on_arxiv_gets_no_arxiv_url(uri):
    assert arxiv_url(uri) == uri
    with pytest.raises(ValueError, match="not arxiv-parsable"):
        arxiv_url(uri, if_unparsable=None)
