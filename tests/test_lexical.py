"""BM25 retriever — ranking, and the corpus-relativity that justifies find_across."""

from builders import conv, msg

from claudemnesia.adapters.retrievers.lexical import BM25Retriever
from claudemnesia.domain.models import Role

R = BM25Retriever()


def _c(*texts):
    return conv([msg(Role.USER, t, ts=f"t{i}", index=i) for i, t in enumerate(texts)])


def test_ranks_matching_turn_first():
    c = _c("apples and oranges", "the zebra crossed the road", "more fruit talk")
    hits = R.search(c, "zebra", k=3)
    assert hits and hits[0].message.index == 1


def test_empty_when_nothing_matches():
    assert R.search(_c("alpha", "beta"), "zzqqnomatch", k=3) == []


def test_scores_are_corpus_relative_so_small_sessions_score_lower():
    # The SAME single occurrence of a term scores HIGHER in a larger corpus: idf rises (the
    # term is proportionally rarer) and length-norm eases. So cross-conversation, a tiny
    # session is systematically out-scored and can be buried — exactly why find_across
    # (idf-free, match counts) exists.
    target = "supercalifragilistic"
    occ = f"{target} appears exactly once here"

    small = _c("nothing relevant here", occ)  # n = 2
    big_texts = [f"filler turn {i} with ordinary words" for i in range(19)] + [occ]
    big = _c(*big_texts)  # n = 20

    s_small = next(h.score for h in R.search(small, target, k=5) if h.message.index == 1)
    s_big = next(h.score for h in R.search(big, target, k=5) if h.message.index == len(big_texts) - 1)
    assert s_big > s_small
