from deltarag import text as T
from deltarag.diff import Para, match_paragraphs


def paras(texts):
    return [Para(i, T.content_hash(t), T.normalize(t)) for i, t in enumerate(texts)]


def test_normalize_and_hash_ignore_whitespace():
    assert T.normalize("  a \n\t b  ") == "a b"
    assert T.content_hash("a  b") == T.content_hash("a\nb")
    assert T.content_hash("a b") != T.content_hash("a c")


def test_split_paragraphs():
    assert T.split_paragraphs("one\ntwo\n\n\nthree  \n \n") == ["one two", "three"]
    assert T.split_paragraphs(["  x ", "", "y"]) == ["x", "y"]


def test_statuses():
    old = paras(
        [
            "the quick brown fox jumps over the lazy dog near the river bank today",
            "completely unrelated sentence about quarterly revenue",
            "this paragraph will be removed entirely",
        ]
    )
    new = paras(
        [
            "the quick brown fox jumps over the lazy dog near the river bank today",
            "completely unrelated sentence about quarterly revenue growth",
            "a brand new paragraph",
        ]
    )
    matches = match_paragraphs(old, new, threshold=0.8)
    by_new = {m.new_position: m for m in matches if m.new_position is not None}
    assert by_new[0].status == "unchanged" and by_new[0].old_position == 0
    assert by_new[1].status == "modified" and by_new[1].old_position == 1
    assert by_new[2].status == "new"
    removed = [m for m in matches if m.status == "removed"]
    assert [m.old_position for m in removed] == [2]


def test_moved_paragraph_is_unchanged():
    old = paras(["alpha one", "beta two", "gamma three"])
    new = paras(["gamma three", "alpha one", "beta two"])
    matches = match_paragraphs(old, new)
    assert [m.status for m in matches] == ["unchanged"] * 3
    assert [m.old_position for m in matches] == [2, 0, 1]


def test_duplicates_pair_in_order():
    old = paras(["same text here", "same text here"])
    new = paras(["same text here", "same text here", "same text here"])
    matches = match_paragraphs(old, new)
    assert [m.status for m in matches] == ["unchanged", "unchanged", "new"]
    assert [m.old_position for m in matches[:2]] == [0, 1]


def test_best_pairs_win():
    old = paras(["a b c d e f g h i j", "a b c d e f g h x y"])
    new = paras(["a b c d e f g h i k"])
    (m, removed) = match_paragraphs(old, new, threshold=0.6)
    assert m.status == "modified" and m.old_position == 0
    assert removed.status == "removed" and removed.old_position == 1


def test_deterministic():
    old = paras([f"word{i} shared tokens here" for i in range(20)])
    new = paras([f"word{i} shared tokens here now" for i in range(20)])
    assert match_paragraphs(old, new, 0.5) == match_paragraphs(old, new, 0.5)
