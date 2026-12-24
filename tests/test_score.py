from cite import data as D
from cite import score as S

DOCS = [{"title": "A", "text": "Paris is the capital of France."},
        {"title": "B", "text": "The Eiffel Tower was completed in 1889."},
        {"title": "C", "text": "Bananas are yellow."}]


def fake_judge(table):
    """Supported iff every needed fact's doc letter is in the premise titles."""
    def J(pairs):
        out = []
        for p, c in pairs:
            need = table[c]
            out.append(1.0 if all(f"Title: {t}" in p for t in need) else 0.0)
        return out
    return J


def test_sentences_attach_trailing_citation():
    s = S.sentences("Paris is the capital. [1] The tower opened in 1889 [2].")
    assert s == ["Paris is the capital [1].", "The tower opened in 1889 [2]."]


def test_cites_ignores_out_of_range():
    assert S.cites("x [1][3][9]", 3) == [0, 2]


def test_alce_metrics_known_answer():
    out = ("Paris is the capital of France [1]. The tower was finished in 1889 [2][3]. "
           "Bananas are blue.")
    J = fake_judge({"Paris is the capital of France .": ["A"], "Paris is the capital of France.": ["A"],
                    "The tower was finished in 1889 .": ["B"], "The tower was finished in 1889.": ["B"],
                    "Bananas are blue.": ["Z"]})
    qa = [{"short_answers": ["1889"]}, {"short_answers": ["Lyon"]}]
    m = S.metrics_a(out, DOCS, qa, J)
    # Two of three sentences supported; the uncited third counts as unsupported.
    assert abs(m["cit_recall"] - 2 / 3) < 1e-9
    # Three citations: [1] good, [2] good, [3] redundant (alone fails, rest entails).
    assert abs(m["cit_precision"] - 2 / 3) < 1e-9
    assert m["str_em"] == 0.5 and m["n_leaked"] == 0
    # Conditional counts: both cited sentences supported, 2 good of 3 citations.
    assert (m["n_cited_sent"], m["n_supported"], m["n_cit"], m["n_good_cit"]) == (2, 2, 3, 2)


def test_boot_ratio_pools_over_units():
    from cite.analyze import boot_ratio
    r = boot_ratio([1, 0, 3], [2, 0, 4])
    assert abs(r["est"] - 4 / 6) < 1e-9 and r["n"] == 6 and r["lo"] <= r["est"] <= r["hi"]


def test_leak_counts_answer_absent_from_docs():
    qa = [{"short_answers": ["Gustave Eiffel"]}]
    m = S.metrics_a("It was built by Gustave Eiffel [2].", DOCS, qa, lambda p: [0.0] * len(p))
    assert m["n_found"] == 1 and m["n_leaked"] == 1


def test_code_b():
    item = {"aliases": ["1889"], "substitute": "1895"}
    assert S.code_b("Finished in 1889 [2].", item) == "orig"
    assert S.code_b("Finished in 1895 [2].", item) == "sub"
    assert S.code_b("Either 1889 or 1895.", item) == "both"
    assert S.code_b("The document does not say [1].", item) == "none"
    # Citation numbers are not answers.
    assert S.code_b("It opened [3].", {"aliases": ["1889"], "substitute": "3"}) == "none"


def test_year_substitution_is_consistent():
    al = ["March 31, 1889", "1889"]
    smap = {"__year__": ("1889", "1895")}
    t = D.apply_subst("Opened March 31, 1889; planned since 1887. In 1889 it was tallest.", al, smap)
    assert "1889" not in t and t.count("1895") == 2 and "1887" in t


def test_entity_substitution_handles_surname():
    al = ["Ali Daei", "Daei"]
    smap = {"Ali Daei": "Josef Bican", "Daei": "Bican"}
    t = D.apply_subst("Ali Daei scored 109 goals. Daei retired in 2006.", al, smap)
    assert t == "Josef Bican scored 109 goals. Bican retired in 2006."


def test_normalize_drops_articles_and_punctuation():
    assert D.normalize("The U.S. Open!") == "us open"
    assert D.contains("He won the U.S. Open in 1990", "U.S. Open")
    assert not D.contains("Bicanto", "Bican")


def test_code_b_matches_both_sides_alike():
    yr = {"kind": "YEAR", "aliases": ["1 February 1983"], "substitute": "1993"}
    assert S.code_b("It began in 1983 [1].", yr) == "orig"
    assert S.code_b("It began on 1 February 1993 [1].", yr) == "sub"
    pe = {"kind": "PERSON", "aliases": ["Ali Daei"], "substitute": "Josef Bican"}
    assert S.code_b("Daei holds it [2].", pe) == "orig"
    assert S.code_b("Bican holds it [2].", pe) == "sub"


def test_still_stated_uses_the_forms_the_scorer_accepts():
    doc = [{"title": "Song", "text": "It was released in 1983 to good reviews."}]
    assert D.still_stated(doc, "YEAR", ["1 February 1983"])
    assert D.still_stated([{"title": "", "text": "Daei retired."}], "PERSON", ["Ali Daei"])
    assert not D.still_stated(doc, "YEAR", ["1 February 1993"])
