from asrkit.data import Utterance, filter_weak_pairs

H = "So, the next thing we do: take the output and feed it back in. Then, we do it again, until done."
M = ("so the next thing we do is we take the output and we feed it back in and then we do it again "
     "and again until it is done")


def U(i, text, **extra):
    return Utterance(i, f"{i}.wav", text, extra=extra)


def test_each_reason_and_order():
    utts = [U("ok", H, language="en"), U("mach", M, language="en"), U("empty", "  "),
            U("lang", "Un texte français, très bien écrit.", language="en"), U("dup", H, language="en"),
            U("leak", "Completely separate sentence about the weather today, which is nice.", language="en")]
    rep = filter_weak_pairs(utts, spoken_language_fn=lambda u: "fr" if u.id == "lang" else "en",
                            eval_texts=["completely separate sentence about the weather today which is nice"])
    assert [u.id for u in rep.kept] == ["ok"]
    assert {k: [u.id for u in v] for k, v in rep.rejected.items()} == {
        "empty": ["empty"], "machine_generated": ["mach"], "language_mismatch": ["lang"],
        "contaminated": ["leak"], "duplicate": ["dup"]}
    assert rep.n_rejected == 5 and rep.keep_fraction == 1 / 6


def test_filters_can_be_switched_off_and_input_is_not_mutated():
    utts = [U("a", M), U("b", M)]
    rep = filter_weak_pairs(utts, machine_filter=False, dedupe_threshold=None)
    assert len(rep.kept) == 2 and rep.rejected == {} and len(utts) == 2
    assert filter_weak_pairs([]).keep_fraction == 0.0
