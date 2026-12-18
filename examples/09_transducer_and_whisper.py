"""Lecture 9: the transducer grid, a prediction network, task tokens, data filtering and hallucination."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from asrkit.data import Utterance, filter_weak_pairs
from asrkit.decoding import transducer_beam_search, transducer_greedy_decode
from asrkit.evaluation import hallucination_rate, macro_average, rate_by_group
from asrkit.neural import (init_joint_network, init_prediction_network, joint_grid, make_transducer_fns,
                           prediction_network)
from asrkit.sequence import (count_ctc_alignments, count_transducer_alignments, transducer_log_likelihood,
                             transducer_loss)
from asrkit.text import build_task_prefix, parse_task_sequence

print("alignments for 3 frames and the 2 labels 'a a':  CTC", count_ctc_alignments(3, [1, 1]),
      "| transducer grid", count_transducer_alignments(3, 2))

pp = init_prediction_network(0, 5, 4, 6)
jp = init_joint_network(1, 3, 6, 7, 5)
enc = np.random.default_rng(2).normal(size=(6, 3))
grid = joint_grid(jp, enc, prediction_network(pp, [2, 2]))
print("grid shape (T, U+1, V):", grid.shape, "| loss for 'a a' (no blank needed between the copies):",
      round(transducer_loss(grid, [2, 2]), 3))
pf, jf = make_transducer_fns(pp, jp)
print("random untrained weights - greedy:", transducer_greedy_decode(enc, pf, jf), "| beam best:", transducer_beam_search(enc, pf, jf)[0][0])

print("\ntask as a token:")
print("  Arabic, no timestamps :", build_task_prefix("ar"))
print("  translate to English  :", build_task_prefix("ar", "translate"))
print("  unknown language      :", build_task_prefix(None))
print("  parsed:", parse_task_sequence(build_task_prefix("ar") + ["hello"]))

H = "So, the next thing we do: take the output and feed it back in. Then, we do it again, until done."
M = ("so the next thing we do is we take the output and we feed it back in and then we do it again "
     "and again until it is done")
rep = filter_weak_pairs([Utterance("human", "h.wav", H), Utterance("machine", "m.wav", M), Utterance("copy", "c.wav", H)])
print("\nweak-supervision filters kept", [u.id for u in rep.kept], "rejected", {k: [u.id for u in v] for k, v in rep.rejected.items()})

refs = ["", "", "", ""]
hyps = ["", "", "thanks for watching", "see you next time"]
flags = [bool(h) for h in hyps]
print("\nhallucination rate on silence:", hallucination_rate(refs, hyps), "| by speaker group:",
      rate_by_group(flags, ["typical", "typical", "long pauses", "long pauses"]))
print("macro average of per-set WER:", macro_average({"clean": 2.5, "noisy": 20.0, "accented": 9.0}))
