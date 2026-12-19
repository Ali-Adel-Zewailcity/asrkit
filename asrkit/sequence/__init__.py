"""Alignment-free sequence objectives: CTC and transducer lattices, losses, gradients and alignments."""
from .ctc import (CTCTopology, collapse, ctc_min_frames, ctc_is_feasible, extend_labels, ctc_topology,
                  ctc_forward, ctc_backward, ctc_log_likelihood, ctc_loss, ctc_posteriors,
                  ctc_loss_and_grad, ctc_loss_batch, ctc_align, count_ctc_alignments,
                  enumerate_ctc_alignments, ctc_brute_force_log_prob)
from .transducer import (transducer_forward, transducer_backward, transducer_log_likelihood,
                         transducer_loss, transducer_loss_and_grad, transducer_align, count_transducer_alignments,
                         transducer_brute_force_log_prob, sequence_cross_entropy)

__all__ = [
    "CTCTopology", "collapse", "ctc_min_frames", "ctc_is_feasible", "extend_labels", "ctc_topology",
    "ctc_forward", "ctc_backward", "ctc_log_likelihood", "ctc_loss", "ctc_posteriors",
    "ctc_loss_and_grad", "ctc_loss_batch", "ctc_align", "count_ctc_alignments",
    "enumerate_ctc_alignments", "ctc_brute_force_log_prob",
    "transducer_forward", "transducer_backward", "transducer_log_likelihood", "transducer_loss",
    "transducer_loss_and_grad", "transducer_align", "count_transducer_alignments", "transducer_brute_force_log_prob",
    "sequence_cross_entropy",
]
