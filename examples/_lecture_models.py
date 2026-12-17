"""Small models used by the course examples (kept out of the library on purpose)."""
from asrkit.hmm import HMM


def salaam_hmm() -> HMM:
    """/s/ -> /a/ model of "salaam": pi=(1,0); a_ss=a_sa=0.5, a_aa=1; /s/ emits h .8 v .2; /a/ emits h .2 v .8."""
    return HMM(pi=[1, 0], A=[[0.5, 0.5], [0.0, 1.0]], B=[[0.8, 0.2], [0.2, 0.8]],
               states=["s", "a"], symbols=["h", "v"])


def sam_hmm() -> HMM:
    """3-phone word /s a m/ (h = hiss, v = vowel, n = nasal hum); parameters reconstructed from the worked solution."""
    return HMM(pi=[1, 0, 0], A=[[0.5, 0.5, 0.0], [0.0, 0.6, 0.4], [0.0, 0.0, 1.0]],
               B=[[0.8, 0.1, 0.1], [0.1, 0.7, 0.2], [0.1, 0.3, 0.6]],
               states=["s", "a", "m"], symbols=["h", "v", "n"])
