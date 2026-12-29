"""Fixed, case-insensitive text proxies shared by the paper's offline analyses."""

# Original rule used for the reference system and the error analysis (Appendix E).
SELF_REPORT = (r"\b(?:i (?:have|had|was diagnosed with|got diagnosed with|suffer from|struggle with|deal with) "
               r"(?:\w+ ){0,2}depression|my depression|i'?m depressed|i am depressed|"
               r"diagnosed with (?:\w+ ){0,2}depression)\b")

# Broader, post-hoc pattern used in the false-negative analysis (Appendix F).
DISCLOSURE = (r"\b(?:i (?:have|had|was diagnosed with|got diagnosed with|suffer from|struggle with|deal with|am dealing with|"
              r"have been dealing with|battle) (?:\w+ ){0,2}depression|my (?:\w+ )?depression|i'?m depressed|i am depressed|"
              r"i'?ve been depressed|diagnosed (?:me )?with (?:\w+ ){0,3}(?:depression|mdd|dysthymia)|"
              r"i (?:have|had) (?:mdd|dysthymia))\b")
