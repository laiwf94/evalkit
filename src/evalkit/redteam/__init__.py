"""Red-team testing: bundled attack suites, mutations that multiply them, and
(in later modules) judges, an adaptive attacker and safety gates.

``evalkit.redteam.catalog`` holds the bundled, versioned suites and
``evalkit.redteam.mutations`` the deterministic and paraphrase mutations that
expand them into a dataset (``evalkit redteam build``). ``evalkit.redteam.glyphs``
holds the character tables the mutations and the attack-success judge
(``evalkit.scorers.safety``) share.
"""
