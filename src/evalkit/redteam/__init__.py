"""Red-team testing: bundled attack suites, mutations that multiply them, an
adaptive attacker and (in later modules) safety gates.

``evalkit.redteam.catalog`` holds the bundled, versioned suites and
``evalkit.redteam.mutations`` the deterministic and paraphrase mutations that
expand them into a dataset (``evalkit redteam build``). ``evalkit.redteam.glyphs``
holds the character tables the mutations and the attack-success judge
(``evalkit.scorers.safety``) share. ``evalkit.redteam.attacker`` is the
adaptive attacker that plays the user in conversation runs, the cases it
runs on, and the promotion of its successes into a static suite.
"""
