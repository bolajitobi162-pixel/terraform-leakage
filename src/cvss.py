#!/usr/bin/env python3
"""
cvss.py

A self-contained CVSS v3.1 Base Score calculator.

Implements the official FIRST.org CVSS v3.1 specification so that every score
in the dataset is COMPUTED from a vector string, not hand-assigned. This makes
the scoring transparent, reproducible, and defensible in a dissertation:
anyone can take the vector, run the same formula, and get the same number.

Reference: https://www.first.org/cvss/v3.1/specification-document (Section 7.1)

A CVSS Base vector looks like:
    AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N

Metrics used for the Base score:
    AV  Attack Vector          N(etwork) / A(djacent) / L(ocal) / P(hysical)
    AC  Attack Complexity      L(ow) / H(igh)
    PR  Privileges Required    N(one) / L(ow) / H(igh)
    UI  User Interaction       N(one) / R(equired)
    S   Scope                  U(nchanged) / C(hanged)
    C   Confidentiality Impact H(igh) / L(ow) / N(one)
    I   Integrity Impact       H(igh) / L(ow) / N(one)
    A   Availability Impact    H(igh) / L(ow) / N(one)
"""

import math

# Numeric weights from the CVSS v3.1 spec ------------------------------------

ATTACK_VECTOR = {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.20}
ATTACK_COMPLEXITY = {"L": 0.77, "H": 0.44}
# Privileges Required depends on Scope (changed vs unchanged)
PRIVILEGES_REQUIRED = {
    "U": {"N": 0.85, "L": 0.62, "H": 0.27},  # Scope Unchanged
    "C": {"N": 0.85, "L": 0.68, "H": 0.50},  # Scope Changed
}
USER_INTERACTION = {"N": 0.85, "R": 0.62}
IMPACT = {"H": 0.56, "L": 0.22, "N": 0.00}


def _roundup(value):
    """CVSS v3.1 'Roundup' — round to 1 decimal, always up at the boundary."""
    int_input = round(value * 100000)
    if int_input % 10000 == 0:
        return int_input / 100000.0
    return (math.floor(int_input / 10000) + 1) / 10.0


def parse_vector(vector):
    """Turn 'AV:N/AC:L/...' into a dict {'AV':'N', 'AC':'L', ...}."""
    metrics = {}
    for part in vector.strip().split("/"):
        if ":" in part:
            key, val = part.split(":", 1)
            metrics[key.upper()] = val.upper()
    return metrics


def base_score(vector):
    """
    Compute the CVSS v3.1 Base Score (0.0-10.0) from a vector string.
    Returns a float rounded per the spec.
    """
    m = parse_vector(vector)
    scope = m.get("S", "U")

    # Impact Sub-Score (ISS)
    c = IMPACT[m["C"]]
    i = IMPACT[m["I"]]
    a = IMPACT[m["A"]]
    iss = 1 - ((1 - c) * (1 - i) * (1 - a))

    # Impact
    if scope == "U":
        impact = 6.42 * iss
    else:  # Scope Changed
        impact = 7.52 * (iss - 0.029) - 3.25 * ((iss - 0.02) ** 15)

    # Exploitability
    av = ATTACK_VECTOR[m["AV"]]
    ac = ATTACK_COMPLEXITY[m["AC"]]
    pr = PRIVILEGES_REQUIRED[scope][m["PR"]]
    ui = USER_INTERACTION[m["UI"]]
    exploitability = 8.22 * av * ac * pr * ui

    if impact <= 0:
        return 0.0

    if scope == "U":
        score = min(impact + exploitability, 10)
    else:
        score = min(1.08 * (impact + exploitability), 10)

    return _roundup(score)


def severity_band(score):
    """Map a numeric base score to the qualitative CVSS severity rating."""
    if score == 0.0:
        return "NONE"
    if score < 4.0:
        return "LOW"
    if score < 7.0:
        return "MEDIUM"
    if score < 9.0:
        return "HIGH"
    return "CRITICAL"


if __name__ == "__main__":
    # Quick self-test against known reference vectors from the CVSS spec.
    tests = [
        ("AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N", 7.5),   # public data exposure
        ("AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H", 10.0),  # worst case, scope changed
        ("AV:L/AC:H/PR:H/UI:R/S:U/C:L/I:N/A:N", 1.8),   # minor local issue
        ("AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:H", 8.8),   # authenticated RCE-ish
    ]
    print("CVSS v3.1 self-test:")
    all_ok = True
    for vec, expected in tests:
        got = base_score(vec)
        ok = abs(got - expected) < 0.05
        all_ok &= ok
        print(f"  {'OK ' if ok else 'FAIL'} {vec} -> {got} (expected {expected}) [{severity_band(got)}]")
    print("All passed!" if all_ok else "Some tests FAILED — check the formula.")
