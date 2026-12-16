#!/usr/bin/env python3
"""
check_severity_map.py

Maps Checkov check_ids to a CVSS v3.1 Base vector, from which severity and a
numeric score are COMPUTED (see cvss.py). This solves the "severity is UNKNOWN"
problem in the raw Checkov output.

TWO LAYERS:

  1. CURATED_MAP — an explicit, reviewed vector for common, well-understood
     checks. These are the ones you should be most confident citing.

  2. keyword_fallback() — for any check_id NOT in the curated map, it infers a
     reasonable vector from words in the check NAME (e.g. "public" + "encryption"
     -> data-exposure profile). This keeps the whole dataset labelled instead of
     leaving a long tail of UNKNOWNs, but it is a HEURISTIC.

IMPORTANT (for your dissertation write-up):
  The vectors below are reasoned, defensible defaults — NOT official vendor
  scores. CVSS was designed for CVEs, not configuration issues, so there is no
  canonical CVSS for "public S3 bucket." You should:
    - state this assumption explicitly in your methodology,
    - keep the 'severity_source' column (curated vs heuristic) so you can report
      what fraction of labels are high-confidence, and
    - ideally have a second person sanity-check the curated vectors.

Extend CURATED_MAP freely — the more checks you map explicitly, the fewer rows
fall back to the heuristic.
"""

# check_id -> CVSS v3.1 base vector -------------------------------------------
# Grouped by theme for readability. Vectors reflect the typical worst-case
# exposure of that misconfiguration type.

CURATED_MAP = {
    # --- Public exposure / data confidentiality (network-reachable, high conf) ---
    "CKV_AWS_20":  "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",  # S3 public read
    "CKV_AWS_53":  "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",  # S3 block public ACLs
    "CKV_AWS_54":  "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",  # S3 block public policy
    "CKV_AWS_18":  "AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:N/A:N",  # S3 access logging (low)
    "CKV_AZURE_3": "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",  # storage secure transfer
    "CKV_GCP_29":  "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",  # GCS uniform bucket access

    # --- Open network ingress (0.0.0.0/0) — integrity + confidentiality ---
    "CKV_AWS_23":  "AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:L/A:N",  # SG rule description / open
    "CKV_AWS_24":  "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N",  # SG ingress 22 from 0.0.0.0/0
    "CKV_AWS_25":  "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N",  # SG ingress 3389 from 0.0.0.0/0
    "CKV_AZURE_10":"AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N",  # NSG SSH from internet
    "CKV_AZURE_9": "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N",  # NSG RDP from internet

    # --- Encryption at rest (local exposure profile) ---
    "CKV_AWS_19":  "AV:L/AC:L/PR:L/UI:N/S:U/C:H/I:N/A:N",  # S3 SSE
    "CKV_AWS_21":  "AV:L/AC:L/PR:L/UI:N/S:U/C:L/I:N/A:N",  # S3 versioning
    "CKV_AWS_16":  "AV:L/AC:L/PR:L/UI:N/S:U/C:H/I:N/A:N",  # RDS encryption
    "CKV_AZURE_4": "AV:L/AC:L/PR:L/UI:N/S:U/C:H/I:N/A:N",  # storage encryption
    "CKV_GCP_6":   "AV:L/AC:L/PR:L/UI:N/S:U/C:H/I:N/A:N",  # SQL require SSL

    # --- IAM / privilege (integrity-focused, needs some access) ---
    "CKV_AWS_1":   "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:N",  # IAM wildcard policy
    "CKV_AWS_40":  "AV:N/AC:L/PR:L/UI:N/S:U/C:L/I:H/A:N",  # IAM policy on user
    "CKV_AWS_61":  "AV:N/AC:L/PR:L/UI:N/S:C/C:L/I:H/A:N",  # IAM role trust policy

    # --- Logging / monitoring (low: weakens detection, no direct breach) ---
    "CKV_AWS_67":  "AV:N/AC:H/PR:L/UI:N/S:U/C:L/I:N/A:N",  # CloudTrail log validation
    "CKV_AZURE_37":"AV:N/AC:H/PR:L/UI:N/S:U/C:L/I:N/A:N",  # log retention

    # --- Terraform hygiene meta-checks (not a cloud risk — very low) ---
    "CKV_TF_1":    "AV:L/AC:H/PR:H/UI:R/S:U/C:L/I:L/A:N",  # module commit hash
    "CKV_TF_2":    "AV:L/AC:H/PR:H/UI:R/S:U/C:L/I:L/A:N",  # module version

    # =====================================================================
    # EXPANDED SET — vectors assigned from each check's actual description
    # (pulled from the dataset's own check_name field). Grouped by risk
    # archetype so the reasoning is auditable.
    # =====================================================================

    # --- Full administrative privilege (worst case: total account takeover) ---
    # Attacker with any foothold escalates to full control; scope changes.
    "CKV_AWS_274": "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:H",  # AdministratorAccess policy
    "CKV2_AWS_56": "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:H",  # IAMFullAccess policy
    "CKV2_AWS_40": "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:H",  # full IAM privileges
    "CKV_AWS_62":  "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:H",  # full "*-*" admin

    # --- IAM privilege escalation (foothold -> higher privilege) ---
    "CKV_AWS_110": "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:N",  # privilege escalation
    "CKV_AWS_286": "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:N",  # privilege escalation (dup rule)
    "CKV_AWS_109": "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:N",  # permissions mgmt / resource exposure
    "CKV_AWS_289": "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:N",  # permissions mgmt (dup rule)

    # --- IAM wildcard / unconstrained action or resource ---
    "CKV_AWS_49":  "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:N",  # "*" as statement actions
    "CKV_AWS_63":  "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:N",  # "*" as statement actions
    "CKV_AWS_356": "AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:N",  # "*" resource, restrictable actions
    "CKV_AWS_355": "AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:N",  # "*" resource (dup rule)
    "CKV_AWS_111": "AV:N/AC:L/PR:L/UI:N/S:U/C:N/I:H/A:N",  # write access w/o constraints
    "CKV_AWS_290": "AV:N/AC:L/PR:L/UI:N/S:U/C:N/I:H/A:N",  # write access (dup rule)

    # --- Credential exposure / data exfiltration via IAM policy ---
    "CKV_AWS_107": "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:N/A:N",  # credentials exposure
    "CKV_AWS_287": "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:N/A:N",  # credentials exposure (dup)
    "CKV_AWS_108": "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:N/A:N",  # data exfiltration
    "CKV_AWS_288": "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:N/A:N",  # data exfiltration (dup)

    # --- Cross-account / any-principal trust (no prior access needed) ---
    "CKV_AWS_283": "AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:N",  # ALL/any AWS principal on resource
    "CKV_AWS_60":  "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N",  # role assumable by broad principals

    # --- Hard-coded secrets in IaC (direct credential compromise) ---
    "CKV_AWS_41":  "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N",  # hardcoded access key in provider
    "CKV_AWS_46":  "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N",  # hardcoded secrets in EC2 user data

    # --- Federated auth misconfiguration (OIDC claim validation) ---
    "CKV_AWS_358": "AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:N",  # GH Actions OIDC unsafe claims
    "CKV_AWS_393": "AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:N",  # GH Actions OIDC unsafe claims (role)

    # --- Unrestricted network ingress from the internet ---
    "CKV_AWS_277": "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",  # ingress 0.0.0.0/0 ALL ports (-1)
    "CKV_AWS_260": "AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:L/A:N",  # ingress 0.0.0.0/0 to port 80
    "CKV_AZURE_160":"AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:L/A:N", # HTTP :80 from internet
    "CKV_AZURE_77": "AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:L/A:N", # UDP services from internet

    # --- Network exposure (lower impact than full open ingress) ---
    "CKV_AWS_382": "AV:N/AC:H/PR:L/UI:N/S:U/C:L/I:N/A:N",  # egress 0.0.0.0/0 all ports
    "CKV_AWS_130": "AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:N/A:N",  # subnet auto-assigns public IP
    "CKV_AWS_88":  "AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:N/A:N",  # EC2 has public IP
    "CKV2_AWS_44": "AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:L/A:N",  # overly permissive peering routes

    # --- Instance metadata service (SSRF -> credential theft) ---
    "CKV_AWS_79":  "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",  # IMDSv1 enabled

    # --- Supply-chain / image confusion ---
    "CKV_AWS_386": "AV:N/AC:H/PR:N/UI:N/S:U/C:H/I:H/A:N",  # WhoAMI image name confusion

    # --- GCP IAM over-privilege ---
    "CKV_GCP_117": "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:N",  # basic roles at project level
    "CKV_GCP_42":  "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:N",  # service account admin privileges
    "CKV_GCP_49":  "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:N",  # SA impersonation / management
    "CKV_GCP_41":  "AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:N",  # SA User / Token Creator at project
    "CKV_GCP_46":  "AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:L/A:N",  # default service account in use

    # --- Access-model hygiene (medium: weakens identity boundaries) ---
    "CKV2_AWS_22": "AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:L/A:N",  # IAM user has console access
    "CKV_AWS_273": "AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:L/A:N",  # SSO not used (static IAM users)
    "CKV2_AWS_41": "AV:L/AC:L/PR:L/UI:N/S:U/C:L/I:L/A:N",  # no IAM role attached to EC2

    # --- Encryption at rest ---
    "CKV_AWS_8":   "AV:L/AC:L/PR:L/UI:N/S:U/C:H/I:N/A:N",  # EBS / launch config encryption

    # --- Availability / resilience (no confidentiality impact) ---
    "CKV_AWS_93":  "AV:N/AC:H/PR:H/UI:N/S:U/C:N/I:N/A:H",  # S3 policy locks out all but root
    "CKV_AWS_144": "AV:L/AC:H/PR:L/UI:N/S:U/C:N/I:N/A:L",  # S3 cross-region replication off

    # --- Monitoring / observability (weakens detection only) ---
    "CKV_AWS_126": "AV:N/AC:H/PR:L/UI:N/S:U/C:L/I:N/A:N",  # EC2 detailed monitoring off

    # --- Configuration hygiene (minimal direct security impact) ---
    "CKV2_AWS_5":  "AV:L/AC:H/PR:H/UI:N/S:U/C:L/I:N/A:N",  # SG not attached to a resource
    "CKV2_AWS_35": "AV:L/AC:H/PR:H/UI:N/S:U/C:L/I:N/A:N",  # NAT gateway for default route
    "CKV_K8S_21":  "AV:L/AC:H/PR:L/UI:N/S:U/C:L/I:L/A:N",  # default namespace used
    "CKV_AWS_135": "AV:L/AC:H/PR:H/UI:R/S:U/C:N/I:N/A:L",  # EC2 not EBS-optimized (perf, not sec)
}


# Keyword-based fallback profiles --------------------------------------------
# Each profile is a CVSS vector applied when a keyword is found in the check
# name. Checked in priority order (first match wins).

_KEYWORD_PROFILES = [
    (("public", "publicly", "anonymous", "0.0.0.0", "internet"),
     "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N"),          # public exposure -> HIGH
    (("wildcard", "admin", "privilege", "*:*", "full access"),
     "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:N"),          # over-privilege -> HIGH
    (("encrypt", "encryption", "kms", "tls", "ssl", "https", "secure transfer"),
     "AV:L/AC:L/PR:L/UI:N/S:U/C:H/I:N/A:N"),          # missing encryption -> MEDIUM/HIGH
    (("password", "secret", "credential", "key"),
     "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N"),          # exposed secret -> HIGH
    (("log", "logging", "monitor", "audit", "trail"),
     "AV:N/AC:H/PR:L/UI:N/S:U/C:L/I:N/A:N"),          # weak logging -> LOW
    (("version", "backup", "retention", "snapshot"),
     "AV:L/AC:L/PR:L/UI:N/S:U/C:L/I:N/A:N"),          # resilience -> LOW
    (("mfa", "authentication", "auth"),
     "AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:L/A:N"),          # weak auth -> MEDIUM
]

# Default when nothing matches at all: a conservative LOW/MEDIUM.
_DEFAULT_VECTOR = "AV:L/AC:L/PR:L/UI:N/S:U/C:L/I:L/A:N"


def keyword_fallback(check_name):
    """Infer a CVSS vector from words in the check name. Returns (vector, matched)."""
    name = (check_name or "").lower()
    for keywords, vector in _KEYWORD_PROFILES:
        if any(kw in name for kw in keywords):
            return vector, True
    return _DEFAULT_VECTOR, False


def lookup_vector(check_id, check_name):
    """
    Return (cvss_vector, source) for a check.
    source is one of: 'curated', 'heuristic', 'default'.
    """
    if check_id in CURATED_MAP:
        return CURATED_MAP[check_id], "curated"
    vector, matched = keyword_fallback(check_name)
    return vector, ("heuristic" if matched else "default")


if __name__ == "__main__":
    from cvss import base_score, severity_band
    samples = [
        ("CKV_AWS_20", "Ensure S3 bucket is not public"),
        ("CKV_AZURE_50", "Ensure Virtual Machine Extensions are not Installed"),
        ("CKV_TF_1", "Ensure Terraform module sources use a commit hash"),
        ("CKV_UNKNOWN_999", "Ensure database encryption is enabled"),
        ("CKV_MYSTERY", "Some check with no obvious keywords here"),
    ]
    print(f"{'check_id':<20} {'source':<10} {'vector':<40} {'score':<6} band")
    print("-" * 90)
    for cid, name in samples:
        vec, src = lookup_vector(cid, name)
        score = base_score(vec)
        print(f"{cid:<20} {src:<10} {vec:<40} {score:<6} {severity_band(score)}")
