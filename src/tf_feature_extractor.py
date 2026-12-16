#!/usr/bin/env python3
"""
tf_feature_extractor.py

Parses Terraform (.tf) files and extracts SECURITY-RELEVANT CONFIGURATION
FEATURES for each resource block.

WHY THIS EXISTS
  The first-generation dataset described *which check was evaluated*
  (check_id / check_name) rather than *what the configuration contained*.
  Models trained on it either leaked (the check name determines the label) or
  merely learned per-rule base rates.

  This module extracts features from the CONFIGURATION ITSELF — is the CIDR
  0.0.0.0/0, is encryption enabled, does the policy contain a wildcard action,
  what port range is opened — so a model can learn to predict misconfiguration
  from configuration, which is the actual research question.

NO EXTERNAL DEPENDENCIES
  Uses a small hand-written HCL block scanner (brace matching + regex) rather
  than python-hcl2, so it runs anywhere without extra installs. It is
  deliberately tolerant: malformed or exotic HCL degrades to fewer features
  rather than raising.

OUTPUT
  For each resource block found:
      {
        "file_path":  "/terraform/aws/s3.tf",   # relative to the repo root
        "resource":   "aws_s3_bucket.data",     # terraform address
        "resource_type": "aws_s3_bucket",
        "provider":   "aws",
        ... ~35 configuration features ...
      }

FEATURE DESIGN NOTES (for the methodology chapter)
  Features fall into three families:
    1. Structural   — size/shape of the block (attribute count, nesting depth).
    2. Explicit     — presence and value of named security attributes
                      (encryption, logging, versioning, public access flags).
    3. Pattern      — risky literals found anywhere in the block
                      (0.0.0.0/0, wildcard "*" in policy actions, hardcoded
                      credential patterns).
  None of them reference a Checkov check id or name, so the feature space is
  independent of the label source.
"""

import json
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Minimal HCL block scanner
# ---------------------------------------------------------------------------

# Matches:  resource "aws_s3_bucket" "my_bucket" {
_RESOURCE_HEADER = re.compile(
    r'resource\s+"([^"]+)"\s+"([^"]+)"\s*\{', re.MULTILINE
)


def _match_block(text, open_index):
    """
    Given the index of an opening '{', return the index just past its matching
    '}'. Skips braces inside strings, heredocs and comments. Returns -1 if
    unbalanced.
    """
    depth = 0
    i = open_index
    n = len(text)
    in_string = False
    string_char = ""
    in_line_comment = False
    in_block_comment = False
    heredoc_tag = None

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        # Terminate line comment / heredoc at newline
        if ch == "\n":
            in_line_comment = False
            if heredoc_tag is not None:
                # check whether the upcoming line closes the heredoc
                line_end = text.find("\n", i + 1)
                line = text[i + 1: line_end if line_end != -1 else n]
                if line.strip() == heredoc_tag:
                    heredoc_tag = None
                    i = (line_end if line_end != -1 else n)
                    continue
            i += 1
            continue

        if in_line_comment:
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue

        if heredoc_tag is not None:
            i += 1
            continue

        if in_string:
            if ch == "\\":
                i += 2
                continue
            if ch == string_char:
                in_string = False
            i += 1
            continue

        # Not in any special context
        if ch == "#" or (ch == "/" and nxt == "/"):
            in_line_comment = True
            i += 1
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch in ('"', "'"):
            in_string = True
            string_char = ch
            i += 1
            continue
        if ch == "<" and nxt == "<":
            m = re.match(r"<<-?\s*([A-Za-z_][A-Za-z0-9_]*)", text[i:])
            if m:
                heredoc_tag = m.group(1)
                i += m.end()
                continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1

    return -1


def iter_resource_blocks(text):
    """Yield (resource_type, resource_name, block_body_text) for each resource."""
    for m in _RESOURCE_HEADER.finditer(text):
        rtype, rname = m.group(1), m.group(2)
        brace_index = m.end() - 1
        end = _match_block(text, brace_index)
        if end == -1:
            continue
        body = text[brace_index + 1: end - 1]
        yield rtype, rname, body


# ---------------------------------------------------------------------------
# Lightweight attribute parsing within a block body
# ---------------------------------------------------------------------------

_ATTR = re.compile(
    r'^\s*([A-Za-z_][A-Za-z0-9_\-]*)\s*=\s*(.+?)\s*$', re.MULTILINE
)
_NESTED_BLOCK = re.compile(
    r'^\s*([A-Za-z_][A-Za-z0-9_\-]*)\s*(?:"[^"]*"\s*)*\{', re.MULTILINE
)


def parse_attributes(body):
    """Return {attribute_name: raw_value_string} for top-level-ish attributes."""
    attrs = {}
    for m in _ATTR.finditer(body):
        key, val = m.group(1), m.group(2)
        if key not in attrs:              # keep first occurrence
            attrs[key] = val.strip()
    return attrs


def _truthy(value):
    """Interpret an HCL scalar as a boolean where possible; None if unknown."""
    if value is None:
        return None
    v = value.strip().strip('"').lower()
    if v in ("true", "1", "yes", "enabled"):
        return True
    if v in ("false", "0", "no", "disabled"):
        return False
    return None


def _numbers_in(text):
    return [int(x) for x in re.findall(r'\b(\d{1,5})\b', text)]


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

_PROVIDER_PREFIX = {
    "aws_": "aws", "azurerm_": "azure", "azuread_": "azure", "azapi_": "azure",
    "google_": "gcp", "kubernetes_": "k8s", "helm_": "k8s", "docker_": "docker",
}

# Attribute-name keyword families
_ENCRYPT_KEYS = ("encrypt", "sse", "kms", "cmk", "server_side_encryption")
_LOG_KEYS = ("logging", "log_", "access_log", "audit", "cloudwatch", "flow_log",
             "enable_logging")
_VERSION_KEYS = ("versioning", "version_enabled", "mfa_delete")
_PUBLIC_KEYS = ("publicly_accessible", "public_access", "associate_public_ip_address",
                "public_ip", "public_network_access")
_MONITOR_KEYS = ("monitoring", "detailed_monitoring", "insights")
_BACKUP_KEYS = ("backup", "retention", "snapshot", "replication",
                "deletion_protection", "prevent_destroy")


def _has_key_matching(attrs, keywords):
    return any(any(k in name.lower() for k in keywords) for name in attrs)


def _value_for_keys(attrs, keywords):
    """Return the first attribute value whose name matches any keyword."""
    for name, value in attrs.items():
        if any(k in name.lower() for k in keywords):
            return value
    return None


def guess_provider(resource_type):
    for prefix, provider in _PROVIDER_PREFIX.items():
        if resource_type.startswith(prefix):
            return provider
    return "other"


def extract_features(resource_type, resource_name, body):
    """Build the feature dict for a single resource block."""
    attrs = parse_attributes(body)
    nested = _NESTED_BLOCK.findall(body)
    lower = body.lower()

    # --- structural -------------------------------------------------------
    f = {
        "resource_type": resource_type,
        "provider": guess_provider(resource_type),
        "num_attributes": len(attrs),
        "num_nested_blocks": len(nested),
        "block_chars": len(body),
        "num_lines": body.count("\n") + 1,
        "max_brace_depth": _max_depth(body),
    }

    # --- explicit security attributes ------------------------------------
    f["has_encryption_attr"] = int(_has_key_matching(attrs, _ENCRYPT_KEYS)
                                    or any(k in lower for k in _ENCRYPT_KEYS))
    enc_val = _truthy(_value_for_keys(attrs, _ENCRYPT_KEYS))
    f["encryption_enabled"] = 1 if enc_val is True else (0 if enc_val is False else -1)
    f["references_kms_key"] = int("kms" in lower)

    f["has_logging_attr"] = int(_has_key_matching(attrs, _LOG_KEYS)
                                 or any(k in lower for k in _LOG_KEYS))
    log_val = _truthy(_value_for_keys(attrs, _LOG_KEYS))
    f["logging_enabled"] = 1 if log_val is True else (0 if log_val is False else -1)

    f["has_versioning_attr"] = int(_has_key_matching(attrs, _VERSION_KEYS)
                                    or "versioning" in lower)
    ver_val = _truthy(_value_for_keys(attrs, _VERSION_KEYS))
    f["versioning_enabled"] = 1 if ver_val is True else (0 if ver_val is False else -1)

    pub_val = _truthy(_value_for_keys(attrs, _PUBLIC_KEYS))
    f["has_public_flag"] = int(_has_key_matching(attrs, _PUBLIC_KEYS))
    f["public_flag_true"] = 1 if pub_val is True else (0 if pub_val is False else -1)

    # ACL / canned access levels (S3, GCS): public-read, public-read-write,
    # authenticated-read, allUsers, allAuthenticatedUsers
    acl_raw = (attrs.get("acl") or "").strip('"').lower()
    f["has_acl_attr"] = int("acl" in attrs or "acl" in lower)
    f["acl_public"] = int(acl_raw.startswith("public-")
                           or "allusers" in lower
                           or "allauthenticatedusers" in lower)
    f["acl_authenticated_read"] = int(acl_raw == "authenticated-read")
    f["blocks_public_access"] = int(any(k in lower for k in
                                        ("block_public_acls", "block_public_policy",
                                         "ignore_public_acls", "restrict_public_buckets",
                                         "uniform_bucket_level_access")))

    f["has_monitoring_attr"] = int(_has_key_matching(attrs, _MONITOR_KEYS))
    f["has_backup_attr"] = int(_has_key_matching(attrs, _BACKUP_KEYS))

    # --- access control / network patterns --------------------------------
    f["has_open_cidr_v4"] = int("0.0.0.0/0" in body)
    f["has_open_cidr_v6"] = int("::/0" in body)
    f["num_cidr_blocks"] = len(re.findall(r'\d+\.\d+\.\d+\.\d+/\d+', body))
    f["has_ingress_block"] = int("ingress" in lower)
    f["num_ingress_blocks"] = len(re.findall(r'\bingress\b', lower))
    f["has_egress_block"] = int("egress" in lower)

    ports = _port_features(body)
    f.update(ports)

    # --- IAM / policy patterns -------------------------------------------
    f["has_policy_doc"] = int("policy" in lower or "statement" in lower)
    f["has_wildcard_action"] = int(bool(re.search(
        r'"(?:action|actions)"?\s*[:=]\s*\[?[^\]\n]*"\*"', body, re.IGNORECASE)))
    f["has_wildcard_resource"] = int(bool(re.search(
        r'"(?:resource|resources)"?\s*[:=]\s*\[?[^\]\n]*"\*"', body, re.IGNORECASE)))
    f["has_wildcard_principal"] = int(bool(re.search(
        r'"(?:principal|principals|aws)"?\s*[:=]\s*\[?[^\]\n]*"\*"', body, re.IGNORECASE)))
    f["num_wildcards"] = body.count('"*"')
    f["has_admin_policy_ref"] = int("administratoraccess" in lower
                                     or "iamfullaccess" in lower
                                     or '"*:*"' in lower)
    f["has_effect_allow"] = int("allow" in lower)

    # --- secrets / credentials -------------------------------------------
    f["has_credential_literal"] = int(bool(re.search(
        r'(access_key|secret_key|password|secret|token)\s*=\s*"[^"$\{\}]{8,}"',
        body, re.IGNORECASE)))
    f["references_variable"] = int("var." in body)
    f["references_data_source"] = int("data." in body)

    # --- transport / identity --------------------------------------------
    f["enforces_https_tls"] = int(any(k in lower for k in
                                       ("https", "tls", "ssl", "secure_transfer",
                                        "min_tls", "https_only")))
    f["requires_imdsv2"] = int('"required"' in lower and "http_tokens" in lower)
    f["has_mfa_attr"] = int("mfa" in lower)

    # --- hygiene -----------------------------------------------------------
    f["has_tags"] = int("tags" in lower)
    f["num_tag_pairs"] = len(re.findall(r'^\s*[A-Za-z_][\w\-]*\s*=\s*"',
                                         _tags_body(body), re.MULTILINE))
    f["has_description"] = int("description" in lower)
    f["uses_count_or_foreach"] = int("count" in attrs or "for_each" in attrs)

    return f


def _max_depth(body):
    depth = max_d = 0
    for ch in body:
        if ch == "{":
            depth += 1
            max_d = max(max_d, depth)
        elif ch == "}":
            depth = max(0, depth - 1)
    return max_d


def _tags_body(body):
    m = re.search(r'tags\s*=\s*\{', body)
    if not m:
        return ""
    end = _match_block(body, m.end() - 1)
    return body[m.end(): end - 1] if end != -1 else ""


def _port_features(body):
    """Extract port-range signals from ingress/egress style blocks."""
    from_ports = [int(x) for x in re.findall(r'from_port\s*=\s*"?(-?\d+)"?', body)]
    to_ports = [int(x) for x in re.findall(r'to_port\s*=\s*"?(-?\d+)"?', body)]
    ports = [int(x) for x in re.findall(r'\bport\s*=\s*"?(-?\d+)"?', body)]
    all_ports = from_ports + to_ports + ports

    out = {
        "num_port_decls": len(all_ports),
        "min_port": min(all_ports) if all_ports else -1,
        "max_port": max(all_ports) if all_ports else -1,
        "has_all_ports": int(any(p == -1 or p == 0 for p in from_ports)
                              and any(p in (-1, 0, 65535) for p in to_ports)),
        "port_range_width": (max(to_ports) - min(from_ports))
                             if (from_ports and to_ports) else -1,
    }
    sensitive = {22: "ssh", 3389: "rdp", 3306: "mysql", 5432: "postgres",
                 1433: "mssql", 27017: "mongo", 6379: "redis", 23: "telnet",
                 21: "ftp", 80: "http"}
    exposed = {v: 0 for v in sensitive.values()}
    for p in all_ports:
        if p in sensitive:
            exposed[sensitive[p]] = 1
    out.update({f"exposes_{name}": val for name, val in exposed.items()})
    out["num_sensitive_ports"] = sum(exposed.values())
    return out


# ---------------------------------------------------------------------------
# File / repo level helpers
# ---------------------------------------------------------------------------

def extract_from_file(tf_path, repo_root):
    """Yield feature dicts for every resource in one .tf file."""
    try:
        text = Path(tf_path).read_text(errors="ignore")
    except OSError:
        return

    try:
        rel = "/" + str(Path(tf_path).relative_to(repo_root)).replace("\\", "/")
    except ValueError:
        rel = str(tf_path)

    for rtype, rname, body in iter_resource_blocks(text):
        feats = extract_features(rtype, rname, body)
        feats["file_path"] = rel
        feats["resource"] = f"{rtype}.{rname}"
        yield feats


def extract_from_repo(repo_root):
    """Yield feature dicts for every resource in every .tf file under repo_root."""
    repo_root = Path(repo_root)
    for tf_path in repo_root.rglob("*.tf"):
        if any(part in (".terraform", ".git") for part in tf_path.parts):
            continue
        yield from extract_from_file(tf_path, repo_root)


FEATURE_COLUMNS = None  # populated on first use by build_feature_dataset


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    target = Path(sys.argv[1])
    rows = list(extract_from_repo(target) if target.is_dir()
                else extract_from_file(target, target.parent))
    print(f"extracted {len(rows)} resources")
    for r in rows[:3]:
        print(json.dumps(r, indent=2, sort_keys=True))
