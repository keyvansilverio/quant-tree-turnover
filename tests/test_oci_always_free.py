"""Static Terraform policy tests ensuring 100% Oracle Cloud Always Free compliance."""

from __future__ import annotations

import re
from pathlib import Path

INFRA_TERRAFORM_DIR = Path("/Users/keyvan-mac-mini-m4/quant-tree-turnover-infra/terraform")


def _read_all_tf() -> str:
    tf_files = sorted(INFRA_TERRAFORM_DIR.glob("*.tf"))
    assert tf_files, f"No .tf files found in {INFRA_TERRAFORM_DIR}"
    return "\n".join(f.read_text(encoding="utf-8") for f in tf_files)


def _strip_hcl_comments(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def test_no_paid_nat_gateway_and_always_free_shapes() -> None:
    """Ensure NO oci_core_nat_gateway exists and Always Free compute bounds are enforced."""
    tf = _read_all_tf()
    tf_no_comments = _strip_hcl_comments(tf)
    assert not re.search(r'\bresource\s+"oci_core_nat_gateway"', tf_no_comments)
    assert "oci_core_nat_gateway" not in tf_no_comments
    assert "VM.Standard.A1.Flex" in tf
    assert "VM.Standard.E2.1.Micro" in tf

    variables_tf = (INFRA_TERRAFORM_DIR / "variables.tf").read_text(encoding="utf-8")
    assert re.search(r"a1_ocpus.*<=\s*4|<=\s*4", variables_tf, re.DOTALL)
    assert re.search(r"a1_memory_gb.*<=\s*24|<=\s*24", variables_tf, re.DOTALL)
    assert re.search(r"boot_volume_size_gb.*50.*100", variables_tf, re.DOTALL)
    assert re.search(r"lb_max_bandwidth_mbps.*<=\s*10|<=\s*10", variables_tf, re.DOTALL)


def test_oci_security_hardening_attributes() -> None:
    """Ensure private bucket, encrypted transit, IMDSv2-only, and non-0/0 SSH default."""
    tf = _read_all_tf()
    assert re.search(r'access_type\s*=\s*"NoPublicAccess"', tf)
    assert re.search(r"is_pv_encryption_in_transit_enabled\s*=\s*true", tf)
    assert re.search(r"are_legacy_imds_endpoints_disabled\s*=\s*true", tf)

    variables_tf = (INFRA_TERRAFORM_DIR / "variables.tf").read_text(encoding="utf-8")
    ssh_block = re.search(
        r'variable\s+"ssh_allowed_cidr"\s*\{(.*?)\n\}', variables_tf, re.DOTALL
    )
    assert ssh_block is not None
    default_match = re.search(r'default\s*=\s*"([^"]+)"', ssh_block.group(1))
    assert default_match is not None
    assert default_match.group(1) not in {"0.0.0.0/0", "::/0"}
