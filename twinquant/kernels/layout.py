"""Storage ABI shared by integer kernels and deployment manifests."""

LAYOUT_VERSION = "sm90_signed_gs32_v1"
LAYOUT_VERSIONS = {32: LAYOUT_VERSION, 64: "sm90_signed_gs64_v1"}


def validate_group_size(group_size):
    if type(group_size) is not int or group_size not in LAYOUT_VERSIONS:
        raise ValueError("group_size must be 32 or 64")
    return group_size
