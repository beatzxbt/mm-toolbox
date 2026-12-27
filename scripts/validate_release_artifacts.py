"""Validate downloaded release artifacts against the selected release version."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from email.parser import BytesParser
import fnmatch
from pathlib import Path, PurePosixPath
import tarfile
import zipfile

DEFAULT_MATRIX_PYTHON_TAGS: tuple[str, ...] = ("cp312", "cp313", "cp314", "cp315")
DEFAULT_MATRIX_PLATFORM_PATTERNS: tuple[str, ...] = (
    "manylinux*x86_64",
    "manylinux*aarch64",
    "macosx_*arm64",
)
DEFAULT_MATRIX_TARGETS: tuple[tuple[str, str], ...] = tuple(
    (py_tag, plat_pattern)
    for py_tag in DEFAULT_MATRIX_PYTHON_TAGS
    for plat_pattern in DEFAULT_MATRIX_PLATFORM_PATTERNS
)


def check_metadata(metadata: bytes, artifact: Path, expected_version: str) -> None:
    """Require an artifact to contain the expected project name and version."""
    parsed = BytesParser().parsebytes(metadata)
    name = parsed.get("Name", "").replace("_", "-").lower()
    version = parsed.get("Version", "")
    if name != "mm-toolbox" or version != expected_version:
        raise SystemExit(
            f"{artifact.name} has distribution metadata {name} {version}; "
            f"expected mm-toolbox {expected_version}."
        )


def validate_wheel(wheel: Path, expected_version: str) -> None:
    """Validate wheel metadata, typing marker, and compiled native extensions."""
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        metadata_paths = [
            name for name in names if name.endswith(".dist-info/METADATA")
        ]
        if len(metadata_paths) != 1:
            raise SystemExit(f"{wheel.name} must contain one dist-info/METADATA file.")
        check_metadata(archive.read(metadata_paths[0]), wheel, expected_version)
        if "mm_toolbox/py.typed" not in names:
            raise SystemExit(f"{wheel.name} is missing mm_toolbox/py.typed.")
        if not any(
            name.startswith("mm_toolbox/") and name.endswith((".so", ".pyd"))
            for name in names
        ):
            raise SystemExit(
                f"{wheel.name} does not contain any compiled native extension."
            )


def _parse_wheel_tags(wheel: Path) -> tuple[list[str], list[str], list[str]]:
    """Extract (python_tags, abi_tags, platform_tags) from a PEP 427 wheel name."""
    if not wheel.name.endswith(".whl"):
        raise SystemExit(f"{wheel.name} is not a valid wheel filename.")
    stem = wheel.name[: -len(".whl")]
    parts = stem.split("-")
    if len(parts) not in (5, 6):
        raise SystemExit(f"{wheel.name} is not a valid wheel filename.")
    py_tag, abi_tag, plat_tag = parts[-3], parts[-2], parts[-1]
    return py_tag.split("."), abi_tag.split("."), plat_tag.split(".")


def _parse_expected_targets(raw: str) -> list[tuple[str, str]]:
    """Parse comma-separated '<py_tag>:<platform_glob>' target specifications."""
    targets: list[tuple[str, str]] = []
    for token in (part.strip() for part in raw.split(",")):
        if not token:
            continue
        if ":" not in token:
            raise SystemExit(
                f"Invalid --expected-targets entry {token!r}; expected '<py_tag>:<platform_glob>'."
            )
        py_tag, plat_pattern = (piece.strip() for piece in token.split(":", 1))
        if not py_tag or not plat_pattern:
            raise SystemExit(
                f"Invalid --expected-targets entry {token!r}; expected '<py_tag>:<platform_glob>'."
            )
        targets.append((py_tag, plat_pattern))
    if not targets:
        raise SystemExit("--expected-targets must specify at least one target.")
    return targets


def validate_wheel_matrix(
    wheels: Sequence[Path],
    expected_targets: Sequence[tuple[str, str]] = DEFAULT_MATRIX_TARGETS,
) -> None:
    """Require wheels covering every expected Python tag and platform pattern."""
    parsed_wheels = [_parse_wheel_tags(wheel) for wheel in wheels]
    missing = [
        f"{py_tag}-{plat_pattern}"
        for py_tag, plat_pattern in expected_targets
        if not any(
            py_tag in py_tags
            and py_tag in abi_tags
            and any(fnmatch.fnmatchcase(plat, plat_pattern) for plat in plat_tags)
            for py_tags, abi_tags, plat_tags in parsed_wheels
        )
    ]
    if missing:
        raise SystemExit(
            "Missing expected release wheel targets: " + ", ".join(missing)
        )


def validate_sdist(sdist: Path, expected_version: str) -> None:
    """Validate the canonical root PKG-INFO, ignoring egg-info copies."""
    with tarfile.open(sdist, "r:gz") as archive:
        metadata_members = [
            member
            for member in archive.getmembers()
            if member.isfile()
            and PurePosixPath(member.name).name == "PKG-INFO"
            and len(PurePosixPath(member.name).parts) == 2
        ]
        if len(metadata_members) != 1:
            raise SystemExit(
                f"{sdist.name} must contain one root PKG-INFO file; "
                f"found {len(metadata_members)}."
            )
        metadata_file = archive.extractfile(metadata_members[0])
        if metadata_file is None:
            raise SystemExit(f"Could not read PKG-INFO from {sdist.name}.")
        check_metadata(metadata_file.read(), sdist, expected_version)


def main(argv: Sequence[str] | None = None) -> None:
    """Check that each downloaded wheel and source distribution matches a tag."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        required=True,
        help="Expected project version without the v prefix",
    )
    parser.add_argument("--dist-dir", type=Path, default=Path("dist"))
    parser.add_argument(
        "--require-matrix",
        action="store_true",
        help=(
            "Require wheels for every default release matrix target "
            "(cp312-cp315 x manylinux x86_64/aarch64 + macOS arm64)"
        ),
    )
    parser.add_argument(
        "--expected-targets",
        default=None,
        help=(
            "Comma-separated '<py_tag>:<platform_glob>' targets to require "
            "(e.g. 'cp312:manylinux*x86_64,cp312:macosx_*arm64')"
        ),
    )
    args = parser.parse_args(argv)

    expected_version = args.version
    if not expected_version or expected_version.startswith("v"):
        parser.error(
            "--version must be a non-empty project version without a leading v"
        )

    wheels = sorted(args.dist_dir.glob("*.whl"))
    sdists = sorted(args.dist_dir.glob("*.tar.gz"))
    if not wheels or not sdists:
        raise SystemExit("Expected at least one wheel and one source distribution.")

    for wheel in wheels:
        validate_wheel(wheel, expected_version)
    for sdist in sdists:
        validate_sdist(sdist, expected_version)

    if args.expected_targets is not None:
        validate_wheel_matrix(wheels, _parse_expected_targets(args.expected_targets))
    elif args.require_matrix:
        validate_wheel_matrix(wheels)

    print(
        f"Validated {len(wheels)} wheel(s) and {len(sdists)} sdist(s) "
        f"for {expected_version}."
    )


if __name__ == "__main__":
    main()
