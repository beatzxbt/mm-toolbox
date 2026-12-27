"""Exercise metadata, wheel content, and matrix gates used by release jobs."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import tarfile
import zipfile

import pytest

from scripts.validate_release_artifacts import (
    DEFAULT_MATRIX_PYTHON_TAGS,
    main,
    validate_sdist,
    validate_wheel,
    validate_wheel_matrix,
)


def _metadata(version: str = "1.0.0", name: str = "mm-toolbox") -> bytes:
    return f"Name: {name}\nVersion: {version}\n".encode()


def _sdist(path: Path, members: list[tuple[str, bytes]]) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for name, payload in members:
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, BytesIO(payload))


def _wheel(
    path: Path,
    *,
    metadata: bytes | None = None,
    version: str = "1.0.0",
    name: str = "mm-toolbox",
    include_py_typed: bool = True,
    native_extension: str | None = "mm_toolbox/time/time.cpython-314-darwin.so",
) -> None:
    payload = metadata if metadata is not None else _metadata(version, name)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"mm_toolbox-{version}.dist-info/METADATA", payload)
        if include_py_typed:
            archive.writestr("mm_toolbox/py.typed", b"")
        if native_extension is not None:
            archive.writestr(native_extension, b"\x7fELF")


def _full_matrix_wheel_names(version: str = "1.0.0") -> list[str]:
    platforms = (
        "manylinux_2_17_x86_64.manylinux2014_x86_64",
        "manylinux_2_17_aarch64.manylinux2014_aarch64",
        "macosx_11_0_arm64",
    )
    return [
        f"mm_toolbox-{version}-{py_tag}-{py_tag}-{platform}.whl"
        for py_tag in DEFAULT_MATRIX_PYTHON_TAGS
        for platform in platforms
    ]


def test_sdist_uses_root_metadata_and_allows_setuptools_copy(tmp_path: Path) -> None:
    path = tmp_path / "mm_toolbox-1.0.0.tar.gz"
    _sdist(
        path,
        [
            ("mm_toolbox-1.0.0/PKG-INFO", _metadata()),
            ("mm_toolbox-1.0.0/src/mm_toolbox.egg-info/PKG-INFO", _metadata()),
        ],
    )
    validate_sdist(path, "1.0.0")


@pytest.mark.parametrize("count", [0, 2])
def test_sdist_requires_exactly_one_root_metadata(tmp_path: Path, count: int) -> None:
    path = tmp_path / "package.tar.gz"
    _sdist(path, [(f"root{index}/PKG-INFO", _metadata()) for index in range(count)])
    with pytest.raises(SystemExit, match="one root PKG-INFO"):
        validate_sdist(path, "1.0.0")


@pytest.mark.parametrize("kind", ["sdist", "wheel"])
@pytest.mark.parametrize("metadata", [_metadata("0.9.9"), _metadata(name="other")])
def test_artifacts_reject_wrong_project_or_version(
    tmp_path: Path, kind: str, metadata: bytes
) -> None:
    if kind == "sdist":
        path = tmp_path / "package.tar.gz"
        _sdist(path, [("root/PKG-INFO", metadata)])
        validate = validate_sdist
    else:
        path = tmp_path / "package.whl"
        _wheel(path, metadata=metadata)
        validate = validate_wheel
    with pytest.raises(SystemExit, match="expected mm-toolbox 1.0.0"):
        validate(path, "1.0.0")


def test_wheel_accepts_normalized_project_name(tmp_path: Path) -> None:
    path = tmp_path / "package.whl"
    _wheel(path, name="mm_toolbox")
    validate_wheel(path, "1.0.0")


@pytest.mark.parametrize("count", [0, 2])
def test_wheel_requires_exactly_one_metadata(tmp_path: Path, count: int) -> None:
    path = tmp_path / "package.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for index in range(count):
            archive.writestr(f"project{index}.dist-info/METADATA", _metadata())
        archive.writestr("mm_toolbox/py.typed", b"")
        archive.writestr("mm_toolbox/time/time.so", b"\x7fELF")
    with pytest.raises(SystemExit, match="one dist-info/METADATA"):
        validate_wheel(path, "1.0.0")


def test_wheel_requires_py_typed(tmp_path: Path) -> None:
    path = tmp_path / "package.whl"
    _wheel(path, include_py_typed=False)
    with pytest.raises(SystemExit, match=r"missing mm_toolbox/py\.typed"):
        validate_wheel(path, "1.0.0")


def test_wheel_requires_compiled_native_extension(tmp_path: Path) -> None:
    path = tmp_path / "package.whl"
    _wheel(path, native_extension=None)
    with pytest.raises(SystemExit, match="compiled native extension"):
        validate_wheel(path, "1.0.0")


def test_wheel_matrix_passes_for_complete_release_set(tmp_path: Path) -> None:
    wheels = [tmp_path / name for name in _full_matrix_wheel_names()]
    validate_wheel_matrix(wheels)


def test_wheel_matrix_fails_when_python_tag_is_missing(tmp_path: Path) -> None:
    wheels = [
        tmp_path / name for name in _full_matrix_wheel_names() if "-cp315-" not in name
    ]
    with pytest.raises(SystemExit, match="cp315-manylinux\\*x86_64"):
        validate_wheel_matrix(wheels)


def test_wheel_matrix_fails_when_platform_arch_is_missing(tmp_path: Path) -> None:
    wheels = [
        tmp_path / name for name in _full_matrix_wheel_names() if "aarch64" not in name
    ]
    with pytest.raises(SystemExit, match="cp312-manylinux\\*aarch64"):
        validate_wheel_matrix(wheels)


def test_cli_require_matrix_validates_full_dist_dir(tmp_path: Path) -> None:
    for wheel_name in _full_matrix_wheel_names("1.0.0"):
        _wheel(tmp_path / wheel_name, version="1.0.0")
    _sdist(
        tmp_path / "mm_toolbox-1.0.0.tar.gz",
        [("mm_toolbox-1.0.0/PKG-INFO", _metadata("1.0.0"))],
    )
    main(["--version", "1.0.0", "--dist-dir", str(tmp_path), "--require-matrix"])


def test_cli_expected_targets_rejects_missing_target(tmp_path: Path) -> None:
    _wheel(
        tmp_path / "mm_toolbox-1.0.0-cp312-cp312-macosx_11_0_arm64.whl",
        version="1.0.0",
    )
    _sdist(
        tmp_path / "mm_toolbox-1.0.0.tar.gz",
        [("mm_toolbox-1.0.0/PKG-INFO", _metadata("1.0.0"))],
    )
    with pytest.raises(SystemExit, match="cp312-manylinux\\*x86_64"):
        main(
            [
                "--version",
                "1.0.0",
                "--dist-dir",
                str(tmp_path),
                "--expected-targets",
                "cp312:macosx_*arm64,cp312:manylinux*x86_64",
            ]
        )
