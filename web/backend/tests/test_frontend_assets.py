"""The frontend's images: shipped in the image, registered, and pointing at real files.

Next's `standalone` output leaves `public/` out on purpose, so a Dockerfile
that copies only the standalone bundle and `.next/static` builds and starts
fine and then answers 404 for every image. Nothing at runtime notices; the
page simply shows empty boxes. These checks read the Dockerfile and the image
registries instead:

- the runtime stage copies `public/` next to server.js, and copies nothing
  else beyond the two standalone folders;
- `public/` holds images only, so that COPY cannot carry a source file, a test
  or a secret into the image;
- every image docs/brand/manifest.json names exists, every `/images/...` path
  the frontend source names exists, and every size lib/images.ts declares is
  the file's real size (a wrong size reserves a wrong box and the page jumps).
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path
from typing import Final

import pytest

REPOSITORY: Final = Path(__file__).resolve().parents[3]
FRONTEND: Final = REPOSITORY / "web" / "frontend"
PUBLIC: Final = FRONTEND / "public"
PUBLIC_IMAGES: Final = PUBLIC / "images"
DOCKERFILE: Final = FRONTEND / "Dockerfile"
MANIFEST: Final = REPOSITORY / "docs" / "brand" / "manifest.json"
IMAGE_REGISTRY: Final = FRONTEND / "lib" / "images.ts"
# Discord's banners are uploaded to Discord, never served by the site.
DISCORD_ASSETS: Final = REPOSITORY / "assets"
DISCORD_PREFIX: Final = "discord/"

SOURCE_SUFFIXES: Final = {".ts", ".tsx", ".css", ".mjs"}
SOURCE_DIRECTORIES: Final = ("app", "components", "lib")
IMAGE_SUFFIXES: Final = {".webp", ".png"}
IMAGE_PATH_IN_SOURCE: Final = re.compile(r"""/images/([A-Za-z0-9_./-]+\.(?:webp|png))""")
REGISTRY_ENTRY: Final = re.compile(
    r'url: "/images/(?P<path>[^"]+)",\s*width: (?P<width>\d+),\s*height: (?P<height>\d+),'
)

EXPECTED_RUNTIME_COPIES: Final = {
    "--from=builder --chown=nextjs:nextjs /app/public ./public",
    "--from=builder --chown=nextjs:nextjs /app/.next/standalone ./",
    "--from=builder --chown=nextjs:nextjs /app/.next/static ./.next/static",
}


def runtime_stage() -> str:
    return DOCKERFILE.read_text(encoding="utf-8").rsplit("FROM ", 1)[1]


def runtime_copies() -> set[str]:
    return {
        " ".join(line.split()[1:])
        for line in runtime_stage().splitlines()
        if line.strip().startswith("COPY ")
    }


def frontend_sources() -> list[Path]:
    return sorted(
        path
        for directory in SOURCE_DIRECTORIES
        for path in (FRONTEND / directory).rglob("*")
        if path.suffix in SOURCE_SUFFIXES and "locales" not in path.parts
    )


def image_size(path: Path) -> tuple[int, int]:
    """Read a PNG's or WebP's pixel size from its header, without an imaging library."""
    data = path.read_bytes()[:64]
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        width, height = struct.unpack(">II", data[16:24])
        return width, height
    assert data[:4] == b"RIFF" and data[8:12] == b"WEBP", path
    chunk = data[12:16]
    if chunk == b"VP8X":
        width = int.from_bytes(data[24:27], "little") + 1
        height = int.from_bytes(data[27:30], "little") + 1
        return width, height
    if chunk == b"VP8L":
        bits = int.from_bytes(data[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    assert chunk == b"VP8 ", path
    width, height = struct.unpack("<HH", data[26:30])
    return width & 0x3FFF, height & 0x3FFF


def manifest_entries() -> list[dict[str, object]]:
    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert isinstance(entries, list)
    return entries


def registry_entries() -> list[tuple[str, int, int]]:
    source = IMAGE_REGISTRY.read_text(encoding="utf-8")
    return [
        (match["path"], int(match["width"]), int(match["height"]))
        for match in REGISTRY_ENTRY.finditer(source)
    ]


class TestTheImageCarriesThePublicFolder:
    def test_the_runtime_stage_copies_public_next_to_the_server(self) -> None:
        assert "--from=builder --chown=nextjs:nextjs /app/public ./public" in runtime_copies()

    def test_the_runtime_stage_copies_nothing_else(self) -> None:
        """Only the standalone bundle, its static chunks and public/ -- no sources, no .env."""
        assert runtime_copies() == EXPECTED_RUNTIME_COPIES

    def test_the_server_runs_as_the_unprivileged_user_after_the_copies(self) -> None:
        stage = runtime_stage()
        assert stage.index("USER nextjs") > stage.rindex("COPY ")

    def test_public_holds_only_images(self) -> None:
        stray = [
            path.relative_to(PUBLIC).as_posix()
            for path in PUBLIC.rglob("*")
            if path.is_file() and path.suffix not in IMAGE_SUFFIXES
        ]
        assert stray == []

    def test_public_holds_no_hidden_file_and_no_link(self) -> None:
        offenders = [
            path.relative_to(PUBLIC).as_posix()
            for path in PUBLIC.rglob("*")
            if path.name.startswith(".") or path.is_symlink()
        ]
        assert offenders == []

    def test_the_build_context_never_includes_an_env_file(self) -> None:
        """Next copies a .env it finds into the standalone bundle; the context must not have one."""
        ignored = (FRONTEND / ".dockerignore").read_text(encoding="utf-8").split()
        assert ".env" in ignored
        assert ".env.*" in ignored


class TestEveryReferencedImageExists:
    @pytest.mark.parametrize("entry", manifest_entries(), ids=lambda entry: str(entry["file"]))
    def test_every_manifest_image_exists(self, entry: dict[str, object]) -> None:
        name = str(entry["file"])
        base = DISCORD_ASSETS if name.startswith(DISCORD_PREFIX) else PUBLIC_IMAGES
        assert (base / name).is_file(), name

    @pytest.mark.parametrize("entry", manifest_entries(), ids=lambda entry: str(entry["file"]))
    def test_every_manifest_size_is_the_files_size(self, entry: dict[str, object]) -> None:
        name = str(entry["file"])
        base = DISCORD_ASSETS if name.startswith(DISCORD_PREFIX) else PUBLIC_IMAGES
        assert image_size(base / name) == (entry["width"], entry["height"]), name

    def test_every_image_path_in_the_frontend_source_exists(self) -> None:
        referenced = {
            (path.relative_to(FRONTEND).as_posix(), match)
            for path in frontend_sources()
            for match in IMAGE_PATH_IN_SOURCE.findall(path.read_text(encoding="utf-8"))
        }
        assert referenced, "the pattern no longer finds the frontend's image paths"
        missing = sorted(
            (source, name) for source, name in referenced if not (PUBLIC_IMAGES / name).is_file()
        )
        assert missing == []

    def test_the_registry_lists_images(self) -> None:
        registered = {name for name, _, _ in registry_entries()}
        documented = {
            str(entry["file"])
            for entry in manifest_entries()
            if not str(entry["file"]).startswith(DISCORD_PREFIX)
        }
        published = {
            path.relative_to(PUBLIC_IMAGES).as_posix()
            for path in PUBLIC_IMAGES.rglob("*")
            if path.is_file()
        }
        assert registered == documented == published == {"social/lyvure-v1-1200x630.png"}
        assert image_size(FRONTEND / "app/icon.png") == (192, 192)
        assert image_size(FRONTEND / "app/apple-icon.png") == (180, 180)

    @pytest.mark.parametrize("entry", registry_entries(), ids=lambda entry: entry[0])
    def test_every_registered_image_exists_at_its_declared_size(
        self, entry: tuple[str, int, int]
    ) -> None:
        name, width, height = entry
        path = PUBLIC_IMAGES / name
        assert path.is_file(), name
        assert image_size(path) == (width, height), name

    def test_no_registered_path_escapes_the_image_folder(self) -> None:
        for name, _, _ in registry_entries():
            resolved = (PUBLIC_IMAGES / name).resolve()
            assert resolved.is_relative_to(PUBLIC_IMAGES.resolve()), name
            assert ".." not in Path(name).parts, name


def test_inline_lyvure_signatures_match_the_four_original_masters() -> None:
    source = (FRONTEND / "components/brand/LyvureMark.tsx").read_bytes()
    variants = re.findall(rb"<span className=\{styles\.(light|dark)\}>(.*?)</span>", source, re.S)
    assert [mode for mode, _ in variants] == [b"light", b"dark"]
    for mode, pair in variants:
        images = re.findall(rb"<svg.*?</svg>", pair, re.S)
        for part, image in zip(("monogram", "wordmark"), images, strict=True):
            path = MANIFEST.parent / "lyvure" / f"{part}-{mode.decode()}.svg"
            master = path.read_bytes()
            assert re.findall(rb'viewBox="[^"]+"', image) == re.findall(rb'viewBox="[^"]+"', master)
            # Compare the complete path data as bytes, including whitespace and precision.
            assert re.findall(rb' d="([^"]+)"', image) == re.findall(rb' d="([^"]+)"', master)
            assert re.findall(rb' fill="([^"]+)"', image) == re.findall(rb' fill="([^"]+)"', master)
            assert image.count(b'fillRule="evenodd"') == master.count(b'fill-rule="evenodd"')
            assert b'aria-hidden="true"' in image
