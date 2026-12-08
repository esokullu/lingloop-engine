"""Build the native server from a verified source archive and local patches."""

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

from file_lock import file_lock

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".build-cache"
REV = "a9cbbc9507f222b763994cb8f61ae482772b89c4"
SHA256 = "5fe80899f1139815f88c080620799c6c26fdb4604f50a812ef68caf78052259f"
PATCHES = ["01-lingloop.patch", "02-stream-experts.patch", "03-memory.patch", "04-lingloop2-lingdt.patch"]


def run(*args, cwd=None):
    subprocess.run(list(args), cwd=cwd, check=True)


def build(backend, jobs, cmake_args):
    archive = CACHE / ("llama-" + REV[:8] + ".tar.gz")
    if not archive.is_file():
        with tempfile.TemporaryDirectory(dir=CACHE) as staging:
            partial = Path(staging) / archive.name
            run("curl", "--fail", "--location", "--retry", "3", "--output", partial,
                "https://codeload.github.com/esokullu/llama.cpp/tar.gz/" + REV)
            if hashlib.sha256(partial.read_bytes()).hexdigest() != SHA256:
                raise ValueError("Native source archive checksum mismatch")
            partial.replace(archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Checksum mismatch in {archive}. Remove it and retry.")
    identity = hashlib.sha256(REV.encode())
    patches = [ROOT / "patches" / name for name in PATCHES]
    patch_data = [patch.read_bytes().replace(b"\r\n", b"\n") for patch in patches]
    for data in patch_data:
        identity.update(data)
    work = CACHE / ("native-" + identity.hexdigest()[:16])
    work.mkdir(exist_ok=True)
    source = work / "source"
    if not source.exists():
        with tempfile.TemporaryDirectory(dir=work) as staging:
            unpacked = Path(staging) / "source"
            unpacked.mkdir()
            run("tar", "-xzf", archive, "-C", unpacked, "--strip-components=1")
            # Run git apply outside the enclosing project's working tree.
            env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(unpacked.parent))
            for data in patch_data:
                subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--whitespace=nowarn", "-"],
                               input=data, env=env, cwd=unpacked, check=True)
            try:
                unpacked.rename(source)
            except OSError:
                if not source.is_dir():
                    raise
    build_dir = work / backend
    args = ["cmake", "-S", source, "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_BUILD_APP=OFF", "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF",
            "-DGGML_METAL=" + ("ON" if backend == "metal" else "OFF"),
            "-DGGML_CUDA=" + ("ON" if backend == "cuda" else "OFF"),
            "-DGGML_VULKAN=" + ("ON" if backend == "vulkan" else "OFF")]
    if shutil.which("ninja") and not (build_dir / "CMakeCache.txt").exists():
        args.extend(["-G", "Ninja"])
    run(*args, *cmake_args)
    run("cmake", "--build", build_dir, "--config", "Release", "--parallel", str(jobs), "--target", "llama-server")
    name = "llama-server.exe" if os.name == "nt" else "llama-server"
    binary = ROOT / "build/bin" / name
    built = build_dir / "bin" / name
    if not built.is_file():
        built = build_dir / "bin/Release" / name
    binary.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=binary.parent) as staging:
        staged = Path(staging) / binary.name
        shutil.copy2(built, staged)
        os.replace(staged, binary)
    print(f"Built {backend} server at {binary}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default_backend = {"Darwin": "metal", "Windows": "vulkan"}.get(platform.system(), "cuda")
    parser.add_argument("--backend", choices=["cuda", "metal", "vulkan"], default=default_backend)
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument("--cmake-arg", action="append", default=[], help="append an option to CMake configuration")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        CACHE.mkdir(exist_ok=True)
        with file_lock(CACHE / "build.lock"):
            build(args.backend, args.jobs, args.cmake_arg)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Build failed: {exc}\n")
