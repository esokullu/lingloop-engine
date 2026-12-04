"""Stage the released LingLoop source, reusing only verified upstream files."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

SOURCE_REPO = "webbrain-one/WebBrain-LingLoop-8B-A1.3B"
SOURCE_REVISION = "6cd99926f92814c991585f48254dbd172cd8d162"
HUB = "https://huggingface.co"
MODEL_FILES = {f"model-{shard:05d}-of-00032.safetensors" for shard in range(32)}
MODEL_FILES.add("model-loop_adapter.safetensors")
TOKENIZER_FILES = {
    "chat_template.jinja", "generation_config.json", "special_tokens_map.json",
    "tokenizer.json", "tokenizer_config.json",
}
REFERENCE_FILES = {"configuration_bailing_moe_v3.py", "looped_bailing.py", "looped_ling3.py", "modeling_bailing_moe_v3.py"}
SOURCE_FILES = MODEL_FILES | TOKENIZER_FILES | REFERENCE_FILES | {"config.json", "model.safetensors.index.json"}
CHUNK_SIZE = 8 * 1024 * 1024


def source_manifest():
    endpoint = f"{HUB}/api/models/{SOURCE_REPO}/revision/{SOURCE_REVISION}?blobs=true"
    with urlopen(endpoint, timeout=30) as response:
        data = json.load(response)
    if data.get("sha") != SOURCE_REVISION:
        raise ValueError("The Hub did not return the pinned LingLoop revision")
    selected = {row["rfilename"]: row for row in data["siblings"] if row["rfilename"] in SOURCE_FILES}
    if selected.keys() != SOURCE_FILES:
        raise ValueError(f"Pinned checkpoint is missing files: {sorted(SOURCE_FILES - selected.keys())}")
    return selected


def matches(path, info):
    if not path.is_file() or path.stat().st_size != info["size"]:
        return False
    if "lfs" in info:
        digest = hashlib.sha256()
        expected = info["lfs"]["sha256"]
    else:
        digest = hashlib.sha1(f"blob {info['size']}\0".encode())
        expected = info["blobId"]
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def fetch_range(url, part, start, stop, total):
    for attempt in range(4):
        offset = part.stat().st_size if part.exists() else 0
        if offset == stop - start:
            return
        request = Request(url, headers={"Range": f"bytes={start + offset}-{stop - 1}"})
        try:
            with urlopen(request, timeout=60) as response:
                header = response.headers.get("Content-Range", "")
                expected = f"bytes {start + offset}-{stop - 1}/{total}"
                if response.status != 206 or header != expected:
                    raise ValueError(f"Unexpected range response {response.status} {header!r}; wanted {expected!r}")
                with part.open("ab") as stream:
                    shutil.copyfileobj(response, stream, length=CHUNK_SIZE)
        except (OSError, URLError) as exc:
            if attempt == 3:
                raise RuntimeError(f"Download failed for {url} at bytes {start}-{stop - 1}") from exc
    if part.stat().st_size != stop - start:
        raise ValueError(f"Wrong downloaded size for {url} at bytes {start}-{stop - 1}")


def fetch_file(url, target, size):
    if size < 32 * 1024 * 1024:
        with urlopen(url, timeout=60) as response, target.open("wb") as output:
            shutil.copyfileobj(response, output, length=CHUNK_SIZE)
        return

    # Start with a few byte ranges so the large adapter can recover from an
    # interrupted stream without downloading its entire contents again.
    parts = target.with_suffix(".ranges")
    parts.mkdir(exist_ok=True)
    boundaries = [size * i // 8 for i in range(9)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        downloads = [pool.submit(fetch_range, url, parts / str(i), left, right, size)
                     for i, (left, right) in enumerate(zip(boundaries, boundaries[1:]))]
        for download in downloads:
            download.result()
    with target.open("wb") as output:
        for i in range(8):
            with (parts / str(i)).open("rb") as stream:
                shutil.copyfileobj(stream, output, length=CHUNK_SIZE)


def stage(destination, reused_weights=None):
    destination.mkdir(parents=True, exist_ok=True)
    manifest = source_manifest()

    def ensure(name, info):
        target = destination / name
        if matches(target, info):
            return "verified", info["size"]
        if target.exists() or target.is_symlink():
            raise ValueError(f"Existing file failed the pinned checkpoint checksum: {target}")
        if reused_weights and matches(reused_weights / name, info):
            original = (reused_weights / name).resolve(strict=True)
            try:
                target.symlink_to(original)
            except OSError:
                # Some Windows configurations disallow symlinks.
                with tempfile.NamedTemporaryFile(dir=destination, prefix=f".{name}.", delete=False) as handle:
                    temp = Path(handle.name)
                try:
                    shutil.copyfile(original, temp)
                    if not matches(temp, info):
                        raise ValueError(f"Reused file changed while copying: {original}")
                    temp.replace(target)
                finally:
                    temp.unlink(missing_ok=True)
            return "reused", info["size"]

        partial = destination / f".{name}.download"
        if not matches(partial, info):
            url = f"{HUB}/{SOURCE_REPO}/resolve/{SOURCE_REVISION}/{name}"
            fetch_file(url, partial, info["size"])
        if not matches(partial, info):
            raise ValueError(f"Upstream size or checksum mismatch for {name}")
        partial.replace(target)
        return "downloaded", info["size"]

    # Give the custom adapter and tokenizer metadata a head start, while
    # rechecking the large copied base tensors against the published digests.
    def reuse_priority(row):
        return bool(re.fullmatch(r"model-\d.*\.safetensors", row[0])), row[0]

    with ThreadPoolExecutor(max_workers=8) as pool:
        tasks = {pool.submit(ensure, name, info): name for name, info in sorted(manifest.items(), key=reuse_priority)}
        for future in as_completed(tasks):
            mode, size = future.result()
            print(f"{mode} {tasks[future]} ({size:,} bytes)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--reuse-weights", type=Path, help="Directory of potential byte-identical upstream files")
    args = parser.parse_args()
    stage(args.destination, args.reuse_weights)
