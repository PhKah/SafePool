"""Copy numbered video frames and their matching YOLO labels from the clean split."""

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "video_sequences"
SPLITS = ("train", "valid", "test")
VIDEO_FRAME = re.compile(
    r"(?P<video>.+[_.-](?:mp4|mov|avi|mkv))[-_](?P<frame>[0-9]+)"
    r"(?:[_.-](?:jpg|jpeg|png))*",
    re.IGNORECASE,
)


def collect_frames():
    """Group variants by complete video stem and numeric frame index."""
    videos = defaultdict(lambda: defaultdict(list))
    unmatched = 0
    for split in SPLITS:
        listing = ROOT / "data" / "splits" / f"clean_{split}.txt"
        for line in listing.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            relative = Path(line.strip())
            prefix = relative.name.split(".rf.", 1)[0]
            match = VIDEO_FRAME.fullmatch(prefix)
            if match is None:
                unmatched += 1
                continue
            video = match["video"].lower()
            videos[video][int(match["frame"])].append((split, relative))
    return videos, unmatched


def attach_labels(manifest):
    """Pair each copied frame with the original label for the same variant."""
    pending = []
    total = 0
    for video in manifest["videos"]:
        folder = OUTPUT / video["folder"]
        for frame in video["frames"]:
            image = folder / frame["file"]
            original = ROOT / frame["source_image"]
            source = ROOT / frame["source_label"]
            target = folder / "labels" / image.with_suffix(".txt").name
            if image.read_bytes() != original.read_bytes():
                raise ValueError(f"Frame differs from the source in the manifest: {image}")
            source_bytes = source.read_bytes()
            if target.exists():
                if target.read_bytes() != source_bytes:
                    raise FileExistsError(f"Existing label differs from source: {target}")
            else:
                pending.append((source, target))
            total += 1
    for source, target in pending:
        target.parent.mkdir(exist_ok=True)
        with target.open("xb") as output:
            with source.open("rb") as original_label:
                shutil.copyfileobj(original_label, output)
    print(f"{total} matching YOLO labels ({len(pending)} added)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-only", action="store_true",
                        help="Attach labels to existing frames using their manifest")
    args = parser.parse_args()
    manifest_path = OUTPUT / "manifest.json"
    if args.labels_only:
        attach_labels(json.loads(manifest_path.read_text(encoding="utf-8")))
        return

    videos, unmatched = collect_frames()
    if not videos:
        raise ValueError("No numbered video frames were found in the clean split")
    if OUTPUT.exists():
        raise FileExistsError(f"Output already exists: {OUTPUT}")

    manifest = {
        "description": "Frame indices from filenames; no timestamps or assumed FPS.",
        "variant_selection": "First source path in lexicographic order per video and frame index.",
        "skipped_images_without_video_frame_index": unmatched,
        "videos": [],
    }
    copies = []
    for video, frames in sorted(videos.items()):
        splits = {split for variants in frames.values() for split, _ in variants}
        if len(splits) != 1:
            raise ValueError(f"Video spans multiple clean splits: {video}: {sorted(splits)}")
        digits = max(6, len(str(max(frames))))
        sequence = []
        for index, variants in sorted(frames.items()):
            _, selected = min(variants, key=lambda item: item[1].as_posix())
            source = ROOT / selected
            if not source.is_file():
                raise FileNotFoundError(source)
            filename = f"frame_{index:0{digits}d}{source.suffix.lower()}"
            copies.append((source, OUTPUT / video / filename))
            sequence.append({
                "frame_index": index,
                "file": filename,
                "source_image": selected.as_posix(),
                "source_label": (selected.parent.parent / "labels" / selected.with_suffix(".txt").name).as_posix(),
                "variant_count": len(variants),
            })
        manifest["videos"].append({
            "folder": video, "clean_split": next(iter(splits)), "frames": sequence,
        })

    OUTPUT.mkdir()
    for video in manifest["videos"]:
        (OUTPUT / video["folder"]).mkdir()
    for source, target in copies:
        shutil.copyfile(source, target)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    attach_labels(manifest)
    print(f"{len(videos)} video folders, {len(copies)} ordered frames, {unmatched} images without a frame index")
    print(OUTPUT)


if __name__ == "__main__":
    main()
