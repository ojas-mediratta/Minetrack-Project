import json
import re
from pathlib import Path

'''
This module (generously written by AI) fixes an error in an early-version data collection mod
that caused the "pitch" and "yaw" fields to be swapped in the JSONL files.
The fix_nonstandard_json_line function also addresses a separate issue where some lines had unquoted biome values, which would cause JSON parsing to fail.
By running this script on the dataset directory, you can generate corrected JSONL files with the "tf_001_" prefix,
which can then be used by the FrameTransformDataset without errors.
'''

def fix_nonstandard_json_line(line: str) -> str:
    """
    Some of our data collectors wrote out JSONL that looked like this::
        "biome": minecraft:plains
    which is not valid JSON.  This helper puts quotes around the
    unquoted value so that :func:`json.loads` will succeed.  Only the
    ``biome`` field has ever shown up in this way, so the regex is
    intentionally narrow.
    """
    pattern = r'("biome"\s*:\s*)([A-Za-z0-9_:\-\.\/]+)'
    return re.sub(pattern, r'\1"\2"', line)


def flip_pitch_yaw_row(row: dict) -> dict:
    """
    Swap ``pitch`` and ``yaw`` values in a JSON object if both are
    present.  The original dataset was logged with the two fields
    reversed, so this brings the record back into the usual
    ``pitch,yaw`` ordering.
    """
    if "pitch" in row and "yaw" in row:
        row["pitch"], row["yaw"] = row["yaw"], row["pitch"]
    return row


def flip_pitch_yaw_file(jsonl_path: Path) -> Path:
    """Create a copy of ``jsonl_path`` with pitch/yaw flipped.

    The output file is written alongside the input using a name
    derived by replacing the ``transforms_`` prefix with
    ``tf_001_``.  If the destination already exists the function
    skips processing and returns the existing path.
    """

    jsonl_path = Path(jsonl_path)
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"{jsonl_path} is not a file")

    out_name = jsonl_path.name.replace("transforms_", "tf_001_")
    out_path = jsonl_path.with_name(out_name)
    if out_path.exists():
        print(f"[skip] {out_path} already exists")
        return out_path

    with jsonl_path.open("r", encoding="utf-8") as src, out_path.open(
        "w", encoding="utf-8"
    ) as dst:
        for line_num, raw_line in enumerate(src, start=1):
            line = raw_line.strip()
            if not line:
                continue

            fixed = fix_nonstandard_json_line(line)
            try:
                row = json.loads(fixed)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"failed to parse line {line_num} in {jsonl_path}\n"
                    f"original text: {raw_line[:200]}"
                ) from exc

            row = flip_pitch_yaw_row(row)
            dst.write(json.dumps(row) + "\n")

    print(f"converted {jsonl_path} -> {out_path}")
    return out_path


def process_directory(root: Path) -> None:
    """Recursively process all ``transforms_*.jsonl`` files under
    ``root``.
    """

    for path in root.rglob("transforms_*.jsonl"):
        try:
            flip_pitch_yaw_file(path)
        except Exception as e:  # pragma: no cover - logging only
            print(f"error processing {path}: {e}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Flip pitch and yaw in transforms JSONL files and emit tf_001_ prefixed copies."
    )
    parser.add_argument(
        "path",
        help="Path to a single JSONL or a directory to search recursively",
    )
    args = parser.parse_args()

    target = Path(args.path)
    if target.is_dir():
        process_directory(target)
    elif target.is_file():
        flip_pitch_yaw_file(target)
    else:
        parser.error(f"{target} does not exist")
