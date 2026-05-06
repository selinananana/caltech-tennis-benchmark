#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

PACIFIC = ZoneInfo("America/Los_Angeles")

def get_video_metadata(path):
    if shutil.which("ffprobe") is None:
        return None, None
    
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", path]
    try:
        data = json.loads(subprocess.check_output(cmd).decode("utf-8"))
    except:
        return None, None
    
    # --- Get duration ---
    duration = None
    fmt = data.get("format", {})
    if fmt.get("duration"):
        try:
            duration = float(fmt["duration"])
        except ValueError:
            pass
    if not duration:
        for s in data.get("streams", []):
            if s.get("duration"):
                try:
                    duration = float(s["duration"])
                    break
                except ValueError:
                    pass
    
    # --- Get creation time (fixed priority order) ---
    creation_raw = None

    # Prefer the original QuickTime tag first
    fmt_tags = fmt.get("tags", {})
    creation_raw = fmt_tags.get("com.apple.quicktime.creationdate") or fmt_tags.get("creation_time")

    # Check streams if not found
    if not creation_raw:
        for s in data.get("streams", []):
            tags = s.get("tags", {})
            creation_raw = tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time")
            if creation_raw:
                break

    # --- Parse datetime ---
    creation_dt = None
    if creation_raw:
        try:
            s = creation_raw.strip().replace(" ", "T", 1).replace(" Z", "Z").replace("Z", "+00:00")
            # Fix missing colon in timezone offsets like +0000 -> +00:00
            if len(s) >= 6 and s[-6] in "+-" and ":" not in s[-6:]:
                s = s[:-2] + ":" + s[-2:]
            dt = datetime.fromisoformat(s)
            creation_dt = dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except Exception as e:
            pass
    
    return creation_dt, duration


# --- CLI setup ---
ap = argparse.ArgumentParser()
ap.add_argument("mov_path")
ap.add_argument("--court", type=int, required=True, help="Court number")
ap.add_argument("--direction", type=str, required=True, help="Viewing direction")
ap.add_argument("--count", type=int, required=True, help="Video count")
args = ap.parse_args()

if not os.path.isfile(args.mov_path):
    raise SystemExit(f"File not found: {args.mov_path}")

# --- Get timestamps ---
creation_dt_utc, duration = get_video_metadata(args.mov_path)
if not creation_dt_utc:
    creation_dt_utc = datetime.fromtimestamp(os.path.getmtime(args.mov_path), tz=timezone.utc)
duration = duration or 0.0

start_pt = creation_dt_utc.astimezone(PACIFIC)
end_pt = start_pt + timedelta(seconds=duration)

# --- Generate new filename with full end timestamp ---
new_title = (
    f"{start_pt.month:02d}_{start_pt.day:02d}_{start_pt.year}_"
    f"{start_pt.hour:02d}_{start_pt.minute:02d}_{start_pt.second:02d}_"
    f"{start_pt.microsecond//1000:03d}_court{args.court}_{args.direction}_"
    f"{args.count}_{end_pt.hour:02d}_{end_pt.minute:02d}_{end_pt.second:02d}_{end_pt.microsecond//1000:03d}"
)

directory = os.path.dirname(args.mov_path)
_, ext = os.path.splitext(args.mov_path)
new_path = os.path.join(directory, new_title + ext)

# --- Rename file ---
os.rename(args.mov_path, new_path)

print(f"Renamed: {os.path.basename(args.mov_path)} -> {new_title}{ext}")
print(f"New path: {new_path}")