#!/usr/bin/env bash

# python rename_video_names.py /Volumes/ilona_seagate/tennis_dataset/full_dataset/10_09_2025_08_00_court3/IMG_1699.MOV --court 3 --count 3 --direction SE

VIDEO_DIR="/Volumes/ilona_seagate/tennis_dataset/robo_dataset/03_23_2026_11_00_chenlawn"
# VIDEO_DIR="/Users/ilonademler/Documents/research/human_motion/tmp_data/02_03_2026_19_00_ath"
COURT_NUMBER=1
START_COUNT=1
DIRECTION="X"

COUNT="$START_COUNT"
shopt -s nullglob
for video in "${VIDEO_DIR}"/*.MOV; do
  echo "Renaming ${video} (count=${COUNT})"
  echo pwd
  python rename_video_names.py "${video}" --court "${COURT_NUMBER}" --count "${COUNT}" --direction "${DIRECTION}"
  COUNT=$((COUNT + 1))
done
shopt -u nullglob
