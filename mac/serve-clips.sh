#!/usr/bin/env bash
# The video source: serve a folder of dashcam clips over plain HTTP from a MacBook (or any box with python3).
#   bash mac/serve-clips.sh <CLIP_DIR> [PORT]
# PORT defaults to 8787. Binds every interface so the Jetson can reach it; Ctrl-C stops it.
# When CLIP_DIR is on a drive that is not mounted yet (a launchd start at login), it waits for it.
# serve-clips.py beside it serves byte ranges, so the Jetson plays a clip straight off this
# server (a dashcam MP4 keeps its index at the end of the file); the listing is http.server's own.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DIR=${1:?usage: serve-clips.sh <CLIP_DIR> [PORT]}
PORT=${2:-8787}
waited=0
until [ -d "$DIR" ]; do
  [ "$waited" -eq 0 ] && echo "waiting for $DIR to appear (is the drive plugged in?)"
  sleep 10; waited=$((waited + 10))
done
cd "$DIR"
shopt -s nullglob nocaseglob
clips=(./*.mp4 ./*.mov ./*.mkv ./*.m4v ./*.ts ./*.avi)
[ "${#clips[@]}" -gt 0 ] || echo "warning: no clips directly in $DIR (subfolders are listed too)" >&2
ip=$( (ipconfig getifaddr en0 || ipconfig getifaddr en1 || hostname -I | awk '{print $1}') 2>/dev/null || echo "<this-host>")
echo "serving ${#clips[@]} clip(s) from $DIR at http://$ip:$PORT/"
exec python3 "$HERE/serve-clips.py" "$DIR" "$PORT"
