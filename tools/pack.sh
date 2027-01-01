#!/bin/sh
# Makes the zip for Releases: what is in git, plus the built plugin.   sh tools/pack.sh <new empty folder>
set -e; d="$1/Beat Deconstructor 3.0.0"; mkdir -p "$d"; git archive HEAD | tar -x -C "$d"; rm -rf "$d/tests" "$d/tools" "$d/plugin/Source" "$d/plugin/CMakeLists.txt" "$d/plugin/scripts/build.ps1" "$d/.gitignore"
cp -r "Plugin files" "$d/"; cd "$1"; powershell -NoProfile -Command "Compress-Archive -Path 'Beat Deconstructor 3.0.0' -DestinationPath 'Beat-Deconstructor-3.0.0-windows-x64.zip'"
