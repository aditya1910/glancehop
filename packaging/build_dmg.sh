#!/bin/sh
# Builds dist/GlanceHop-<version>.dmg (unsigned, Apple silicon). Run from the repo root with the venv active.
set -eu
cd "$(dirname "$0")/.."
VERSION=$(python -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")
MODELS=packaging/build/models
BASE=https://storage.googleapis.com/mediapipe-models

mkdir -p "$MODELS"
for spec in face_landmarker hand_landmarker; do
  [ -f "$MODELS/$spec.task" ] || curl -fsSL -o "$MODELS/$spec.task" "$BASE/$spec/$spec/float16/1/$spec.task"
done

pyinstaller --noconfirm --clean --distpath dist --workpath packaging/build/pyinstaller packaging/GlanceHop.spec

STAGE=packaging/build/dmg
rm -rf "$STAGE" && mkdir -p "$STAGE"
cp -R dist/GlanceHop.app "$STAGE/"
ln -s /Applications "$STAGE/Applications"
rm -f "dist/GlanceHop-$VERSION.dmg"
hdiutil create -quiet -volname GlanceHop -srcfolder "$STAGE" -ov -format UDZO "dist/GlanceHop-$VERSION.dmg"
echo "Built dist/GlanceHop-$VERSION.dmg"
