#!/usr/bin/env bash
# Checks that a Linux acton-ai binary runs on any distribution: it asks for no
# dynamic loader and no shared library, and it starts in images whose C
# library is older than the build machine's, is not glibc, or is missing.
#
# Usage: scripts/check-portable-binary.sh PATH_TO_BINARY   (needs Docker)
set -euo pipefail

binary=$(realpath "$1")

headers=$(readelf --program-headers --dynamic --wide "$binary")
if grep -E 'INTERP|\(NEEDED\)' <<<"$headers"; then
  echo "error: $binary is not static; it needs what is listed above" >&2
  exit 1
fi

for image in debian:11-slim ubuntu:20.04 rockylinux:8 alpine:3.20; do
  printf '%s: ' "$image"
  docker run --rm --volume "$binary:/acton-ai:ro" "$image" /acton-ai --version
done

printf 'empty image: '
tar --create --directory "$(dirname "$binary")" "$(basename "$binary")" |
  docker import - acton-ai-portable-check >/dev/null
docker run --rm acton-ai-portable-check "/$(basename "$binary")" --version
