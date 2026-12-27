#!/usr/bin/env bash
# Runs the tests and fails when one of them leaves a file where a person
# keeps their own: in the data or the configuration folder.
#
#   scripts/tests-leave-nothing.sh --workspace
#
# The arguments go to `cargo nextest run`. The tests run with two empty
# folders in the place of the person's, so an acton-ai that is in use on
# this machine at the same time does not matter, and nothing of the
# person's is read or written.
#
# Linux only: elsewhere these folders are not named by XDG variables.
set -euo pipefail

if [ "$(uname -s)" != Linux ]; then
    echo "This check needs Linux. Run \`cargo nextest run $*\` for the tests alone." >&2
    exit 2
fi

home=$(mktemp -d)
trap 'rm -rf "$home"' EXIT
mkdir "$home/data" "$home/config"

XDG_DATA_HOME="$home/data" XDG_CONFIG_HOME="$home/config" cargo nextest run "$@"

left=$(find "$home" -type f | sed "s|^$home/||" | sort)
if [ -n "$left" ]; then
    {
        echo "The tests passed, but left files in what stands for the person's own folders:"
        echo "$left" | sed 's/^/  /'
        echo "Give the test a folder of its own. For a runtime that saves settings that is"
        echo "\`ActonAIBuilder::config_records_in\`. To find the test, run fewer of them."
    } >&2
    exit 1
fi
echo "The tests left nothing in the data and configuration folders."
