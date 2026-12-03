#!/usr/bin/env bash
# Sums up build/browser-check.sh results for a Chat line. DIR holds one JSON
# file per check, {"cell": "valkey/x64", "failed": "<step, empty when it
# passed>", "browser": "<version>"}, written by the workflows' "Record the
# result" steps.
#
# Usage: build/browser-results.sh DIR [CELL...]
#
# Prints two lines: the problems ("valkey/x64 failed at login, ...", empty
# when there are none), then the browser versions the checks saw. A CELL named
# here that has no result file is a problem too ("recorded no result").

set -euo pipefail

dir=${1:?usage: build/browser-results.sh DIR [CELL...]}
shift

shopt -s nullglob
files=("$dir"/*.json)
if [ "${#files[@]}" -gt 0 ]; then
    results=$(jq -s . "${files[@]}")
else
    results='[]'
fi

jq -r '
    ([ (.[] | select(.failed != "") | "\(.cell) failed at \(.failed)"),
       (($ARGS.positional - [.[].cell])[] | "\(.) recorded no result") ]
     | join(", ")),
    ([.[].browser | select(. != "" and . != "unknown")] | unique | join(", "))
' --args "$@" <<< "$results"
