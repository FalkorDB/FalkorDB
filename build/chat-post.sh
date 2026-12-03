#!/usr/bin/env bash
# Posts one message to the Google Chat incoming webhook in $PERF_CHAT_WEBHOOK:
# the core team's space, the secret perf-nightly.yml posts to as well. The URL
# is the credential, so it is never printed, and only an https:// URL is used.
# The caller writes TEXT; a Chat link is `<url|label>`.
#
# Usage: build/chat-post.sh TEXT
#
# Exits 0 when Chat took the message, 1 when it could not be posted.

set -euo pipefail

text=${1:?usage: build/chat-post.sh TEXT}
url=${PERF_CHAT_WEBHOOK:-}

if [ -z "$url" ]; then
    echo "PERF_CHAT_WEBHOOK is not set: not posted to Chat." >&2
    exit 1
fi
case "$url" in
    https://*) ;;
    *)
        echo "PERF_CHAT_WEBHOOK is not an https:// URL: not posted to Chat." >&2
        exit 1
        ;;
esac

# curl's own messages are dropped: some of them quote the URL.
code=$(jq -cn --arg text "$text" '{text: $text}' \
    | curl -s -o /dev/null -w '%{http_code}' --max-time 30 --retry 2 \
        -H 'Content-Type: application/json; charset=UTF-8' \
        --data-binary @- "$url" 2> /dev/null) || true
if [ "$code" != 200 ]; then
    echo "Chat did not take the message (HTTP ${code:-none})." >&2
    exit 1
fi
echo "Posted to Chat."
