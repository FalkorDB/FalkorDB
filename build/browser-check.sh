#!/usr/bin/env bash
# Starts a falkordb/falkordb image (the one that bundles FalkorDB Browser) the
# way a user does, and uses the browser the way its pages do:
#
#   start    the server answers PING and the browser answers on port 3000
#   login    sign in with the login page's defaults: host localhost, port 6379,
#            the default user, no password
#   session  the session holds the default user, as Admin
#   query    a CREATE through the query API, then a MATCH that reads it back
#
# 6.2.0 shipped a browser that failed `login` for everyone: its role check
# could not read Valkey's ACL GETUSER reply (falkordb-browser #2366).
#
# Usage: build/browser-check.sh IMAGE
#
# Prints one OK line and exits 0, or prints FAILED <step>: <why> and the
# container's log and exits 1. With BROWSER_CHECK_OUTPUT naming a file (in CI,
# $GITHUB_OUTPUT), appends `failed_step=<step, empty when it passed>` and
# `browser_version=<the bundled browser's package.json version>` to it.

set -euo pipefail

IMAGE=${1:?usage: build/browser-check.sh IMAGE}
NAME="browser-check-$$"
GRAPH=browser_check
STEP=start
BROWSER_VERSION=unknown
WORK=$(mktemp -d)
JAR="$WORK/cookies"

finish() {
    rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "--- last 100 lines of the container's log"
        docker logs --tail 100 "$NAME" 2>&1 || true
    fi
    if [ -n "${BROWSER_CHECK_OUTPUT:-}" ]; then
        failed=""
        if [ "$rc" -ne 0 ]; then failed=$STEP; fi
        printf 'failed_step=%s\nbrowser_version=%s\n' "$failed" "$BROWSER_VERSION" >> "$BROWSER_CHECK_OUTPUT"
    fi
    docker rm -f "$NAME" > /dev/null 2>&1 || true
    rm -rf "$WORK"
}
trap finish EXIT

fail() {
    echo "FAILED $STEP: $*" >&2
    exit 1
}

# curl with the session's cookies, never following a redirect.
browser() {
    curl -sS --max-time 30 -c "$JAR" -b "$JAR" -H "Origin: $BASE" "$@"
}

# query METHOD CYPHER: runs CYPHER through the browser's query API (POST is the
# editor's transport, GET the read-only one), and prints the result event's
# JSON. Both answer with server-sent events: `event: result` or `event: error`,
# then one `data:` line.
query() {
    if [ "$1" = POST ]; then
        reply=$(browser -N -H 'Content-Type: application/json' \
            --data "$(jq -cn --arg q "$2" '{query: $q, timeout: 10}')" \
            "$BASE/api/graph/$GRAPH") || fail "POST /api/graph/$GRAPH: no answer"
    else
        reply=$(browser -N -G --data-urlencode "query=$2" --data-urlencode timeout=10 \
            "$BASE/api/graph/$GRAPH") || fail "GET /api/graph/$GRAPH: no answer"
    fi
    event=$(sed -n 's/^event: //p' <<< "$reply" | head -n 1)
    data=$(sed -n 's/^data: //p' <<< "$reply" | head -n 1)
    if [ "$event" != result ]; then
        fail "$1 '$2' answered '${event:-nothing}': ${data:-$reply}"
    fi
    printf '%s\n' "$data"
}

docker run -d --name "$NAME" -p 127.0.0.1::3000 "$IMAGE" > /dev/null || fail "docker run $IMAGE failed"
# The browser's version, for the report. It comes from the image, so only the
# characters a version uses are kept.
if version=$(docker exec "$NAME" cat /var/lib/falkordb/browser/package.json 2> /dev/null | jq -r '.version // empty' 2> /dev/null) \
    && [ -n "$version" ]; then
    BROWSER_VERSION=$(printf '%s' "$version" | tr -cd 'A-Za-z0-9.+-')
fi
# `docker port` fails once the container has stopped.
mapping=$(docker port "$NAME" 3000/tcp 2> /dev/null) || fail "the container stopped right after it started"
PORT=$(head -n 1 <<< "$mapping" | sed 's/.*://')
BASE="http://127.0.0.1:$PORT"

# Both waits are bounded by the clock, not by a count of tries, and each try
# by its own timeout (redis-cli has none for a reply; `timeout` runs inside
# the image), so a server or browser that takes connections but never answers
# still fails within the minutes the workflows allow.
deadline=$((SECONDS + 60))
until [ "$(docker exec "$NAME" timeout 5 redis-cli ping 2> /dev/null || true)" = PONG ]; do
    if [ "$SECONDS" -ge "$deadline" ]; then fail "the server did not answer PING within 60 s"; fi
    sleep 1
done

deadline=$((SECONDS + 120))
until token=$(curl -sS --max-time 5 -c "$JAR" -b "$JAR" "$BASE/api/auth/csrf" 2> /dev/null | jq -er '.csrfToken' 2> /dev/null); do
    if [ "$SECONDS" -ge "$deadline" ]; then fail "the browser did not answer on port 3000 within 120 s"; fi
    sleep 1
done

STEP=login
# The login form's own POST. Success sets a session cookie and redirects to
# the app; failure redirects to the sign-in page with error=CredentialsSignin.
location=$(browser -o /dev/null -w '%{redirect_url}' \
    --data-urlencode "csrfToken=$token" \
    --data-urlencode host=localhost \
    --data-urlencode port=6379 \
    --data-urlencode tls=false \
    "$BASE/api/auth/callback/credentials") || fail "POST /api/auth/callback/credentials: no answer"
case "$location" in
    *error=*) fail "the browser refused the default user's sign-in (redirected to ${location#*://*/})" ;;
esac

STEP=session
session=$(browser "$BASE/api/auth/session") || fail "GET /api/auth/session: no answer"
role=$(jq -r '.user.role // empty' <<< "$session" 2> /dev/null || true)
if [ -z "$role" ]; then fail "no signed-in session after the sign-in: $session"; fi
if [ "$role" != Admin ]; then fail "the default user signed in as '$role', expected Admin"; fi

STEP=query
created=$(query POST "CREATE (n:BrowserCheck {name: 'ok'}) RETURN n.name AS name")
if ! jq -e '.data == [{"name": "ok"}]' <<< "$created" > /dev/null; then
    fail "the CREATE returned $created"
fi
read_back=$(query GET "MATCH (n:BrowserCheck) RETURN n.name AS name")
if ! jq -e '.data == [{"name": "ok"}]' <<< "$read_back" > /dev/null; then
    fail "the MATCH returned $read_back"
fi

echo "OK: $IMAGE: browser $BROWSER_VERSION started, signed in the default user as Admin, and ran a CREATE and a MATCH"
