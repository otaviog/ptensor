#!/bin/sh
# Starts ptensor View from <prefix>/bin. The bundle is found relative to this
# script, so the install tree can live under any prefix.
here=$(dirname "$(readlink -f "$0")")
exec "$here/../lib/ptensor-view/bin/launcher" "$@"
