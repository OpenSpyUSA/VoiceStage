#!/bin/zsh
cd "${0:A:h}" || exit 1
umask 077
exec .venv/bin/python -B tools/launch.py --stop
