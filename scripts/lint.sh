#!/usr/bin/env bash

echo

if [ "$1" = "--fix" ]; then
    echo "Fixing with Ruff..."
    ruff check --fix .
    ruff format .
else
    echo "Checking with Ruff..."
    ruff check .
    ruff format --diff .
fi
