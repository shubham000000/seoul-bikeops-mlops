#!/bin/sh
# Record the exact versions now in use, for training, serving and CI.
set -e
{
    echo "# Exact versions used for training, serving and CI. Update: make constraints"
    python -m pip list --exclude-editable --format=freeze |
        grep -vE '^(pip|setuptools|wheel|cryptography)=='
    # 49+ fixes known vulnerabilities but has no ready-made package for Intel Macs
    echo 'cryptography==48.0.1; sys_platform == "darwin"'
    echo 'cryptography==51.0.1; sys_platform != "darwin"'
} > constraints.tmp
mv constraints.tmp constraints.txt
