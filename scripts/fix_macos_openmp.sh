#!/bin/sh
# XGBoost's macOS wheel expects Homebrew's libomp. scikit-learn bundles the same library, so
# without Homebrew we point XGBoost at that copy. Only touches the active Python environment.
# Does nothing on other systems or when XGBoost already loads.
set -eu
[ "$(uname)" = "Darwin" ] || exit 0
python -c "import xgboost" 2>/dev/null && exit 0

site=$(python -c "import sysconfig; print(sysconfig.get_paths()['platlib'])")
lib="$site/xgboost/lib/libxgboost.dylib"
[ -f "$site/sklearn/.dylibs/libomp.dylib" ] || { echo "scikit-learn's libomp not found; run: brew install libomp" >&2; exit 1; }

install_name_tool -add_rpath "@loader_path/../../sklearn/.dylibs" "$lib"
codesign --force --sign - "$lib"
python -c "import xgboost; print('xgboost', xgboost.__version__, 'loads with the bundled OpenMP')"
