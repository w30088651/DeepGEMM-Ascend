#!/usr/bin/env bash
# Launch from the node0 host. All containers see the same checkout and results.
set -eo pipefail

nodes=(141.61.54.180 141.61.54.176 141.61.54.172 141.61.54.168
       141.61.54.220 141.61.54.216 141.61.54.212 141.61.54.208)
repo=${REPO_DIR:-/mnt/share/t00953803/DeepGEMM-Ascend}
logs=${LOG_DIR:-$repo/ep64_logs}
container=${CONTAINER_NAME:-deepep_test}
cann=${CANN_ENV:-/usr/local/Ascend/cann-9.3.0.P257/set_env.sh}
python=${PY_BIN:-/usr/local/python3.12.13/bin/python}
base_port=${BASE_PORT:-29600}
timer=${ENABLE_TIMER:-0}
skip_build=${SKIP_BUILD:-0}  # Set to 1 to reuse the shared checkout's native _C extension.
sync=${PROFILE_SYNC:-${DG_LL_COMBINE_PROFILE_SYNC:-0}}
routing=${ROUTING:-balanced}
read -ra batches <<< "${BS_LIST:-64 256 1024}"

load_env() {
    export http_proxy=http://141.1.171.5:55667 https_proxy=http://141.1.171.5:55667
    export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
    local peers
    peers=$(IFS=,; echo "${nodes[*]}")
    export no_proxy="localhost,127.0.0.1,::1,$peers${no_proxy:+,$no_proxy}${NO_PROXY:+,$NO_PROXY}"
    export NO_PROXY="$no_proxy"
    source "$cann"
    export PATH="$(dirname "$python"):$PATH" PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
    cd "$repo"
}

run_container() {
    local node=$1 inner remote
    shift
    printf -v inner '%q ' env "REPO_DIR=$repo" "LOG_DIR=$logs" "CANN_ENV=$cann" "PY_BIN=$python" \
        "BASE_PORT=$base_port" "BS_LIST=${batches[*]}" "ROUTING=$routing" \
        "ENABLE_TIMER=$timer" "PROFILE_SYNC=$sync" "SKIP_BUILD=$skip_build" bash "$repo/scripts/run_ep64_fp8_combine.sh" "$@"
    printf -v remote 'docker exec %q bash -lc %q' "$container" "$inner"
    ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no "${nodes[node]}" "$remote"
}

build_extension() {
    for dep in third-party/deep-jit third-party/magic_enum; do
        if [[ ! -d "$dep/include" ]]; then
            git submodule update --init -- "$dep"
        fi
    done
    local toolchain="${ASCEND_HOME_PATH}/tools/hcc/bin/$(uname -m)-target-linux-gnu"
    if [[ -z ${CXX:-} && -x "$toolchain-g++" ]] && ! c++ -std=c++20 -E -x c++ - >/dev/null 2>&1 <<< '#include <format>'; then
        export CXX="$toolchain-g++" CC="${CC:-$toolchain-gcc}"
        if [[ -f /usr/include/elfutils/libdwfl.h ]]; then export CPATH="${CPATH:+$CPATH:}/usr/include"; fi
    fi
    DG_SKIP_BUILD=0 DG_USE_LOCAL_VERSION=0 "$python" setup.py build_ext --inplace
}

prepare_extension() {
    load_env
    exec 9>"$logs/.build.lock"
    if [[ $skip_build == 1 ]]; then
        flock -s 9
        echo "SKIP_BUILD=1: loading the existing native extension from $repo/deep_gemm"
    else
        flock 9
        build_extension
    fi
    "$python" -c 'import pathlib,deep_gemm; p=pathlib.Path(deep_gemm._C.__file__).resolve(); assert p.parent == pathlib.Path.cwd()/"deep_gemm", p; print(p)' || {
        echo "Could not load _C from $repo/deep_gemm. Use SKIP_BUILD=0 to build it on node0." >&2
        return 1
    }
}

worker() {
    local node=$1 ts=$2
    [[ $node =~ ^[0-7]$ && $ts =~ ^[a-zA-Z0-9_-]+$ ]] || return 2
    load_env
    export MASTER_ADDR="${nodes[0]}" WORLD_SIZE=8 RANK="$node"
    export DG_HCCL_LAYER=hybrid HCCL_OP_EXPANSION_MODE=AIV HCCL_CONNECT_TIMEOUT=1200
    export DG_JIT_CACHE_DIR=/tmp/dg_jit_cache_ep64 EP_DISABLE_BARRIER_PROFILING=0
    mkdir -p "$DG_JIT_CACHE_DIR"
    local header=/usr/include/c++/12/bits/stl_pair.h shim=/tmp/dg_stdlib_shim tmp
    if [[ -f $header ]]; then
        mkdir -p "$shim/bits"
        tmp=$(mktemp "$shim/bits/.stl_pair.XXXXXXXX")
        sed 's/pair\& operator=(const pair\&) = delete;/\/\/ patched for bisheng c++20/' "$header" > "$tmp"
        chmod 644 "$tmp"
        mv -f "$tmp" "$shim/bits/stl_pair.h"
        export CPLUS_INCLUDE_PATH="$shim${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
    fi

    local mode tag="node${node}_${ts}" dir="$logs/$ts" opt logfile
    local -a options
    mkdir -p "$dir"
    for mode in bf16 mxfp8; do
        opt=0
        if [[ $mode == mxfp8 ]]; then sleep 5; opt=1; fi
        export MASTER_PORT=$((base_port + opt)) DG_MEGA_MOE_LL_COMBINE="$mode" DG_LL_FP8_COMBINE="$opt"
        export DG_LL_COMBINE_PROFILE_SYNC="$sync"
        options=(--num-processes 8 --hidden 5120 --intermediate-hidden 2304 --num-experts 384
                 --num-topk 6 --num-shared-experts 1 --activation-clamp 10 --low-latency 1 --skip-baseline
                 --routing "$routing" --num-tokens "${batches[@]}" --output-tag "$tag"
                 --samples-dir "$dir/${mode}_samples_$tag")
        if [[ $timer == 1 ]]; then options+=(--timer-dir "$dir/${mode}_timer_$tag"); fi
        logfile="$dir/${mode}_$tag.log"
        if [[ $node == 0 ]]; then
            "$python" -u tests/test_mega_moe.py "${options[@]}" 2>&1 | tee "$logfile"
        else
            "$python" -u tests/test_mega_moe.py "${options[@]}" > "$logfile" 2>&1
        fi
    done
}

summarize() {
    local ts=$1
    "$python" - "$logs/$ts" "$ts" "${batches[@]}" <<'PY'
from pathlib import Path
import math
import re
import sys

directory, ts, *batch_args = sys.argv[1:]
batches = [int(x) for x in batch_args]
results = {}
for mode in ('bf16', 'mxfp8'):
    path = Path(directory) / f'{mode}_node0_{ts}.log'
    rows, batch = {}, None
    with path.open() as stream:
        for line in stream:
            case = re.search(r'\btokens=\s*(\d+)', line)
            if case:
                batch = int(case[1])
            stats = re.search(r'\brank mean=([\d.]+) us range=([\d.]+) us', line)
            if stats:
                if batch is None or batch in rows:
                    raise ValueError(f'Unexpected result in {path}: {line.strip()}')
                mean, spread = map(float, stats.groups())
                if not (math.isfinite(mean) and mean > 0 and math.isfinite(spread) and spread >= 0):
                    raise ValueError(f'Invalid durations in {path}')
                rows[batch] = mean, spread
                batch = None
    if set(rows) != set(batches):
        raise ValueError(f'{path}: expected batches {batches}, found {sorted(rows)}')
    results[mode] = rows

print('BS    BF16 mean/us   range/us    MXFP8 mean/us   range/us    mean speedup')
for bs in batches:
    b, br = results['bf16'][bs]
    m, mr = results['mxfp8'][bs]
    print(f'{bs:4d} {b:14.3f} {br:10.3f} {m:16.3f} {mr:10.3f} {b/m:14.3f}x')
PY
}

[[ $skip_build =~ ^[01]$ ]] || { echo 'SKIP_BUILD must be 0 or 1' >&2; exit 2; }
case ${1:-} in
    --build) prepare_extension; exit ;;
    --worker) worker "$2" "$3"; exit ;;
    --summary) summarize "$2"; exit ;;
    '') ;;
    *) echo "Usage: bash $0" >&2; exit 2 ;;
esac
[[ $base_port =~ ^[1-9][0-9]{0,4}$ && $base_port -lt 65535 && $timer =~ ^[01]$ && $sync =~ ^[01]$ ]] || exit 2
ts=$(date +%Y%m%d_%H%M%S_%N)
mkdir -p "$logs"
mkdir "$logs/$ts"
echo "EP64 logs: $logs/$ts"
run_container 0 --build 2>&1 | tee "$logs/$ts/build_node0_$ts.log"
pids=()
for node in "${!nodes[@]}"; do
    if [[ $node == 0 ]]; then
        run_container "$node" --worker "$node" "$ts" &
    else
        run_container "$node" --worker "$node" "$ts" > "$logs/$ts/worker_node${node}_$ts.log" 2>&1 &
    fi
    pids+=("$!")
done
failed=0
for node in "${!pids[@]}"; do
    if ! wait "${pids[node]}"; then
        echo "Worker node$node (${nodes[node]}) failed; see $logs/$ts" >&2
        failed=1
    fi
done
(( failed == 0 )) || exit 1
run_container 0 --summary "$ts" | tee "$logs/$ts/summary_node0_$ts.log"
