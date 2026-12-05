#!/bin/bash
# Run a command bound to the NUMA node that NUMA_NODES (comma list) assigns to this rank's LOCAL_RANK.
set -euo pipefail
IFS=, read -ra NODES <<<"$NUMA_NODES"
node="${NODES[$LOCAL_RANK]}"
exec numactl --cpunodebind="$node" --membind="$node" "$@"
