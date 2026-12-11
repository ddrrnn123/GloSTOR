#!/bin/bash
# Third-party code at the commits used for the paper. Nothing is modified.
set -e
cd "$(dirname "$0")/.."; mkdir -p third_party
fetch() {  # name url commit
  [ -d "third_party/$1/.git" ] || git clone -q "$2" "third_party/$1"
  git -C "third_party/$1" checkout -q "$3" && echo "$1 at $3"
}
fetch Omni-Seg https://github.com/ddrrnn123/Omni-Seg.git fcf72ccbaf70fb3e858f60816dfcd1ca173a3fc3
fetch accelerated_features https://github.com/verlab/accelerated_features.git e92685f57f8318b18725c5c8c0bd28c7fe188d9a
