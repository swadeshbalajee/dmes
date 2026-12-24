#!/bin/bash
# Stage 1 check: expert specialisation matrix on development data (base + 3 experts x 3 dev domains)
source "$(dirname "$0")/env.sh"
for t in B1_math B2_code B3_med B0_base; do
  $PY -m dmes.run_eval --tag $t --split dev --domains math,code,med --bs 64
done
