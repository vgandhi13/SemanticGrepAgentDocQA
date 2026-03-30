#!/bin/bash
PIP=/project/pi_dagarwal_umass_edu/project_22/vgandhi/conda/envs/arag/bin/pip
$PIP install -e '.[full]'
$PIP install torch --index-url https://download.pytorch.org/whl/cu121
echo "Install done"
