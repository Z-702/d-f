#!/usr/bin/env bash
set -euo pipefail
run=$1
subject=$2
workbench_root=/tmp/slf-workbench.iPufUMvP
export LD_LIBRARY_PATH="$workbench_root/usr/lib/x86_64-linux-gnu"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
wb="$workbench_root/usr/bin/wb_command"
msm="$run/bin/msm_ubuntu_v3"
base="/dataset/nfs_share01/CHCP_preprocessed/chcp_unzip/$subject/MNINonLinear"
out="$run/registrations/$subject"
mkdir -p "$out"
cd "$out"
exec 9>registration.lock
flock 9
if [[ -s registration_complete && -s registered.native.surf.gii ]]; then
    exit 0
fi
original="$base/Native/$subject.L.sphere.native.surf.gii"
fs="$base/Native/$subject.L.sphere.reg.reg_LR.native.surf.gii"
"$wb" -surface-affine-regression "$original" "$fs" init_affine.mat
"$wb" -surface-apply-affine "$original" init_affine.mat init_affine.surf.gii
"$wb" -surface-modify-sphere init_affine.surf.gii 100 init_sphere.surf.gii
LD_LIBRARY_PATH=/data01/software/fsl/lib "$msm" \
    --conf="$run/atlas/MSMSulcStrainFinalconf" --inmesh="$out/init_sphere.surf.gii" \
    --refmesh="$base/$subject.L.sphere.164k_fs_LR.surf.gii" \
    --indata="$base/Native/$subject.L.sulc.native.shape.gii" \
    --refdata="$base/$subject.L.refsulc.164k_fs_LR.shape.gii" \
    --out="$out/fit." --format=GIFTI --verbose > msm.log 2>&1
test -s fit.sphere.reg.surf.gii
cp fit.sphere.reg.surf.gii registered.native.surf.gii
"$wb" -set-structure registered.native.surf.gii CORTEX_LEFT
printf '%s\n' "$subject" > registration_complete
