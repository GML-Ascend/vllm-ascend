#!/usr/bin/env bash
set -e
cd /workspace/ops-transformer-cann91
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh >/dev/null 2>&1 || true

if [ -d build ] && [ ! -d build_mc2_bak ]; then
  mv build build_mc2_bak
fi

restore_build() {
  if [ -d /workspace/ops-transformer-cann91/build_mc2_bak ]; then
    rm -rf /workspace/ops-transformer-cann91/build_rkda_b2v5
    if [ -d /workspace/ops-transformer-cann91/build ]; then
      mv /workspace/ops-transformer-cann91/build /workspace/ops-transformer-cann91/build_rkda_b2v5
    fi
    mv /workspace/ops-transformer-cann91/build_mc2_bak /workspace/ops-transformer-cann91/build
  fi
}
trap restore_build EXIT

bash build.sh --pkg --soc=ascend910_93 --vendor_name=rkda_opt_transformer --ops=recurrent_kda -j16 > /workspace/ops-transformer-cann91/.run_c91/build_rkda_b2v5.log 2>&1

RUN_PKG=$(ls -t /workspace/ops-transformer-cann91/build_out/*rkda_opt_transformer*linux-aarch64.run /workspace/ops-transformer-cann91/build/*rkda_opt_transformer*linux-aarch64.run /workspace/ops-transformer-cann91/build_out/*.run 2>/dev/null | head -n 1)
echo "RUN_PKG=$RUN_PKG"
rm -rf /workspace/ops-transformer-cann91/.run_c91/install_rkda_b2v5
mkdir -p /workspace/ops-transformer-cann91/.run_c91/install_rkda_b2v5
bash "$RUN_PKG" --install-path=/workspace/ops-transformer-cann91/.run_c91/install_rkda_b2v5 > /workspace/ops-transformer-cann91/.run_c91/install_rkda_b2v5.log 2>&1
echo "INSTALL_RKDA_B2V5_DONE"
ls -la /workspace/ops-transformer-cann91/.run_c91/install_rkda_b2v5/vendors/rkda_opt_transformer_transformer/op_api/lib/
