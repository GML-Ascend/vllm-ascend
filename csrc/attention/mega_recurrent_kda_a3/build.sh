#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"
src=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$src/../../../vllm_ascend"}
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$src"
read -r torch npu py abi < <(python3 - <<'PY'
import sysconfig,torch,importlib.util,pathlib
print(pathlib.Path(torch.__file__).parent, pathlib.Path(importlib.util.find_spec("torch_npu").origin).parent,sysconfig.get_path("include"),int(torch._C._GLIBCXX_USE_CXX11_ABI))
PY
)
bisheng -O3 -std=c++17 -x asc --npu-arch=dav-2201 -fPIC -shared mega.asc \
    -o "$out/libmega_kda_a3.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -ltiling_api -lplatform -lregister -lprofapi
g++ -std=c++17 -O2 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI="$abi" -I"$torch/include" \
    -I"$torch/include/torch/csrc/api/include" -I"$npu/include" -I"$npu/include/third_party/acl/inc" \
    -I"$ASCEND_HOME_PATH/include" -I"$py" binding.cpp expert_plan.cpp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -L"$out" -lmega_kda_a3 -L"$npu/lib" -ltorch_npu \
    -L"$torch/lib" -ltorch_cpu -ltorch -lc10 -Wl,-rpath,'$ORIGIN' -o "$out/libomok_a3.so"
