parallel --header : -j5 --colsep , \
  'python -c "
import os; os.environ.update({
  \"CUDA_VISIBLE_DEVICES\":\"-1\",
  \"TF_NUM_INTEROP_THREADS\":\"1\",
  \"TF_NUM_INTRAOP_THREADS\":\"1\",
  \"OMP_NUM_THREADS\":\"1\",
  \"OPENBLAS_NUM_THREADS\":\"1\",
  \"MKL_NUM_THREADS\":\"1\"
})
from dense_runner import run_dense_model
run_dense_model(NUM_LAYERS={NUM_LAYERS}, IN_SIZE={IN_SIZE}, OUT_SIZE={OUT_SIZE}, \
BITS=8, INT=0, REUSE_FACTOR={REUSE_FACTOR}, PART=\"xcve2802-vsvh1760-2MP-e-S\", CLK_PERIOD=5)
"' :::: params.csv