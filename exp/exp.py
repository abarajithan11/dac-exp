import numpy as np
import pprint
import time
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import shutil
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.initializers import RandomUniform
from qkeras.qlayers import QDense, QActivation
from qkeras.quantizers import quantized_bits, quantized_relu

import hls4ml

def run_dense_model(NUM_LAYERS, IN_SIZE, OUT_SIZE, BITS, INT, REUSE_FACTOR, PART, CLK_PERIOD):
    seed = 0
    np.random.seed(seed)
    tf.random.set_seed(seed)

    proj_name = f'dense_in({IN_SIZE})_out({OUT_SIZE})[{BITS},{INT}]_reuse({REUSE_FACTOR})_layers({NUM_LAYERS})_part({PART})_clk({CLK_PERIOD})'
    output_dir = 'dense_prj/'+proj_name
    result_dir = 'dense_result/'+proj_name

    model = Sequential()

    for i in range(NUM_LAYERS):
        '''
        Alternate between (IN,OUT) and (OUT,IN) layer sizes to keep the layer MACs same
        '''
        layer_in_size, layer_out_size = (IN_SIZE, OUT_SIZE) if i%2==0 else (OUT_SIZE, IN_SIZE)
        model.add(
            QDense(
                layer_out_size,
                input_shape=(layer_in_size,),
                name=f'fc{i}',
                kernel_quantizer=quantized_bits(BITS, INT, alpha=1),
                bias_quantizer=quantized_bits(2*BITS, 2*INT, alpha=1),
                kernel_initializer=RandomUniform(minval=-1, maxval=1, seed=42),
                bias_initializer=RandomUniform(minval=-1, maxval=1, seed=56),
            )
        )
        model.add(QActivation(quantized_relu(BITS, INT), name=f'relu{i}'))    


    config = hls4ml.utils.config_from_keras_model(model, granularity='Model', backend='VivadoAccelerator')
    config['Model']['ReuseFactor'] = REUSE_FACTOR
    config['Model']['Precision'] = 'ap_fixed<%d,%d>' % (BITS, INT+1)
    print("-----------------------------------")
    pprint.pprint(config, sort_dicts=False)
    print("-----------------------------------")

    hls_model = hls4ml.converters.convert_from_keras_model(
        model, 
        hls_config=config, 
        backend='Vitis', 
        output_dir=output_dir, 
        part=PART,
        clock_period=CLK_PERIOD,
        Strategy='Resource',
        io_type='io_stream',
        interface="axi_stream",
        input_type='double',
        output_type='double'
    )
    hls_model.compile()

    hls_model.build(csim=False, synth=True, vsynth=True)
    hls4ml.report.read_vivado_report(output_dir)

    # Copy the reports
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
    
    shutil.copy(output_dir+'/myproject_prj/solution1/syn/report/myproject_csynth.rpt', result_dir+'/'+proj_name+'_csynth.rpt')
    shutil.copy(output_dir+'/vivado_synth.rpt', result_dir+'/'+proj_name+'_vsynth.rpt')        


def time_block(fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    dt = time.perf_counter() - t0

    h = int(dt // 3600)
    m = int((dt % 3600) // 60)
    s = dt % 60

    print(f"{fn.__name__} took {dt*1e3:.2f} ms = {h}h {m:02d}m {s:06.3f}s")
    return out, dt


if __name__ == "__main__":
    out, dt = time_block(
        run_dense_model, 
        NUM_LAYERS=10, 
        IN_SIZE=64, 
        OUT_SIZE=64, 
        BITS=8, 
        INT=0, 
        REUSE_FACTOR=16,
        PART = 'xcve2802-vsvh1760-2MP-e-S',
        # PART = 'xczu7ev-ffvc1156-2-e', # ZCU104
        CLK_PERIOD=5
        )



