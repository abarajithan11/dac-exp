from sklearn.model_selection import train_test_split
from hls4ml.utils import config
import numpy as np
import pprint
seed = 0

import tensorflow as tf

import os
import shutil
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l1
from tensorflow.keras.initializers import RandomUniform
from qkeras.qlayers import QDense, QActivation
from qkeras.quantizers import quantized_bits, quantized_relu

import hls4ml

def run_single_layer(n_in, n_out, bits, int_bits, reuse_factor):
    #os.environ['PATH'] += os.pathsep + '/tools/Xilinx/Vivado/2020.1/bin'
    os.environ['PATH'] += os.pathsep + '/tools/Xilinx/Vitis_HLS/2024.1/bin'
    np.random.seed(seed)
    tf.random.set_seed(seed)

    IN_SIZE = n_in
    OUT_SIZE = n_out
    BITS = bits
    INT = int_bits
    REUSE_FACTOR = reuse_factor

    proj_name = 'dense_in%d_out%d_<%d,%d>_reuse_%d' % (IN_SIZE, OUT_SIZE, BITS, INT, REUSE_FACTOR) 
    output_dir = 'dense_prj/'+proj_name
    result_dir = 'dense_result/'+proj_name


    model = Sequential()
    model.add(
        QDense(
            OUT_SIZE,
            input_shape=(IN_SIZE,),
            name='fc1',
            kernel_quantizer=quantized_bits(BITS, INT, alpha=1),
            bias_quantizer=quantized_bits(2*BITS, 2*INT, alpha=1),
            kernel_initializer=RandomUniform(minval=-1, maxval=1, seed=42),
            bias_initializer=RandomUniform(minval=-1, maxval=1, seed=56),
        )
    )
    model.add(QActivation(quantized_relu(BITS, INT), name='relu1'))    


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
        part='xcvc1902-vsva2197-2MP-e-S',
        clock_period=10,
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


if __name__ == "__main__":
    run_single_layer(n_in=32, n_out=64, bits=8, int_bits=4, reuse_factor=1)



