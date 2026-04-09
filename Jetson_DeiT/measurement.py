"""
this file should not be run on HPC, but on host PC that is connected to the Jetson Orin Nano
Other files are intended to be executed using the HPC 


"""

import time
import numpy as np
import onnxruntime as ort
import threading
from jtop import jtop


# Configuration
#MODEL_PATH = "Jetson_DeiT/Saved_Model/deit_small_model.onnx"
MODEL_PATH = "Jetson_DeiT/Saved_Model/deit_base_model.onnx"
WARMUP_ITERATIONS = 20
INFERENCE_ITERATIONS = 100
INPUT_SHAPE = (1, 3, 224, 224)  # ImageNet input size 

# Global variables for the power monitoring thread
power_readings = []
is_benchmarking = False

# power monitoring 
def monitor_power():
    """Runs in the background to poll the INA3221 sensor via jtop."""
    global power_readings, is_benchmarking
    
    with jtop() as jetson:
        while jetson.ok() and is_benchmarking:
            
            total_power_mw = jetson.power['tot']['power']
            power_readings.append(total_power_mw / 1000.0)
            time.sleep(0.05)  # every 50ms

#main loop
def main():
    global is_benchmarking, power_readings

    print(f"\n--- Starting Benchmark for {MODEL_PATH} ---")
    
    # 1. Initialize ONNX Runtime with CUDA 
    print("Loading model to GPU...")
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session = ort.InferenceSession(MODEL_PATH, providers=providers)
    
    # Get the input name from the model
    input_name = session.get_inputs()[0].name
    
    # Create dummy data 
    # Using float32 (standard for ONNX models)
    dummy_input = np.random.randn(*INPUT_SHAPE).astype(np.float32)

    # 2. Warm-up 
    print(f"Executing {WARMUP_ITERATIONS} warm-up iterations...")
    for _ in range(WARMUP_ITERATIONS):
        session.run(None, {input_name: dummy_input})
        
    print("Warm-up complete. Hardware stabilized.\n")

    # 3. Start Power Monitoring 
    is_benchmarking = True
    power_thread = threading.Thread(target=monitor_power)
    power_thread.start()

    # 4. Inference
    print(f"Executing {INFERENCE_ITERATIONS} active inference iterations...")
    latency_records = []
    
    for _ in range(INFERENCE_ITERATIONS):
        start_time = time.perf_counter()
        
        # Execute the model
        session.run(None, {input_name: dummy_input})
        
        end_time = time.perf_counter()
        
        # Calculate latency in ms
        latency_records.append((end_time - start_time) * 1000.0)

    # Stop Power Monitoring
    is_benchmarking = False
    power_thread.join()


    # Data process & output
    avg_latency = np.mean(latency_records)
    min_latency = np.min(latency_records)
    max_latency = np.max(latency_records)
    
    avg_power = np.mean(power_readings) if power_readings else 0
    peak_power = np.max(power_readings) if power_readings else 0

    print("            BENCHMARK RESULTS             ")
    print(f"Model:           {MODEL_PATH}")
    print(f"Resolution:      {INPUT_SHAPE}")
    print(f"Avg Latency:     {avg_latency:.2f} ms")
    print(f"Min Latency:     {min_latency:.2f} ms")
    print(f"Max Latency:     {max_latency:.2f} ms")
    print(f"Avg Total Power: {avg_power:.2f} W")
    print(f"Peak Total Power:{peak_power:.2f} W")

if __name__ == "__main__":
    main()