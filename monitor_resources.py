"""Resource monitoring helper for training.

Run this script in a separate terminal while training to monitor GPU/CPU usage.

Usage:
    python monitor_resources.py
"""
import time
import psutil
import sys

def get_gpu_info():
    """Try to get GPU memory info if available."""
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            return f"GPU(s) detected: {len(gpus)}"
        else:
            return "No GPU detected"
    except:
        return "TensorFlow not available"

def monitor_resources(interval=2.0):
    """Monitor CPU, RAM and provide GPU info."""
    print("\n" + "="*60)
    print("HOTSPOT Training Resource Monitor")
    print("="*60)
    print(f"\n{get_gpu_info()}\n")
    print("Press Ctrl+C to stop monitoring\n")
    print("-"*60)
    
    try:
        while True:
            # CPU usage
            cpu_percent = psutil.cpu_percent(interval=1)
            
            # RAM usage
            ram = psutil.virtual_memory()
            ram_used_gb = ram.used / (1024**3)
            ram_total_gb = ram.total / (1024**3)
            ram_percent = ram.percent
            
            # Print stats
            print(f"\rCPU: {cpu_percent:5.1f}% | "
                  f"RAM: {ram_used_gb:5.2f}/{ram_total_gb:.2f} GB ({ram_percent:.1f}%) | "
                  f"Available: {ram.available / (1024**3):.2f} GB", 
                  end="", flush=True)
            
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped.")
        sys.exit(0)

if __name__ == "__main__":
    print("\nNote: For GPU monitoring, use 'nvidia-smi' command in another terminal")
    print("      (nvidia-smi -l 2  for continuous monitoring every 2 seconds)\n")
    monitor_resources()
