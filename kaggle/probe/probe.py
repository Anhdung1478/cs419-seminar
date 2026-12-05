"""Tiny probe: which GPU does this accelerator give, and how fast does it start?"""
import subprocess

print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
