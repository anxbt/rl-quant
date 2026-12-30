FROM pytorch/pytorch:2.11.0-cuda13.0-cudnn9-runtime

WORKDIR /workspace
ENV HF_HOME=/cache/hf
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY env/ ./env/

# Two-Process, Data-Only Artifact RLVR Execution Modes:
#
# 1. Single-container two-process (default):
#    Parent process (env.grade) spawns untrusted child (env.sandbox_worker)
#    with a SIGKILL watchdog, then loads ONLY artifact.safetensors + manifest.json
#    in Process 2 (zero agent code executed in grader):
#      docker run --gpus all -v /cache/hf:/cache/hf rl-quant \
#        --task olmoe_mxfp4_g32_base --pipeline /path/to/pipeline.py
#
# 2. Two-container split (strictest isolation):
#    Container 1 (untrusted, no network): runs env.sandbox_worker to produce
#    artifact.safetensors + manifest.json into a shared volume:
#      docker run --gpus all --network none -v /tmp/art:/artifact rl-quant \
#        -m env.sandbox_worker --task olmoe_mxfp4_g32_base --pipeline /path/to/pipeline.py --out /artifact
#    Container 2 (trusted, read-only artifact mount): runs env.grade --artifact-dir:
#      docker run --gpus all -v /tmp/art:/artifact:ro -v /cache/hf:/cache/hf rl-quant \
#        --task olmoe_mxfp4_g32_base --artifact-dir /artifact

ENTRYPOINT ["python", "-m", "env.grade"]
