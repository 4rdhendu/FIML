# FIML (ICRA 2021): Fast Few-Shot Classification by Few-Iteration Meta-Learning.
# Replication image: PyTorch 2.5 / CUDA 12.4; fixes applied at build time by docker/patch_fiml.py.
#
# Build:
#   docker build -t osrr/4rdhendu__fiml:demo .
# Data (CIFAR-FS pickles from MetaOptNet, 167 MB; public Google Drive):
#   pip install gdown && docker/fetch_cifar_fs.sh <data>/CIFAR_FS
# Smoke demo (6 epochs x 30 batches, ~4 min on a laptop GPU):
#   docker run --rm --gpus all --shm-size 8g -v <data>/CIFAR_FS:/data/CIFAR_FS:ro osrr/4rdhendu__fiml:demo
# Reduced meta-training used in the replication (FIML + ProtoNet baseline):
#   docker run --rm --gpus all --shm-size 8g -v <data>/CIFAR_FS:/data/CIFAR_FS:ro -v <out>:/out \
#     -e EPOCHS=12 -e BATCHES=250 -e VAL_EPISODES=500 -e TEST_EPISODES=1000 -e OUT_DIR=/out -e VARIANTS="fiml fiml_notrans protonet" \
#     osrr/4rdhendu__fiml:demo
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

RUN pip install --no-cache-dir torchnet==0.0.4 visdom h5py qpth==0.0.18 tqdm tensorboardX

COPY . /opt/fiml
RUN python /opt/fiml/docker/patch_fiml.py /opt/fiml \
    && useradd -m -u 1000 fiml && chown -R fiml /opt/fiml

ENV FIML_CIFAR_FS_DIR=/data/CIFAR_FS \
    FIML_FC100_DIR=/data/FC100 \
    PYTHONUNBUFFERED=1
WORKDIR /opt/fiml
USER fiml
CMD ["/opt/fiml/docker/run_demo.sh"]
