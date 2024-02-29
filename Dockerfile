
# Build the image based on the official Python version 3.8 image
FROM python:3.8


WORKDIR /mnt/mydata
ENV PYTHONPATH="${PYTHONPATH}:/mnt/mydata/"
# ENV WANDB_API_KEY= INSERT YOUR WANDB KEY
# Our base image happens to be Debian-based, so it uses apt-get as its system package manager
# Use RUN to install Python packages (numpy and scipy) via pip, Python's package manager
RUN pip3 install xgboost wandb matplotlib numpy pandas scipy scikit-learn torch torchvision tqdm openpyxl

CMD ["python", "/mnt/mydata/NeSyAI4Cyber/DEC-DT/main.py", "--name", "cicids2017_v1", "--epoch", "500",  "--pre_epoch", "100"]

