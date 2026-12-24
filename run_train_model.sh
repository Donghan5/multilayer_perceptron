#!/bin/bash
# Split the data, train and predict. Usage: ./run_train_model.sh [adam|sgd]
set -e

python split.py data.csv
python main.py --solver "${1:-adam}"
python predict.py
