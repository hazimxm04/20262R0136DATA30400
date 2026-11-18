#!/bin/bash
# Run at the start of every notebook session:  source setup.sh
export HF_HOME=/home/ec2-user/SageMaker/hf
pip install -q bm25s PyStemmer sentence-transformers
