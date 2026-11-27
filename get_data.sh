#!/bin/sh
# Downloads the C. elegans connectome with predicted synapse signs (Fenyves et al. 2020).
mkdir -p data
curl -fL https://raw.githubusercontent.com/bank-fenyves/CeConn-SignPrediction/master/data.csv -o data/data.csv
