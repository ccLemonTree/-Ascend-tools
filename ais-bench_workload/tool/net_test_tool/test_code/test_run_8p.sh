#!/bin/bash
server_ip=$1
server_port=$2
node_id=$3
python3 -m ais_bench.ais_cl_bkd \
    -sip ${server_ip} \
    -spt ${server_port} \
    -rs 8 \
    -otk all_reduce_test \
    -nid ${node_id} \
    -p 8 \
    -b 8K \
    -e 64M \
    -f 2 \
    -d fp32 \
    -o sum
