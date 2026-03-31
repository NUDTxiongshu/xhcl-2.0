#!/bin/bash

set -e

CURRENT_DIR=$(cd $(dirname $0); pwd)

IFS=:
for first_file in $CURRENT_DIR/../build/bin/unit_test
do
  #echo "$first_file"
  for second_file in $first_file/*
  do
    #echo "$second_file"
    for last_bin in $second_file/*
    do
      if [ -x $last_bin ]
      then
        #echo "   $last_bin"
        if "$last_bin"; then
          echo "TEST PASS"
        else
          echo "TEST NG"
          exit 1
        fi
      fi
    done
  done
done

echo "=========TEST END !!!==========="
#for i in {1}
# do
#   echo "=========loop $i=========="
#   ${CURRENT_DIR}/../build/bin/unit_test/activation && \
#   ${CURRENT_DIR}/../build/bin/unit_test/dropout && \
#   ${CURRENT_DIR}/../build/bin/unit_test/gemm && \
#   ${CURRENT_DIR}/../build/bin/unit_test/mean && \
#   ${CURRENT_DIR}/../build/bin/unit_test/rsub && \
#   ${CURRENT_DIR}/../build/bin/unit_test/clamp && \
#   ${CURRENT_DIR}/../build/bin/unit_test/elementwise && \
#   ${CURRENT_DIR}/../build/bin/unit_test/linear && \
#   ${CURRENT_DIR}/../build/bin/unit_test/normalization && \
#   ${CURRENT_DIR}/../build/bin/unit_test/softmax && \
#   ${CURRENT_DIR}/../build/bin/unit_test/fusion && \
#   ${CURRENT_DIR}/../build/bin/unit_test/fill && \
#   ${CURRENT_DIR}/../build/bin/unit_test/ones && \
#   ${CURRENT_DIR}/../build/bin/unit_test/zeros && \
#   ${CURRENT_DIR}/../build/bin/unit_test/full && \
#   ${CURRENT_DIR}/../build/bin/unit_test/copy
# done


