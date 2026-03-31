#!/bin/bash

set -e

CURRENT_DIR=$(
  cd $(dirname $0)
  pwd
)

IFS=:
for first_file in $CURRENT_DIR/../build/bin/test_module; do
  #echo "$first_file"
  for last_bin in $second_file/*; do
    if [ -x $last_bin ]; then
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

echo "=========TEST END !!!==========="
