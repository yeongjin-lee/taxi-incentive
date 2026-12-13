#!/bin/bash
# 세 모듈을 순서대로 실행하고 각 종료 상태를 출력한다. 하나라도 실패하면 멈춘다.
for step in module1_preprocessing/build_table.py module2_prediction/train_forecast.py module3_incentive/decide_incentive.py; do
  echo "$ python $step"
  python "$step"
  status=$?
  echo "종료 상태: $status"
  echo
  if [ $status -ne 0 ]; then exit $status; fi
done
