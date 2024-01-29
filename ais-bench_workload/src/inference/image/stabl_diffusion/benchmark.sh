#!/bin/bash
export CUR_PATH=$(cd "$(dirname "$0")";pwd)
export CODE_PATH=$CUR_PATH
export BASE_PATH=$(cd "$CUR_PATH/../";pwd)

. $CUR_PATH/common/log_util.sh
. $CUR_PATH/common/common.sh