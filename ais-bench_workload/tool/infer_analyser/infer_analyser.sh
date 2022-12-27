#!/bin/bash
CUR_PATH=$(dirname $(readlink -f "$0"))

# 返回码
declare -i ret_ok=0
declare -i ret_run_failed=1

# common function

function check_command_exist()
{
    command=$1
    if type $command >/dev/null 2>&1; then
        return 0
    else
        return 1
    fi
}

check_python_package_is_install()
{
    local PYTHON_COMMAND=$1
    ${PYTHON_COMMAND} -c "import $2" >> /dev/null 2>&1
    ret=$?
    if [ $ret != 0 ]; then
        echo "python package:$1 not install"
        return 1
    fi
    return 0
}

get_infer_count_from_json()
{
    local file=$1
    cat ${file} | python3 -c 'import sys,json;s=json.load(sys.stdin);print(len(s["npu_compute_time_list"]));' 2>/dev/null
}

get_infer_pid_from_json()
{
    local file=$1
    cat ${file} | python3 -c 'import sys,json;s=json.load(sys.stdin);print(s.get("pid"));' 2>/dev/null
}

get_topk_array_from_json()
{
    local file=$1
    cat ${file} | python3 -c 'import sys,json;s=json.load(sys.stdin);sa = [ str(i) for i in s];print(" ".join(sa));' 2>/dev/null
}

get_infer_time_from_json()
{
    local file=$1
    local index=$2
    cat ${file} | python3 -c "import sys,json;s=json.load(sys.stdin);print(s[\"npu_compute_time_list\"][${index}]);" 2>/dev/null
}

# func 


check_args_valid()
{
    [ -f "$MODEL" ] || { echo "model:$MODEL not valid"; return 1; }
    return 0
}

check_env_valid()
{
    check_python_package_is_install ${PYTHON_COMMAND} "aclruntime" \
    || { echo "aclruntime package not install"; return $ret_run_failed;}

    check_python_package_is_install ${PYTHON_COMMAND} "ais_bench" \
    || { echo "ais_bench package not install"; return $ret_run_failed;}

    # set log level = info
    #export ASCEND_GLOBAL_LOG_LEVEL=1
}

get_infer_cmd()
{
    local tool=$1
    if [ "${tool}" == "msame" ]; then
        infer_cmd="msame --model $MODEL --device $DEVICE --loop $LOOP"
        [ "$INPUT" != "" ] && { infer_cmd="$infer_cmd --input $INPUT"; }
        [ "$OUTPUT" != "" ] && { infer_cmd="$infer_cmd --output $OUTPUT"; }
    elif [ "${tool}" == "xacl" ]; then
        infer_cmd="xacl_fmk -m $MODEL -n $DEVICE -l $LOOP"
        [ "$INPUT" != "" ] && { infer_cmd="$infer_cmd -i $INPUT"; }
        [ "$OUTPUT" != "" ] && { infer_cmd="$infer_cmd -o $OUTPUT"; }
    else
        infer_cmd="$PYTHON_COMMAND -m ais_bench --model $MODEL \
        --device $DEVICE --loop $LOOP"
        [ "$INPUT" != "" ] && { infer_cmd="$infer_cmd --input $INPUT"; }
        [ "$OUTPUT" != "" ] && { infer_cmd="$infer_cmd --output $OUTPUT"; }
    fi
}

analyse_log()
{
    local tool=$1
    local base_path=$2
    local infer_log=$base_path/$tool.log
    local result_log=$base_path/result.log
    echo "<<<<<<< infer tools:$tool summary >>>>>>" >> $result_log
    if [ "${tool}" == "msame" ]; then
        cat $infer_log | grep 'first' >> $result_log
    elif [ "${tool}" == "xacl" ]; then
        cat $infer_log | grep 'average' >> $result_log
    else
        cat $infer_log | grep 'mean ' >> $result_log
    fi
}

run_infer()
{
    local tool=$1
    get_infer_cmd $tool

    $infer_cmd | tee -a $CACHE_PATH/$tool.log || { echo "msprof run failed"; return $ret_run_failed; }

    analyse_log $tool $CACHE_PATH/
}

main()
{
    while [ -n "$1" ]
do
  case "$1" in
    -m|--model)
        MODEL=$2
        shift
        ;;
    -p|--python_command)
        PYTHON_COMMAND=$2
        shift
        ;;
    -input|--input)
        INPUT=$2
        shift
        ;;
    -output|--output)
        OUTPUT=$2
        shift
        ;;
    -d|--device)
        DEVICE=${2}
        shift
        ;;
    -tool|--tool)
        TOOL=$2
        shift
        ;;
    -loop|--loop)
        LOOP=$2
        shift
        ;;
    -h|--help)
        echo_help;
        exit
        ;;
    *)
        echo "$1 is not an option, please use --help"
        exit 1
        ;;
  esac
  shift
done

    [ "$PYTHON_COMMAND" != "" ] || { PYTHON_COMMAND="python3.7";echo "set default pythoncmd:$PYTHON_COMMAND"; }
    [ "$LOOP" != "" ] || { LOOP="1";echo "set default LOOP:$LOOP"; }
    [ "$DEVICE" != "" ] || { DEVICE="0";echo "set default DEVICE:$DEVICE"; }
    [ "$TOOL" != "" ] || { TOOL="ais_bench";echo "set default TOOL:$TOOL"; }
    [ "$PROFILER" != "" ] || { PROFILER="false";echo "set default PROFILER:$PROFILER"; }

    CACHE_PATH=$CUR_PATH/cache
    [ ! -d $CACHE_PATH ] || rm -rf $CACHE_PATH
    mkdir -p $CACHE_PATH

    check_args_valid || { echo "check args not valid return"; return $ret_run_failed; }
    check_env_valid || { echo "check env not valid return"; return $ret_run_failed; }

    if [ $TOOL == "all" ]; then
        run_infer "msame" || { echo "run infer failed"; return $ret_run_failed; }
        run_infer "xacl" || { echo "run infer failed"; return $ret_run_failed; }
        run_infer "ais_bench" || { echo "run infer failed"; return $ret_run_failed; }
    else
        run_infer "${TOOL}" || { echo "run infer failed"; return $ret_run_failed; }
    fi

    cat $CACHE_PATH/result.log

    return $ret_ok
}

main "$@"
exit $?
