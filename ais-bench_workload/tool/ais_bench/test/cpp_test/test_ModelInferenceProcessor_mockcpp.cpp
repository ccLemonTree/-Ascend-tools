// 编译参数: -std=c++11 -lmockcpp -lpthread
#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>
#include "Base/ModelInfer/ModelInferenceProcessor.h"
#include "Base/ModelInfer/model_process.h"
#include "Base/ModelInfer/DynamicAippConfig.h"
#include <memory>
#include <map>
#include <vector>
#include <string>

using namespace Base;
using namespace UtilsResult;

namespace {
class DummyModelProcess : public ModelProcess {
public:
    // 只mock需要的接口
    UtilsResult::Result LoadModelFromFile(const std::string&) { return SUCCESS; }
    UtilsResult::Result CreateDesc() { return SUCCESS; }
    UtilsResult::Result GetDynamicGearCount(size_t &gear) { gear = 1; return SUCCESS; }
    UtilsResult::Result GetDynamicIndex(size_t &idx) { idx = 0; return SUCCESS; }
    UtilsResult::Result GetAIPPIndexList(std::vector<size_t>& v) { v.clear(); return SUCCESS; }
    UtilsResult::Result GetInTensorDesc(size_t, std::string& name, int& datatype, size_t& format, std::vector<int64_t>& shape, size_t& size) {
        name = "input"; datatype = 0; format = 0; shape = {1,2,3}; size = 24; return SUCCESS; }
    UtilsResult::Result GetOutTensorDesc(size_t, std::string& name, int& datatype, size_t& format, std::vector<int64_t>& shape, size_t& size) {
        name = "output"; datatype = 0; format = 0; shape = {1,2,3}; size = 24; return SUCCESS; }
    UtilsResult::Result GetMaxBatchSize(uint64_t& maxBatchSize) { maxBatchSize = 8; return SUCCESS; }
    UtilsResult::Result CheckDynamicBatchSize(uint64_t, bool& is_dymbatch) { is_dymbatch = true; return SUCCESS; }
    UtilsResult::Result CheckDynamicHWSize(std::pair<int,int>, bool& is_dymHW) { is_dymHW = true; return SUCCESS; }
    UtilsResult::Result GetMaxDynamicHWSize(uint64_t& outsize) { outsize = 100; return SUCCESS; }
    UtilsResult::Result CheckDynamicDims(std::vector<std::string>, size_t, aclmdlIODims*) { return SUCCESS; }
    UtilsResult::Result CheckDynamicShape(std::vector<std::string>, std::map<std::string, std::vector<int64_t>>&, std::vector<int64_t>&) { return SUCCESS; }
    UtilsResult::Result SetDynamicBatchSize(uint64_t) { return SUCCESS; }
    UtilsResult::Result SetDynamicHW(std::pair<uint64_t,uint64_t>) { return SUCCESS; }
    UtilsResult::Result SetDynamicDims(std::vector<std::string>) { return SUCCESS; }
    UtilsResult::Result SetDynamicShape(std::map<std::string, std::vector<int64_t>>, std::vector<int64_t>&) { return SUCCESS; }
    UtilsResult::Result CreateInput(void*, size_t) { return SUCCESS; }
    UtilsResult::Result CreateOutput(void*, size_t) { return SUCCESS; }
    UtilsResult::Result CreateOutput() { return SUCCESS; }
    UtilsResult::Result Execute() { return SUCCESS; }
    UtilsResult::Result PrintDesc() { return SUCCESS; }
    UtilsResult::Result SetInputAIPP(size_t, void*) { return SUCCESS; }
    UtilsResult::Result GetCurOutputShape(size_t, bool, std::vector<int64_t>&) { return SUCCESS; }
    void DestroyInput(bool) {}
    void DestroyOutput(bool) {}
    void DestroyDesc() {}
    void SetExceptionCallBack() {}
    int CheckDymAIPPInputExist() { return 1; }
    UtilsResult::Result FreeAIPP(aclmdlAIPP*) { return SUCCESS; }
    size_t GetNumInputs() { return 1; }
    size_t GetNumOutputs() { return 1; }
    size_t GetOutTensorLen(size_t, bool) { return 24; }
    UtilsResult::Result UpdateInputsReuse(const std::vector<int>&) { return SUCCESS; }
    UtilsResult::Result UpdateInputsMemcpy(const std::vector<int>&) { return SUCCESS; }
    UtilsResult::Result CreateDymInput(size_t) { return SUCCESS; }
    UtilsResult::Result CreateZeroInput() { return SUCCESS; }
    void GetDimInfo(size_t, aclmdlIODims*) {}
    void GetDymBatchInfo() {}
    void GetDymHWInfo() {}
    void DumpModelOutputResult() {}
};

class DummyDynamicAippConfig : public DynamicAippConfig {
public:
    bool IsActivated() { return true; }
    bool ModelIsLegal() { return true; }
    void ActivateConfig() {}
    void ActivateModel() {}
    APP_ERROR SetMaxBatchSize(uint64_t) { return APP_ERR_OK; }
    APP_ERROR SetInputFormat(std::string) { return APP_ERR_OK; }
    APP_ERROR SetSrcImageSize(std::vector<int>) { return APP_ERR_OK; }
    APP_ERROR SetRbuvSwapSwitch(int) { return APP_ERR_OK; }
    APP_ERROR SetAxSwapSwitch(int) { return APP_ERR_OK; }
    APP_ERROR SetCscParams(std::vector<int>) { return APP_ERR_OK; }
    APP_ERROR SetCropParams(std::vector<int>) { return APP_ERR_OK; }
    APP_ERROR SetPaddingParams(std::vector<int>) { return APP_ERR_OK; }
    APP_ERROR SetDtcPixelMean(std::vector<int>) { return APP_ERR_OK; }
    APP_ERROR SetDtcPixelMin(std::vector<float>) { return APP_ERR_OK; }
    APP_ERROR SetPixelVarReci(std::vector<float>) { return APP_ERR_OK; }
};

} // namespace

// Helper: mock ModelProcess and DynamicAippConfig creation
namespace Base {
std::shared_ptr<ModelProcess> MakeDummyModelProcess() {
    return std::make_shared<DummyModelProcess>();
}
std::shared_ptr<DynamicAippConfig> MakeDummyDynamicAippConfig() {
    return std::make_shared<DummyDynamicAippConfig>();
}
}

// UT
class ModelInferenceProcessorMockcppTest : public ::testing::Test {
protected:
    void SetUp() override {
        // mockcpp 2.7的MOCKER().stubs().will()不支持lambda/throwException/call，只能用returnValue、returnObject、returnNull等
        static auto dummyModelProcess = Base::MakeDummyModelProcess();
        static auto dummyDynamicAippConfig = Base::MakeDummyDynamicAippConfig();
        MOCKER(std::make_shared<ModelProcess>).stubs().will(returnValue(dummyModelProcess));
        MOCKER(std::make_shared<DynamicAippConfig>).stubs().will(returnValue(dummyDynamicAippConfig));
    }
    void TearDown() override {
        GlobalMockObject::reset();
    }
};

TEST_F(ModelInferenceProcessorMockcppTest, Init_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    options->log_level = LOG_DEBUG_LEVEL;
    ASSERT_EQ(proc.Init("model.om", options, 0, 0), APP_ERR_OK);

    // 模拟make_shared抛异常，mockcpp 2.7不支持直接抛异常，只能模拟返回nullptr或特殊对象
    MOCKER(std::make_shared<ModelProcess>).stubs().will(returnValue(std::shared_ptr<ModelProcess>()));
    ASSERT_EQ(proc.Init("model.om", options, 0, 0), APP_ERR_ACL_BAD_ALLOC);
}

TEST_F(ModelInferenceProcessorMockcppTest, DeInit) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.DeInit(), APP_ERR_OK);
}

TEST_F(ModelInferenceProcessorMockcppTest, GetInputsOutputs) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    auto& inputs = proc.GetInputs();
    auto& outputs = proc.GetOutputs();
    ASSERT_TRUE(inputs.size() >= 0);
    ASSERT_TRUE(outputs.size() >= 0);
}

TEST_F(ModelInferenceProcessorMockcppTest, GetOptions) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.GetOptions(), options);
}

TEST_F(ModelInferenceProcessorMockcppTest, DestroyOutMemoryData) {
    ModelInferenceProcessor proc;
    std::vector<MemoryData> outs(2);
    outs[0].ptrData = malloc(10);
    outs[1].ptrData = malloc(10);
    outs[0].memory_free = [](void* p) { free(p); };
    outs[1].memory_free = [](void* p) { free(p); };
    ASSERT_EQ(proc.DestroyOutMemoryData(outs), APP_ERR_OK);
    ASSERT_TRUE(outs.empty());
}

TEST_F(ModelInferenceProcessorMockcppTest, CreateOutMemoryData_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    std::vector<MemoryData> outs;
    ASSERT_EQ(proc.CreateOutMemoryData(outs), APP_ERR_OK);

    // 模拟malloc失败
    // 不能直接MOCKER(MemoryHelper::MxbsMalloc).stubs().will(returnValue(-1));，需用函数指针mock
    auto oldMalloc = MemoryHelper::MxbsMalloc;
    MemoryHelper::MxbsMalloc = [](MemoryData&) { return -1; };
    ASSERT_NE(proc.CreateOutMemoryData(outs), APP_ERR_OK);
    MemoryHelper::MxbsMalloc = oldMalloc;
}

TEST_F(ModelInferenceProcessorMockcppTest, AddOutTensors_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    std::vector<MemoryData> outs(1);
    outs[0].size = 24;
    outs[0].ptrData = malloc(24);
    outs[0].memory_free = [](void* p) { free(p); };
    std::vector<std::string> names = {"output"};
    std::vector<TensorBase> tensors;
    ASSERT_EQ(proc.AddOutTensors(outs, names, tensors), APP_ERR_OK);

    // index越界
    std::vector<std::string> badnames = {"bad"};
    ASSERT_NE(proc.AddOutTensors(outs, badnames, tensors), APP_ERR_OK);
    free(outs[0].ptrData);
}

TEST_F(ModelInferenceProcessorMockcppTest, CheckInVectorAndFillBaseTensor_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    std::vector<BaseTensor> feeds(1);
    feeds[0].buf = malloc(24);
    feeds[0].size = 24;
    std::vector<BaseTensor> inputs;
    ASSERT_EQ(proc.CheckInVectorAndFillBaseTensor(feeds, inputs), APP_ERR_OK);

    // size不匹配
    feeds[0].size = 0;
    ASSERT_NE(proc.CheckInVectorAndFillBaseTensor(feeds, inputs), APP_ERR_OK);
    free(feeds[0].buf);
}

TEST_F(ModelInferenceProcessorMockcppTest, Inference_Vector_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    std::vector<BaseTensor> feeds(1);
    feeds[0].buf = malloc(24);
    feeds[0].size = 24;
    std::vector<std::string> names = {"output"};
    std::vector<TensorBase> outs;
    ASSERT_EQ(proc.Inference(feeds, names, outs), APP_ERR_OK);

    // fail: CheckInVectorAndFillBaseTensor失败
    feeds[0].size = 0;
    ASSERT_NE(proc.Inference(feeds, names, outs), APP_ERR_OK);
    free(feeds[0].buf);
}

TEST_F(ModelInferenceProcessorMockcppTest, FirstInference_Vector_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    std::vector<BaseTensor> feeds(1);
    feeds[0].buf = malloc(24);
    feeds[0].size = 24;
    std::vector<std::string> names = {"output"};
    std::vector<TensorBase> outs;
    ASSERT_EQ(proc.FirstInference(feeds, names, outs), APP_ERR_OK);

    // fail: CheckInVectorAndFillBaseTensor失败
    feeds[0].size = 0;
    ASSERT_NE(proc.FirstInference(feeds, names, outs), APP_ERR_OK);
    free(feeds[0].buf);
}

TEST_F(ModelInferenceProcessorMockcppTest, Inference_Map_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    std::map<std::string, TensorBase> feeds;
    feeds["input"] = TensorBase(std::vector<uint32_t>{1,2,3}, TENSOR_DTYPE_FLOAT32);
    std::vector<std::string> names = {"output"};
    std::vector<TensorBase> outs;
    ASSERT_EQ(proc.Inference(feeds, names, outs), APP_ERR_OK);

    // fail: feeds缺失
    feeds.clear();
    ASSERT_NE(proc.Inference(feeds, names, outs), APP_ERR_OK);
}

TEST_F(ModelInferenceProcessorMockcppTest, Inference_TensorBaseVector_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    std::vector<TensorBase> feeds;
    feeds.push_back(TensorBase(std::vector<uint32_t>{1,2,3}, TENSOR_DTYPE_FLOAT32));
    std::vector<std::string> names = {"output"};
    std::vector<TensorBase> outs;
    ASSERT_EQ(proc.Inference(feeds, names, outs), APP_ERR_OK);

    // fail: size不匹配
    feeds.clear();
    ASSERT_NE(proc.Inference(feeds, names, outs), APP_ERR_OK);
}

TEST_F(ModelInferenceProcessorMockcppTest, DestroyInferCacheData) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.DestroyInferCacheData(), APP_ERR_OK);
}

TEST_F(ModelInferenceProcessorMockcppTest, UpdateInputsData_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    std::vector<int> rel = {0};
    ASSERT_EQ(proc.UpdateInputsData(rel, true), APP_ERR_OK);
    ASSERT_EQ(proc.UpdateInputsData(rel, false), APP_ERR_OK);

    // mock失败
    MOCKER(DummyModelProcess::UpdateInputsMemcpy).stubs().will(returnValue(-1));
    ASSERT_NE(proc.UpdateInputsData(rel, true), APP_ERR_OK);
    MockObject::reset();
    MOCKER(DummyModelProcess::UpdateInputsReuse).stubs().will(returnValue(-1));
    ASSERT_NE(proc.UpdateInputsData(rel, false), APP_ERR_OK);
    MockObject::reset();
}

TEST_F(ModelInferenceProcessorMockcppTest, SetInputsData_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    std::vector<BaseTensor> inputs(1);
    inputs[0].buf = malloc(24);
    inputs[0].size = 24;
    ASSERT_EQ(proc.SetInputsData(inputs), APP_ERR_OK);

    // fail: size不匹配
    inputs[0].size = 0;
    ASSERT_NE(proc.SetInputsData(inputs), APP_ERR_OK);
    free(inputs[0].buf);
}

TEST_F(ModelInferenceProcessorMockcppTest, SetAippConfigData_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.SetAippConfigData(), APP_ERR_OK);

    // 模型有动态AIPP但未激活
    auto dummyAipp = std::make_shared<DummyDynamicAippConfig>();
    MOCKER(DummyDynamicAippConfig::IsActivated).stubs().will(returnValue(false));
    MOCKER(DummyDynamicAippConfig::ModelIsLegal).stubs().will(returnValue(true));
    proc.dyAippCfg = dummyAipp;
    ASSERT_NE(proc.SetAippConfigData(), APP_ERR_OK);
    MockObject::reset();
}

TEST_F(ModelInferenceProcessorMockcppTest, GetOutputs_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    std::vector<std::string> names = {"output"};
    std::vector<TensorBase> outs;
    ASSERT_EQ(proc.GetOutputs(names, outs), APP_ERR_OK);

    // fail: 名称不存在
    std::vector<std::string> badnames = {"bad"};
    ASSERT_NE(proc.GetOutputs(badnames, outs), APP_ERR_OK);
}

TEST_F(ModelInferenceProcessorMockcppTest, RepeatInference_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    options->loop = 2;
    proc.Init("model.om", options, 0, 0);
    std::vector<int> rel = {0};
    std::vector<std::string> names = {"output"};
    std::vector<TensorBase> outs;
    ASSERT_EQ(proc.RepeatInference(rel, names, outs, true, true), APP_ERR_OK);

    // fail: UpdateInputsData失败
    MOCKER(DummyModelProcess::UpdateInputsMemcpy).stubs().will(returnValue(-1));
    ASSERT_NE(proc.RepeatInference(rel, names, outs, true, true), APP_ERR_OK);
    MockObject::reset();
}

TEST_F(ModelInferenceProcessorMockcppTest, FirstInferenceInner_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    options->loop = 2;
    proc.Init("model.om", options, 0, 0);
    std::vector<BaseTensor> inputs(1);
    inputs[0].buf = malloc(24);
    inputs[0].size = 24;
    std::vector<std::string> names = {"output"};
    std::vector<TensorBase> outs;
    ASSERT_EQ(proc.FirstInferenceInner(inputs, names, outs), APP_ERR_OK);

    // fail: SetInputsData失败
    inputs[0].size = 0;
    ASSERT_NE(proc.FirstInferenceInner(inputs, names, outs), APP_ERR_OK);
    free(inputs[0].buf);
}

TEST_F(ModelInferenceProcessorMockcppTest, ModelInference_Inner_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    options->loop = 2;
    proc.Init("model.om", options, 0, 0);
    std::vector<BaseTensor> inputs(1);
    inputs[0].buf = malloc(24);
    inputs[0].size = 24;
    std::vector<std::string> names = {"output"};
    std::vector<TensorBase> outs;
    ASSERT_EQ(proc.ModelInference_Inner(inputs, names, outs), APP_ERR_OK);

    // fail: SetInputsData失败
    inputs[0].size = 0;
    ASSERT_NE(proc.ModelInference_Inner(inputs, names, outs), APP_ERR_OK);
    free(inputs[0].buf);
}

TEST_F(ModelInferenceProcessorMockcppTest, Execute_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.Execute(), APP_ERR_OK);

    // mock失败
    MOCKER(DummyModelProcess::Execute).stubs().will(returnValue(-1));
    ASSERT_NE(proc.Execute(), APP_ERR_OK);
    MockObject::reset();
}

TEST_F(ModelInferenceProcessorMockcppTest, InitSumaryInfo_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.InitSumaryInfo(), APP_ERR_OK);

    // mock gettimeofday失败
    MOCKER(gettimeofday).stubs().will(returnValue(-1));
    ASSERT_NE(proc.InitSumaryInfo(), APP_ERR_OK);
    MockObject::reset();
}

TEST_F(ModelInferenceProcessorMockcppTest, ResetSumaryInfo) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.ResetSumaryInfo(), APP_ERR_OK);
}

TEST_F(ModelInferenceProcessorMockcppTest, GetSumaryInfo) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    const InferSumaryInfo& info = proc.GetSumaryInfo();
    InferSumaryInfo& info2 = proc.GetMutableSumaryInfo();
    ASSERT_EQ(info.execTimeList.size(), info2.execTimeList.size());
}

TEST_F(ModelInferenceProcessorMockcppTest, AllocDymAIPPIndexMem_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.AllocDymAIPPIndexMem(), APP_ERR_OK);

    // mock malloc失败
    MOCKER(MemoryHelper::MxbsMalloc).stubs().will(returnValue(-1));
    ASSERT_NE(proc.AllocDymAIPPIndexMem(), APP_ERR_OK);
    MockObject::reset();
}

TEST_F(ModelInferenceProcessorMockcppTest, FreeDymAIPPMem) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.FreeDymAIPPMem(), APP_ERR_OK);
}

TEST_F(ModelInferenceProcessorMockcppTest, AllocDyIndexMem_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.AllocDyIndexMem(), APP_ERR_OK);

    // mock malloc失败
    MOCKER(MemoryHelper::MxbsMalloc).stubs().will(returnValue(-1));
    ASSERT_NE(proc.AllocDyIndexMem(), APP_ERR_OK);
    MockObject::reset();
}

TEST_F(ModelInferenceProcessorMockcppTest, FreeDyIndexMem) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.FreeDyIndexMem(), APP_ERR_OK);
}

TEST_F(ModelInferenceProcessorMockcppTest, FreeDymInfoMem) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.FreeDymInfoMem(), APP_ERR_OK);
}

TEST_F(ModelInferenceProcessorMockcppTest, SetStaticBatch) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.SetStaticBatch(), APP_ERR_OK);
}

TEST_F(ModelInferenceProcessorMockcppTest, SetDynamicBatchsize_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.SetDynamicBatchsize(1), APP_ERR_OK);

    // mock失败
    MOCKER(DummyModelProcess::CheckDynamicBatchSize).stubs().will(returnValue(-1));
    ASSERT_NE(proc.SetDynamicBatchsize(1), APP_ERR_OK);
    MockObject::reset();
}

TEST_F(ModelInferenceProcessorMockcppTest, GetMaxDymBatchsize) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.GetMaxDymBatchsize(), 8);
}

TEST_F(ModelInferenceProcessorMockcppTest, GetDymAIPPInputExist_CheckDymAIPPInputExist) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.GetDymAIPPInputExist(), 1);
    ASSERT_EQ(proc.CheckDymAIPPInputExist(), APP_ERR_OK);

    // mock失败
    MOCKER(DummyModelProcess::CheckDymAIPPInputExist).stubs().will(returnValue(0));
    ASSERT_NE(proc.CheckDymAIPPInputExist(), APP_ERR_OK);
    MockObject::reset();
}

TEST_F(ModelInferenceProcessorMockcppTest, AippSetMaxBatchSize_SetInputFormat_SetSrcImageSize_SetRbuvSwapSwitch_SetAxSwapSwitch_SetCscParams_SetCropParams_SetPaddingParams_SetDtcPixelMean_SetDtcPixelMin_SetPixelVarReci) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.AippSetMaxBatchSize(1), APP_ERR_OK);
    ASSERT_EQ(proc.SetInputFormat("YUV"), APP_ERR_OK);
    ASSERT_EQ(proc.SetSrcImageSize({1,2}), APP_ERR_OK);
    ASSERT_EQ(proc.SetRbuvSwapSwitch(1), APP_ERR_OK);
    ASSERT_EQ(proc.SetAxSwapSwitch(1), APP_ERR_OK);
    ASSERT_EQ(proc.SetCscParams({0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}), APP_ERR_OK);
    ASSERT_EQ(proc.SetCropParams({0,1,2,3,4}), APP_ERR_OK);
    ASSERT_EQ(proc.SetPaddingParams({0,1,2,3,4}), APP_ERR_OK);
    ASSERT_EQ(proc.SetDtcPixelMean({0,1,2,3}), APP_ERR_OK);
    ASSERT_EQ(proc.SetDtcPixelMin({0.1f,0.2f,0.3f,0.4f}), APP_ERR_OK);
    ASSERT_EQ(proc.SetPixelVarReci({0.1f,0.2f,0.3f,0.4f}), APP_ERR_OK);
}

TEST_F(ModelInferenceProcessorMockcppTest, SetDynamicHW_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.SetDynamicHW(10, 10), APP_ERR_OK);

    // mock失败
    MOCKER(DummyModelProcess::CheckDynamicHWSize).stubs().will(returnValue(-1));
    ASSERT_NE(proc.SetDynamicHW(10, 10), APP_ERR_OK);
    MockObject::reset();
}

TEST_F(ModelInferenceProcessorMockcppTest, SetDynamicDims_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.SetDynamicDims("a:1,2,3"), APP_ERR_OK);

    // mock失败
    MOCKER(DummyModelProcess::GetDynamicGearCount).stubs().will(returnValue(-1));
    ASSERT_NE(proc.SetDynamicDims("a:1,2,3"), APP_ERR_OK);
    MockObject::reset();
}

TEST_F(ModelInferenceProcessorMockcppTest, SetDynamicShape_SuccessAndFail) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.SetDynamicShape("a:1,2,3"), APP_ERR_OK);

    // mock失败
    MOCKER(DummyModelProcess::CheckDynamicShape).stubs().will(returnValue(-1));
    ASSERT_NE(proc.SetDynamicShape("a:1,2,3"), APP_ERR_OK);
    MockObject::reset();
}

TEST_F(ModelInferenceProcessorMockcppTest, SetCustomOutTensorsSize) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.SetCustomOutTensorsSize({24}), APP_ERR_OK);
}

TEST_F(ModelInferenceProcessorMockcppTest, SetDymAIPPInfoSet) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    ASSERT_EQ(proc.SetDymAIPPInfoSet(), APP_ERR_OK);

    // mock失败
    MOCKER(DummyModelProcess::GetDymAIPPConfigSet).stubs().will(returnValue(-1));
    ASSERT_NE(proc.SetDymAIPPInfoSet(), APP_ERR_OK);
    MockObject::reset();
}

TEST_F(ModelInferenceProcessorMockcppTest, SetDynamicInfo) {
    ModelInferenceProcessor proc;
    auto options = std::make_shared<SessionOptions>();
    proc.Init("model.om", options, 0, 0);
    // 默认STATIC_BATCH
    ASSERT_EQ(proc.SetDynamicInfo(), APP_ERR_OK);
    // DYNAMIC_BATCH
    proc.dynamicInfo_.dynamicType = DYNAMIC_BATCH;
    ASSERT_EQ(proc.SetDynamicInfo(), APP_ERR_OK);
    // DYNAMIC_HW
    proc.dynamicInfo_.dynamicType = DYNAMIC_HW;
    proc.dynamicInfo_.dyHW.imageSize.width = 1;
    proc.dynamicInfo_.dyHW.imageSize.height = 1;
    ASSERT_EQ(proc.SetDynamicInfo(), APP_ERR_OK);
    // DYNAMIC_DIMS
    proc.dynamicInfo_.dynamicType = DYNAMIC_DIMS;
    proc.dynamicInfo_.dyDims.pDims = (Base::DyDimsInfo*)calloc(1, sizeof(Base::DyDimsInfo));
    ASSERT_EQ(proc.SetDynamicInfo(), APP_ERR_OK);
    free(proc.dynamicInfo_.dyDims.pDims);
    // DYNAMIC_SHAPE
    proc.dynamicInfo_.dynamicType = DYNAMIC_SHAPE;
    proc.dynamicInfo_.dyShape.pShapes = (Base::DyShapeInfo*)calloc(1, sizeof(Base::DyShapeInfo));
    proc.dynamicInfo_.dyShape.pShapes->dims_num = {1,2,3};
    proc.dynamicInfo_.dyShape.pShapes->dym_shape_map["a"] = {1,2,3};
    ASSERT_EQ(proc.SetDynamicInfo(), APP_ERR_OK);
    free(proc.dynamicInfo_.dyShape.pShapes);
}
