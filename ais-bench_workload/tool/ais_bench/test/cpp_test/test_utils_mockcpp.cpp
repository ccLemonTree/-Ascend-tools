#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>
#include <fstream>
#include <climits>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <vector>
#include <map>
#include <string>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include "Base/ModelInfer/utils.h"

// mock File
class FileMock {
public:
    MOCK_METHOD3(OpenFileIfstream, bool(const std::string&, std::ifstream&, std::ios_base::openmode));
    MOCK_METHOD3(OpenFileOfstream, bool(const std::string&, std::ofstream&, std::ios_base::openmode));
    MOCK_METHOD2(OpenFileOfstreamSimple, bool(const std::string&, std::ofstream&));
};
FileMock* g_fileMock = nullptr;

// mock File::OpenFile
namespace File {
    bool OpenFile(const std::string& path, std::ifstream& f, std::ios_base::openmode mode) {
        if (g_fileMock) return g_fileMock->OpenFileIfstream(path, f, mode);
        return false;
    }
    bool OpenFile(const std::string& path, std::ofstream& f, std::ios_base::openmode mode) {
        if (g_fileMock) return g_fileMock->OpenFileOfstream(path, f, mode);
        return false;
    }
    bool OpenFile(const std::string& path, std::ofstream& f) {
        if (g_fileMock) return g_fileMock->OpenFileOfstreamSimple(path, f);
        return false;
    }
}

// mock TensorBase
namespace Base {
class MockTensorBase : public TensorBase {
public:
    MOCK_METHOD0(GetShape, std::vector<uint32_t>());
    MOCK_METHOD0(GetDataType, int());
    MOCK_METHOD0(GetBuffer, void*());
    MOCK_METHOD0(GetByteSize, size_t());
    MOCK_METHOD0(GetSize, size_t());
};
}

// mock cnpy
namespace cnpy {
    template<typename T>
    void NpySave(const std::string&, T*, std::vector<size_t>&) {}
}

// mock aclFloat16
typedef uint16_t aclFloat16;

// mock log
#define ERROR_LOG(fmt, ...) do {} while(0)
#define DEBUG_LOG(fmt, ...) do {} while(0)
#define PROMPT_MSG(fmt, ...) do {} while(0)

using namespace UtilsResult;
using namespace std;

class UtilsMockcppTest : public ::testing::Test {
protected:
    void SetUp() override {
        g_fileMock = new FileMock();
        MOCKER(FileMock::OpenFileIfstream).stubs().will(returnValue(true));
        MOCKER(FileMock::OpenFileOfstream).stubs().will(returnValue(true));
        MOCKER(FileMock::OpenFileOfstreamSimple).stubs().will(returnValue(true));
    }
    void TearDown() override {
        delete g_fileMock;
        g_fileMock = nullptr;
        mockcpp::MockObject::reset();
    }
};

TEST_F(UtilsMockcppTest, CreateRandomNum_Success) {
    uint8_t num = Utils::CreateRandomNum();
    ASSERT_GE(num, 0);
}

TEST_F(UtilsMockcppTest, SplitString_NormalAndEmpty) {
    std::string s = " a ,b, c ";
    std::vector<std::string> v;
    Utils::SplitString(s, v, ',');
    ASSERT_EQ(v.size(), 3);
    s = "";
    v.clear();
    Utils::SplitString(s, v, ',');
    ASSERT_EQ(v.size(), 0);
}

TEST_F(UtilsMockcppTest, ModelName_NormalAndIllegal) {
    std::string s = "/path/to/model.om";
    ASSERT_EQ(Utils::modelName(s), "model");
    std::string s2 = "model.om";
    ASSERT_EQ(Utils::modelName(s2), "model");
    std::string s3 = "illegal.om/illegal";
    ASSERT_THROW(Utils::modelName(s3), std::runtime_error);
}

TEST_F(UtilsMockcppTest, TimeLine_Format) {
    std::string t = Utils::TimeLine();
    ASSERT_EQ(t.size(), 15);
}

TEST_F(UtilsMockcppTest, PrintCurrentTime_Normal) {
    std::string t = Utils::printCurrentTime();
    ASSERT_FALSE(t.empty());
}

TEST_F(UtilsMockcppTest, PrintDiffTime_Normal) {
    time_t t1 = 100, t2 = 200;
    double diff = Utils::printDiffTime(t2, t1);
    ASSERT_DOUBLE_EQ(diff, (t2-t1)*1000);
}

TEST_F(UtilsMockcppTest, SplitStringSimple_Cover) {
    std::string s = "a:b,c;d:e,f";
    std::vector<std::string> out;
    Utils::SplitStringSimple(s, out, ';', ':', ',');
    ASSERT_EQ(out.size(), 4);
}

TEST_F(UtilsMockcppTest, SplitStringWithSemicolonsAndColons_Cover) {
    std::string s = "a:b;c:d";
    std::vector<std::string> out;
    Utils::SplitStringWithSemicolonsAndColons(s, out, ';', ':');
    ASSERT_EQ(out.size(), 2);
}

TEST_F(UtilsMockcppTest, SplitStringWithPunctuation_Cover) {
    std::string s = "a,b,c";
    std::vector<std::string> out;
    Utils::SplitStringWithPunctuation(s, out, ',');
    ASSERT_EQ(out.size(), 3);
}

TEST_F(UtilsMockcppTest, SplitStingGetNameDimsMulMap_SuccessAndFail) {
    std::vector<std::string> in = {"input:1,2,3"};
    std::map<string, int64_t> out;
    ASSERT_EQ(Utils::SplitStingGetNameDimsMulMap(in, out), SUCCESS);
    ASSERT_EQ(out["input"], 6);
    in = {"input:1,abc"};
    ASSERT_EQ(Utils::SplitStingGetNameDimsMulMap(in, out), FAILED);
    in = {"input"};
    ASSERT_EQ(Utils::SplitStingGetNameDimsMulMap(in, out), FAILED);
}

TEST_F(UtilsMockcppTest, ReadBinFileToMemory_SuccessAndFail) {
    char buf[100] = {0};
    size_t offset = 0;
    std::ofstream f("test.bin", std::ios::binary);
    f.write("1234", 4); f.close();
    ASSERT_EQ(Utils::ReadBinFileToMemory("./test.bin", buf, 100, offset), SUCCESS);
    offset = 0;
    ASSERT_EQ(Utils::ReadBinFileToMemory("not_exist.bin", buf, 100, offset), FAILED);
    remove("test.bin");
}

TEST_F(UtilsMockcppTest, FillFileContentToMemory_SuccessAndFail) {
    char buf[100] = {0};
    size_t offset = 0;
    std::ofstream f("test.bin", std::ios::binary);
    f.write("1234", 4); f.close();
    ASSERT_EQ(Utils::FillFileContentToMemory("./test.bin", buf, 100, offset), SUCCESS);
    offset = 0;
    ASSERT_EQ(Utils::FillFileContentToMemory("not_exist.bin", buf, 100, offset), FAILED);
    remove("test.bin");
}

TEST_F(UtilsMockcppTest, MergeStr_Cover) {
    std::vector<std::string> v = {"a", "b", "c"};
    ASSERT_EQ(Utils::MergeStr(v, ","), "a,b,c");
    v.clear();
    ASSERT_EQ(Utils::MergeStr(v, ","), "");
}

TEST_F(UtilsMockcppTest, GetPrefix_Cover) {
    ASSERT_EQ(Utils::GetPrefix("dir", "a/b/c.npy", ".npy"), "dir/c_");
    ASSERT_EQ(Utils::GetPrefix("dir", "c.bin", ".bin"), "dir/c_");
}

TEST_F(UtilsMockcppTest, RemoveSlash_Cover) {
    ASSERT_EQ(Utils::RemoveSlash("/a/b/c"), "abc");
    ASSERT_EQ(Utils::RemoveSlash("abc"), "abc");
}

TEST_F(UtilsMockcppTest, CreateDynamicShapeDims_Cover) {
    std::vector<size_t> shapes = {1,2,3};
    ASSERT_EQ(Utils::CreateDynamicShapeDims("input", shapes), "input:1,2,3");
}

TEST_F(UtilsMockcppTest, TensorToNumpy_AllTypes) {
    Base::MockTensorBase tensor;
    std::vector<uint32_t> shape = {2,2};
    float float_buf[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    uint16_t float16_buf[4] = {1, 2, 3, 4};
    int8_t int8_buf[4] = {1, 2, 3, 4};
    int32_t int32_buf[4] = {1, 2, 3, 4};
    uint8_t uint8_buf[4] = {1, 2, 3, 4};
    int16_t int16_buf[4] = {1, 2, 3, 4};
    uint16_t uint16_buf[4] = {1, 2, 3, 4};
    uint32_t uint32_buf[4] = {1, 2, 3, 4};
    int64_t int64_buf[4] = {1, 2, 3, 4};
    uint64_t uint64_buf[4] = {1, 2, 3, 4};
    double double_buf[4] = {1.0, 2.0, 3.0, 4.0};
    bool bool_buf[4] = {true, false, true, false};

    MOCKER(Base::MockTensorBase::GetShape).stubs().will(returnValue(shape));
    // 支持的类型
    struct TypeBuf {
        int dtype;
        void* buf;
    };
    std::vector<TypeBuf> supported = {
        {0, float_buf}, {1, float16_buf}, {2, int8_buf}, {3, int32_buf}, {4, uint8_buf},
        {6, int16_buf}, {7, uint16_buf}, {8, uint32_buf}, {9, int64_buf}, {10, uint64_buf},
        {11, double_buf}, {12, bool_buf}
    };

    for (const auto& tb : supported) {
        MOCKER(Base::MockTensorBase::GetDataType).stubs().will(returnValue(tb.dtype));
        MOCKER(Base::MockTensorBase::GetBuffer).stubs().will(returnValue(tb.buf));
        ASSERT_EQ(Utils::TensorToNumpy("a.npy", tensor), SUCCESS);
    }

    // 不支持的类型
    MOCKER(Base::MockTensorBase::GetDataType).stubs().will(returnValue(5));
    MOCKER(Base::MockTensorBase::GetBuffer).stubs().will(returnValue(nullptr));
    ASSERT_EQ(Utils::TensorToNumpy("a.npy", tensor), FAILED);
}

TEST_F(UtilsMockcppTest, TensorToBin_SuccessAndFail) {
    Base::MockTensorBase tensor;
    MOCKER(Base::MockTensorBase::GetBuffer).stubs().will(returnValue((void*)"abcd"));
    MOCKER(Base::MockTensorBase::GetByteSize).stubs().will(returnValue(4));

    // 成功写入
    {
        remove("a.bin");
        ASSERT_EQ(Utils::TensorToBin("a.bin", tensor), SUCCESS);
    }
    // 文件只读，写入失败
    {
        std::ofstream f("a.bin"); f.close();
        chmod("a.bin", 0444);
        ASSERT_EQ(Utils::TensorToBin("a.bin", tensor), FAILED);
        chmod("a.bin", 0644); // 恢复权限，避免remove失败
        remove("a.bin");
    }
    // mock open file失败
    {
        MOCKER(FileMock::OpenFileOfstream).stubs().will(returnValue(false));
        ASSERT_EQ(Utils::TensorToBin("a.bin", tensor), FAILED);
        MOCKER(FileMock::OpenFileOfstream).stubs().will(returnValue(true));
    }
}

TEST_F(UtilsMockcppTest, TensorToTxt_SuccessAndFail) {
    Base::MockTensorBase tensor;
    std::vector<uint32_t> shape = {2,2};
    MOCKER(Base::MockTensorBase::GetShape).stubs().will(returnValue(shape));
    MOCKER(Base::MockTensorBase::GetBuffer).stubs().will(returnValue((void*)"abcd"));
    MOCKER(Base::MockTensorBase::GetSize).stubs().will(returnValue(4));
    for (int t : {0,1,2,3,4,6,7,8,9,10,11,12,5}) {
        MOCKER(Base::MockTensorBase::GetDataType).stubs().will(returnValue(t));
        if (t == 5) {
            ASSERT_EQ(Utils::TensorToTxt("a.txt", tensor), FAILED);
        } else {
            ASSERT_EQ(Utils::TensorToTxt("a.txt", tensor), SUCCESS);
        }
    }
    std::ofstream f("a.txt"); f.close();
    chmod("a.txt", 0444);
    MOCKER(Base::MockTensorBase::GetDataType).stubs().will(returnValue(0));
    ASSERT_EQ(Utils::TensorToTxt("a.txt", tensor), FAILED);
    remove("a.txt");
    MOCKER(FileMock::OpenFileOfstreamSimple).stubs().will(returnValue(false));
    ASSERT_EQ(Utils::TensorToTxt("a.txt", tensor), FAILED);
    MOCKER(FileMock::OpenFileOfstreamSimple).stubs().will(returnValue(true));
}

TEST_F(UtilsMockcppTest, TailContain_TrueAndFalse) {
    ASSERT_TRUE(Utils::TailContain("abc.txt", ".txt"));
    ASSERT_FALSE(Utils::TailContain("abc.txt", ".bin"));
}

TEST_F(UtilsMockcppTest, IsValidInteger_TrueAndFalse) {
    ASSERT_TRUE(Utils::IsValidInteger("123"));
    ASSERT_FALSE(Utils::IsValidInteger("abc"));
    ASSERT_FALSE(Utils::IsValidInteger(""));
    ASSERT_FALSE(Utils::IsValidInteger("123abc"));
    ASSERT_FALSE(Utils::IsValidInteger(std::to_string(LONG_MAX)));
}

TEST_F(UtilsMockcppTest, SplitStringByComma_NormalAndException) {
    ASSERT_EQ(Utils::SplitStringByComma("1,2,3").size(), 3);
    std::string s(40, 'a');
    ASSERT_THROW(Utils::SplitStringByComma(s), std::runtime_error);
}

TEST_F(UtilsMockcppTest, IsDymShapeValid_TrueAndFalse) {
    ASSERT_TRUE(Utils::IsDymShapeValid("1,2,3"));
    ASSERT_FALSE(Utils::IsDymShapeValid(""));
    ASSERT_FALSE(Utils::IsDymShapeValid("0,2,3"));
    ASSERT_FALSE(Utils::IsDymShapeValid("1,2,3,4,5,6,7"));
    ASSERT_FALSE(Utils::IsDymShapeValid("1,2222222222"));
}

TEST_F(UtilsMockcppTest, IsInputNameValidChar_TrueAndFalse) {
    ASSERT_TRUE(Utils::IsInputNameValidChar("abc_./-"));
    ASSERT_FALSE(Utils::IsInputNameValidChar("abc$"));
}

TEST_F(UtilsMockcppTest, IsLegalDymString_TrueAndFalse) {
    ASSERT_TRUE(Utils::IsLegalDymString("input1:1,2,3;input2:4,5,6"));
    std::string s(5000, 'a');
    ASSERT_FALSE(Utils::IsLegalDymString(s));
    ASSERT_FALSE(Utils::IsLegalDymString("input1:"));
    ASSERT_FALSE(Utils::IsLegalDymString("input1:abc"));
    ASSERT_FALSE(Utils::IsLegalDymString("input1:1,2,3;input2:"));
    ASSERT_FALSE(Utils::IsLegalDymString("input1:1,2,3;input2:0,2,3"));
    ASSERT_FALSE(Utils::IsLegalDymString("input1$:1,2,3"));
}

int main(int argc, char **argv) {
    mockcpp::initMockcpp();
    ::testing::InitGoogleTest(&argc, argv);
    int ret = RUN_ALL_TESTS();
    mockcpp::cleanupMockcpp();
    return ret;
}
