#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>
#include "utils.h"
#include <fstream>
#include <sstream>
#include <sys/time.h>
#include <unistd.h>
#include <fcntl.h>

using namespace std;
using namespace mockcpp;

// ==================== 模拟函数声明 ====================
MOCKER(open);      // 模拟 open 函数
MOCKER(read);      // 模拟 read 函数
MOCKER(close);     // 模拟 close 函数
MOCKER(time);      // 模拟 time 函数
MOCKER(gettimeofday); // 模拟 gettimeofday 函数
MOCKER(localtime); // 模拟 localtime 函数
MOCKER(access);    // 模拟 access 函数
MOCKER(remove);    // 模拟 remove 函数

// ==================== 文件操作模拟 ====================
class MockFileSystem {
public:
    static bool OpenFile(const string& fileName, ifstream& file, ios_base::openmode mode) {
        return GlobalMockObject().invoke("File::OpenFile", fileName).returnBoolValueOrDefault(true);
    }
    
    static bool OpenFile(const string& fileName, ofstream& file, ios_base::openmode mode) {
        return GlobalMockObject().invoke("File::OpenFile", fileName).returnBoolValueOrDefault(true);
    }
    
    static bool OpenFile(const string& fileName, ofstream& file) {
        return GlobalMockObject().invoke("File::OpenFile", fileName).returnBoolValueOrDefault(true);
    }
};

// ==================== 测试固件 ====================
class UtilsTest : public ::testing::Test {
protected:
    void SetUp() override {
        GlobalMockObject().reset();
    }
    
    void TearDown() override {
        GlobalMockObject().verify();
        GlobalMockObject().reset();
    }
    
    // 模拟文件内容
    void SetupMockFile(const string& filename, const string& content) {
        GlobalMockObject().method("File::OpenFile")
            .expects(once())
            .with(eq(filename))
            .will(returnValue(true));
            
        GlobalMockObject().method("ifstream::tellg")
            .stubs()
            .will(returnValue(content.size()));
            
        GlobalMockObject().method("ifstream::read")
            .stubs()
            .with(any(), eq(content.size()))
            .will(invokeMemFun((void*)this, &UtilsTest::mockRead));
            
        fileContent = content;
    }
    
    void mockRead(char* buffer, streamsize size) {
        memcpy(buffer, fileContent.data(), min(size, (streamsize)fileContent.size()));
    }
    
    string fileContent;
};

// ==================== 测试用例 ====================

// 测试 CreateRandomNum
TEST_F(UtilsTest, CreateRandomNum_Success) {
    MOCKER(open)
        .expects(once())
        .with(eq("/dev/urandom"), eq(O_RDONLY))
        .will(returnValue(123));
    
    MOCKER(read)
        .expects(once())
        .with(eq(123), _, eq(sizeof(uint8_t)))
        .will(invoke(setVoidPArgument(1, (uint8_t)42, sizeof(uint8_t))));
    
    MOCKER(close)
        .expects(once())
        .with(eq(123))
        .will(returnValue(0));
    
    EXPECT_EQ(Utils::CreateRandomNum(), 42);
}

TEST_F(UtilsTest, CreateRandomNum_OpenFailure) {
    MOCKER(open)
        .expects(once())
        .with(eq("/dev/urandom"), eq(O_RDONLY))
        .will(returnValue(-1));
    
    EXPECT_THROW(Utils::CreateRandomNum(), runtime_error);
}

// 测试 SplitString
TEST_F(UtilsTest, SplitString_Basic) {
    string input = "apple, banana, cherry";
    vector<string> result;
    
    Utils::SplitString(input, result, ',');
    
    ASSERT_EQ(result.size(), 3);
    EXPECT_EQ(result[0], "apple");
    EXPECT_EQ(result[1], "banana");
    EXPECT_EQ(result[2], "cherry");
}

TEST_F(UtilsTest, SplitString_WithSpaces) {
    string input = "  apple ,  banana  , cherry  ";
    vector<string> result;
    
    Utils::SplitString(input, result, ',');
    
    ASSERT_EQ(result.size(), 3);
    EXPECT_EQ(result[0], "apple");
    EXPECT_EQ(result[1], "banana");
    EXPECT_EQ(result[2], "cherry");
}

// 测试 modelName
TEST_F(UtilsTest, ModelName_StandardPath) {
    string path = "/path/to/model.onnx";
    EXPECT_EQ(Utils::modelName(path), "model");
}

TEST_F(UtilsTest, ModelName_InvalidPath) {
    string path = "invalid.path..name";
    EXPECT_THROW(Utils::modelName(path), runtime_error);
}

// 测试时间函数
TEST_F(UtilsTest, TimeLine_Success) {
    time_t fixedTime = 1672531200; // 2023-01-01 00:00:00 UTC
    struct tm fixedTm {
        .tm_year = 123, // 2023
        .tm_mon = 0,    // January
        .tm_mday = 1,
        .tm_hour = 0,
        .tm_min = 0,
        .tm_sec = 0
    };
    
    MOCKER(time)
        .expects(once())
        .with(any())
        .will(setArgumentPointee(0, fixedTime), returnValue(fixedTime));
    
    MOCKER(localtime)
        .expects(once())
        .with(any())
        .will(returnValue(&fixedTm));
    
    EXPECT_EQ(Utils::TimeLine(), "20230101_000000");
}

TEST_F(UtilsTest, PrintCurrentTime_Success) {
    timeval tv{1672531200, 500000}; // 2023-01-01 00:00:00.500000
    struct tm fixedTm {
        .tm_year = 123, // 2023
        .tm_mon = 0,    // January
        .tm_mday = 1,
        .tm_hour = 0,
        .tm_min = 0,
        .tm_sec = 0
    };
    
    MOCKER(gettimeofday)
        .expects(once())
        .with(_, _)
        .will(setArgumentPointee(0, tv), returnValue(0));
    
    MOCKER(localtime)
        .expects(once())
        .with(any())
        .will(returnValue(&fixedTm));
    
    EXPECT_EQ(Utils::printCurrentTime(), "202312_0_0_0_500000");
}

TEST_F(UtilsTest, PrintDiffTime_Success) {
    time_t begin = 100;
    time_t end = 200;
    double expected = 100 * 1000.0;

    EXPECT_DOUBLE_EQ(Utils::printDiffTime(begin, end), expected);
}

// 测试 SplitStringSimple
TEST_F(UtilsTest, SplitStringSimple_Standard) {
    string input = "a:b;c:d;e:f";
    vector<string> result;
    
    Utils::SplitStringSimple(input, result, ';', ':', ',');
    
    ASSERT_EQ(result.size(), 3);
    EXPECT_EQ(result[0], "b");
    EXPECT_EQ(result[1], "d");
    EXPECT_EQ(result[2], "f");
}

TEST_F(UtilsTest, SplitStringWithSemicolonsAndColons_Standard) {
    std::string input = "name1:value1;name2:value2";
    std::vector<std::string> result;
    
    Utils::SplitStringWithSemicolonsAndColons(input, result, ';', ':');
    
    ASSERT_EQ(result.size(), 2);
    EXPECT_EQ(result[0], "value1");
    EXPECT_EQ(result[1], "value2");
}

TEST_F(UtilsTest, SplitStringWithPunctuation_Standard) {
    std::string input = "1,2,3,4,5";
    std::vector<std::string> result;
    
    Utils::SplitStringWithPunctuation(input, result, ',');
    
    ASSERT_EQ(result.size(), 5);
    EXPECT_EQ(result[0], "1");
    EXPECT_EQ(result[1], "2");
    EXPECT_EQ(result[2], "3");
    EXPECT_EQ(result[3], "4");
    EXPECT_EQ(result[4], "5");
}

// 测试 SplitStingGetNameDimsMulMap
TEST_F(UtilsTest, SplitStingGetNameDimsMulMap_Success) {
    vector<string> input = {"input1:1,2,3", "input2:4,5,6"};
    map<string, int64_t> result;
    
    EXPECT_EQ(Utils::SplitStingGetNameDimsMulMap(input, result), SUCCESS);
    EXPECT_EQ(result.size(), 2);
    EXPECT_EQ(result["input1"], 6); // 1*2*3
    EXPECT_EQ(result["input2"], 120); // 4*5*6
}

TEST_F(UtilsTest, SplitStingGetNameDimsMulMap_InvalidFormat) {
    vector<string> input = {"input1:1,2,3", "input2-4,5,6"}; // 缺少冒号
    map<string, int64_t> result;
    
    EXPECT_EQ(Utils::SplitStingGetNameDimsMulMap(input, result), FAILED);
}

// 测试文件读取
TEST_F(UtilsTest, ReadBinFileToMemory_Success) {
    string filename = "test.bin";
    string content = "test content";
    SetupMockFile(filename, content);
    
    char buffer[100] = {0};
    size_t offset = 0;
    
    // 模拟文件操作
    GlobalMockObject().method("ifstream::seekg")
        .stubs()
        .will(returnValue());
    
    EXPECT_EQ(Utils::ReadBinFileToMemory(filename, buffer, 100, offset), SUCCESS);
    EXPECT_EQ(offset, content.size());
    EXPECT_EQ(string(buffer, content.size()), content);
}

TEST_F(UtilsTest, ReadBinFileToMemory_FileNotFound) {
    GlobalMockObject().method("File::OpenFile")
        .expects(once())
        .will(returnValue(false));
    
    char buffer[100];
    size_t offset = 0;
    EXPECT_EQ(Utils::ReadBinFileToMemory("nonexistent.bin", buffer, 100, offset), FAILED);
}

TEST_F(UtilsTest, FillFileContentToMemory_Success) {
    std::string content = "test content";
    std::string filename = CreateTempFile(content);
    
    char buffer[100] = {0};
    size_t offset = 0;
    
    GlobalMockObject().method("File::OpenFile")
        .expects(once())
        .will(returnValue(true));
    
    EXPECT_EQ(Utils::FillFileContentToMemory(filename, buffer, 100, offset), SUCCESS);
}

// 测试 MergeStr
TEST_F(UtilsTest, MergeStr_Standard) {
    vector<string> input = {"a", "b", "c"};
    EXPECT_EQ(Utils::MergeStr(input, ","), "a,b,c");
}

// 测试 GetPrefix
TEST_F(UtilsTest, GetPrefix_Standard) {
    EXPECT_EQ(Utils::GetPrefix("/output", "/path/to/file.bin", ".bin"), 
              "/output/file_");
}

// 测试 RemoveSlash
TEST_F(UtilsTest, RemoveSlash_Standard) {
    EXPECT_EQ(Utils::RemoveSlash("a/b/c"), "abc");
}

// 测试 CreateDynamicShapeDims
TEST_F(UtilsTest, CreateDynamicShapeDims_Standard) {
    vector<size_t> shape = {1, 2, 3};
    EXPECT_EQ(Utils::CreateDynamicShapeDims("input", shape), "input:1,2,3");
}

// 测试 TensorToNumpy
TEST_F(UtilsTest, TensorToNumpy_UnsupportedType) {
    Base::TensorBase tensor(nullptr, 0, {}, Base::TENSOR_DTYPE_UNDEFINED);
    EXPECT_EQ(Utils::TensorToNumpy("output.npy", tensor), FAILED);
}

// 测试 TensorToBin
TEST_F(UtilsTest, TensorToBin_Success) {
    vector<float> data = {1.1f, 2.2f, 3.3f};
    Base::TensorBase tensor(data.data(), data.size() * sizeof(float), 
                      {3}, Base::TENSOR_DTYPE_FLOAT32);
    
    string filename = "output.bin";
    
    MOCKER(access)
        .expects(once())
        .with(eq(filename.c_str()), eq(F_OK))
        .will(returnValue(-1)); // 文件不存在
        
    GlobalMockObject().method("File::OpenFile")
        .expects(once())
        .with(eq(filename))
        .will(returnValue(true));
        
    GlobalMockObject().method("ofstream::write")
        .stubs();
    
    EXPECT_EQ(Utils::TensorToBin(filename, tensor), SUCCESS);
}

// 测试 SaveTxt
TEST_F(UtilsTest, SaveTxt_Float32_Success) {
    std::ostringstream outputStream;
    std::vector<float> data = {1.1f, 2.2f, 3.3f, 4.4f};
    SaveTxt(outputStream, data.data(), data.size(), 2);
    
    EXPECT_EQ(outputStream.str(), "1.1 2.2 \n3.3 4.4 \n");
}

TEST_F(UtilsTest, SaveTxt_LastRowNotFull) {
    std::ostringstream outputStream;
    std::vector<int> data = {1, 2, 3, 4, 5};
    SaveTxt(outputStream, data.data(), data.size(), 3);
    
    EXPECT_EQ(outputStream.str(), "1 2 3 \n4 5 ");
}

TEST_F(UtilsTest, SaveTxt_SingleRow) {
    std::ostringstream outputStream;
    std::vector<double> data = {1.5, 2.5, 3.5};
    SaveTxt(outputStream, data.data(), data.size(), 3);
    
    EXPECT_EQ(outputStream.str(), "1.5 2.5 3.5 \n");
}

TEST_F(UtilsTest, SaveTxt_RowCountZero) {
    std::ostringstream outputStream;
    std::vector<int> data = {1, 2, 3};
    SaveTxt(outputStream, data.data(), data.size(), 0);
    
    // 0 rowCount 应该视为1，所有元素在一行
    EXPECT_EQ(outputStream.str(), "1 2 3 \n");
}

TEST_F(UtilsTest, SaveTxt_SizeZero) {
    std::ostringstream outputStream;
    std::vector<int> data;
    SaveTxt(outputStream, data.data(), data.size(), 2);
    
    EXPECT_EQ(outputStream.str(), "");
}

TEST_F(UtilsTest, SaveTxt_NullPointer) {
    std::ostringstream outputStream;
    EXPECT_THROW(SaveTxt(outputStream, (float*)nullptr, 5, 2), std::runtime_error);
}

// 测试 TensorToTxt
TEST_F(UtilsTest, TensorToTxt_Success) {
    // 创建模拟张量
    vector<float> data = {1.1f, 2.2f, 3.3f, 4.4f, 5.5f, 6.6f};
    Base::TensorBase tensor(data.data(), data.size() * sizeof(float), 
                          {2, 3}, Base::TENSOR_DTYPE_FLOAT32);
    
    string filename = "output.txt";
    
    // 模拟文件操作
    MOCKER(access)
        .expects(once())
        .with(eq(filename.c_str()), eq(F_OK))
        .will(returnValue(-1)); // 文件不存在
        
    GlobalMockObject().method("File::OpenFile")
        .expects(once())
        .with(eq(filename))
        .will(returnValue(true));
        
    GlobalMockObject().method("ofstream::write")
        .stubs();
    
    EXPECT_EQ(Utils::TensorToTxt(filename, tensor), SUCCESS);
}

TEST_F(UtilsTest, TensorToTxt_RemoveExistingFileFailed) {
    string filename = "output.txt";
    
    MOCKER(access)
        .expects(once())
        .with(eq(filename.c_str()), eq(F_OK))
        .will(returnValue(0)); // 文件存在
        
    MOCKER(remove)
        .expects(once())
        .with(eq(filename.c_str()))
        .will(returnValue(-1)); // 删除失败
        
    Base::TensorBase tensor;
    EXPECT_EQ(Utils::TensorToTxt(filename, tensor), FAILED);
}

// 测试 TailContain
TEST_F(UtilsTest, TailContain_True) {
    EXPECT_TRUE(Utils::TailContain("file.txt", ".txt"));
}

TEST_F(UtilsTest, TailContain_False) {
    EXPECT_FALSE(Utils::TailContain("file.txt", ".csv"));
}

// 测试验证函数
TEST_F(UtilsTest, IsValidInteger_Valid) {
    EXPECT_TRUE(Utils::IsValidInteger("123"));
}

TEST_F(UtilsTest, IsValidInteger_Invalid) {
    EXPECT_FALSE(Utils::IsValidInteger("abc"));
}

// 测试 SplitStringByComma
TEST_F(UtilsTest, SplitStringByComma_Standard) {
    string input = "1,2,3,4,5";
    auto result = Utils::SplitStringByComma(input);
    
    ASSERT_EQ(result.size(), 5);
    EXPECT_EQ(result[0], "1");
    EXPECT_EQ(result[1], "2");
    EXPECT_EQ(result[2], "3");
    EXPECT_EQ(result[3], "4");
    EXPECT_EQ(result[4], "5");
}

TEST_F(UtilsTest, SplitStringByComma_TooLong) {
    string longStr(5000, 'a');
    EXPECT_THROW(Utils::SplitStringByComma(longStr), runtime_error);
}

TEST_F(UtilsTest, IsDymShapeValid_Valid) {
    EXPECT_TRUE(Utils::IsDymShapeValid("1,2,3"));
}

TEST_F(UtilsTest, IsDymShapeValid_InvalidStart) {
    EXPECT_FALSE(Utils::IsDymShapeValid("0,1,2"));
}

TEST_F(UtilsTest, IsInputNameValidChar_Valid) {
    EXPECT_TRUE(Utils::IsInputNameValidChar("input_name-123"));
}

TEST_F(UtilsTest, IsInputNameValidChar_Invalid) {
    EXPECT_FALSE(Utils::IsInputNameValidChar("input@name"));
}

TEST_F(UtilsTest, IsLegalDymString_Valid) {
    EXPECT_TRUE(Utils::IsLegalDymString("input1:1,2,3;input2:4,5,6"));
}

TEST_F(UtilsTest, IsLegalDymString_TooLong) {
    string longStr(5000, 'a');
    EXPECT_FALSE(Utils::IsLegalDymString(longStr));
}

// ==================== 主测试入口 ====================
int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
