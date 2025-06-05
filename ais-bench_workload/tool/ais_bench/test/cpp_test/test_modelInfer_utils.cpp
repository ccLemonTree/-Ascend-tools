#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include "base/include/Base/ModelInfer/utils.h"
#include <fstream>
#include <filesystem>
#include <random>

using namespace testing;
namespace fs = std::filesystem;

// ==================== 模拟类声明 ====================
class MockFileSystem {
public:
    virtual ~MockFileSystem() = default;
    virtual bool OpenFile(const std::string& fileName, std::ifstream& file, 
                         std::ios_base::openmode mode) = 0;
    virtual bool OpenFile(const std::string& fileName, std::ofstream& file, 
                         std::ios_base::openmode mode) = 0;
    virtual int Access(const char* pathname, int mode) = 0;
    virtual int Remove(const char* pathname) = 0;
};

class MockTime {
public:
    virtual ~MockTime() = default;
    virtual time_t Time(time_t* t) = 0;
    virtual struct tm* LocalTime(const time_t* timep) = 0;
    virtual int GetTimeOfDay(struct timeval* tv, struct timezone* tz) = 0;
};

class MockRandomDevice {
public:
    virtual ~MockRandomDevice() = default;
    virtual int Open(const char* pathname, int flags) = 0;
    virtual ssize_t Read(int fd, void* buf, size_t count) = 0;
    virtual int Close(int fd) = 0;
};

// ==================== Utils 测试固件 ====================
class UtilsTest : public ::testing::Test {
protected:
    static constexpr char TEST_DIR[] = "./test_tmp";
    
    // 模拟对象
    std::shared_ptr<MockFileSystem> mockFS;
    std::shared_ptr<MockTime> mockTime;
    std::shared_ptr<MockRandomDevice> mockRandom;
    
    void SetUp() override {
        mockFS = std::make_shared<MockFileSystem>();
        mockTime = std::make_shared<MockTime>();
        mockRandom = std::make_shared<MockRandomDevice>();
        
        // 创建测试目录
        fs::create_directory(TEST_DIR);
    }
    
    void TearDown() override {
        // 清理测试目录
        fs::remove_all(TEST_DIR);
    }
    
    // 创建临时文件
    std::string CreateTempFile(const std::string& content = "") {
        static std::atomic<int> counter{0};
        std::string filename = std::string(TEST_DIR) + "/temp" + 
                              std::to_string(counter++) + ".bin";
        
        std::ofstream file(filename);
        file << content;
        file.close();
        return filename;
    }
};

// ==================== 测试用例实现 ====================

// -------------------- CreateRandomNum --------------------
TEST_F(UtilsTest, CreateRandomNum_Success) {
    EXPECT_CALL(*mockRandom, Open(StrEq("/dev/urandom"), _))
        .WillOnce(Return(123));
    EXPECT_CALL(*mockRandom, Read(123, _, sizeof(uint8_t)))
        .WillOnce(Invoke([](int, void* buf, size_t) {
            *static_cast<uint8_t*>(buf) = 42;
            return sizeof(uint8_t);
        }));
    EXPECT_CALL(*mockRandom, Close(123)).WillOnce(Return(0));
    
    EXPECT_EQ(Utils::CreateRandomNum(), 42);
}

TEST_F(UtilsTest, CreateRandomNum_OpenFailure) {
    EXPECT_CALL(*mockRandom, Open(StrEq("/dev/urandom"), _))
        .WillOnce(Return(-1));
    
    EXPECT_THROW(Utils::CreateRandomNum(), std::runtime_error);
}

// -------------------- SplitString --------------------
TEST_F(UtilsTest, SplitString_Basic) {
    std::string input = "apple, banana, cherry";
    std::vector<std::string> result;
    
    Utils::SplitString(input, result, ',');
    
    ASSERT_EQ(result.size(), 3);
    EXPECT_EQ(result[0], "apple");
    EXPECT_EQ(result[1], "banana");
    EXPECT_EQ(result[2], "cherry");
}

TEST_F(UtilsTest, SplitString_WithSpaces) {
    std::string input = "  apple ,  banana  , cherry  ";
    std::vector<std::string> result;
    
    Utils::SplitString(input, result, ',');
    
    ASSERT_EQ(result.size(), 3);
    EXPECT_EQ(result[0], "apple");
    EXPECT_EQ(result[1], "banana");
    EXPECT_EQ(result[2], "cherry");
}

TEST_F(UtilsTest, SplitString_Empty) {
    std::string input = "";
    std::vector<std::string> result;
    
    Utils::SplitString(input, result, ',');
    
    EXPECT_TRUE(result.empty());
}

// -------------------- modelName --------------------
TEST_F(UtilsTest, ModelName_StandardPath) {
    std::string path = "/path/to/model.onnx";
    EXPECT_EQ(Utils::modelName(path), "model");
}

TEST_F(UtilsTest, ModelName_NoExtension) {
    std::string path = "/path/to/model";
    EXPECT_EQ(Utils::modelName(path), "model");
}

TEST_F(UtilsTest, ModelName_InvalidPath) {
    std::string path = "invalid.path..name";
    EXPECT_THROW(Utils::modelName(path), std::runtime_error);
}

// -------------------- Time Functions --------------------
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
    
    EXPECT_CALL(*mockTime, Time(_)).WillOnce(Return(fixedTime));
    EXPECT_CALL(*mockTime, LocalTime(_)).WillOnce(Return(&fixedTm));
    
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
    
    EXPECT_CALL(*mockTime, GetTimeOfDay(_, _))
        .WillOnce(DoAll(SetArgPointee<0>(tv), Return(0)));
    EXPECT_CALL(*mockTime, LocalTime(_)).WillOnce(Return(&fixedTm));
    
    EXPECT_EQ(Utils::printCurrentTime(), "202312_0_0_0_500000");
}

TEST_F(UtilsTest, PrintDiffTime_Success) {
    time_t begin = 100;
    time_t end = 200;
    double expected = 100 * 1000.0;
    
    EXPECT_DOUBLE_EQ(Utils::printDiffTime(begin, end), expected);
}

// -------------------- String Splitting Functions --------------------
TEST_F(UtilsTest, SplitStringSimple_Standard) {
    std::string input = "a:b;c:d;e:f";
    std::vector<std::string> result;
    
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

TEST_F(UtilsTest, SplitStingGetNameDimsMulMap_Success) {
    vector<string> input = {"name1:2,3", "name2:4,5"};
    map<string, int64_t> output;
    EXPECT_EQ(Utils::SplitStingGetNameDimsMulMap(input, output), SUCCESS);
    EXPECT_EQ(output["name1"], 6);
    EXPECT_EQ(output["name2"], 20);
}

TEST(UtilsTest, SplitStingGetNameDimsMulMap_InvalidFormat) {
    vector<string> input = {"name123"};
    map<string, int64_t> output;
    EXPECT_EQ(Utils::SplitStingGetNameDimsMulMap(input, output), FAILED);
}

// -------------------- File Operations --------------------
TEST_F(UtilsTest, ReadBinFileToMemory_Success) {
    std::string content = "test content";
    std::string filename = CreateTempFile(content);
    
    char buffer[100] = {0};
    size_t offset = 0;
    
    // 设置模拟行为
    EXPECT_CALL(*mockFS, OpenFile(filename, _, _))
        .WillOnce(Return(true));
    
    EXPECT_EQ(Utils::ReadBinFileToMemory(filename, buffer, 100, offset), SUCCESS);
    EXPECT_EQ(offset, content.size());
    EXPECT_EQ(std::string(buffer, content.size()), content);
}

TEST_F(UtilsTest, ReadBinFileToMemory_FileNotFound) {
    char buffer[100];
    size_t offset = 0;
    
    EXPECT_CALL(*mockFS, OpenFile(_, _, _))
        .WillOnce(Return(false));
    
    EXPECT_EQ(Utils::ReadBinFileToMemory("nonexistent.bin", buffer, 100, offset), FAILED);
}

TEST_F(UtilsTest, FillFileContentToMemory_Success) {
    std::string content = "test content";
    std::string filename = CreateTempFile(content);
    
    char buffer[100] = {0};
    size_t offset = 0;
    
    EXPECT_CALL(*mockFS, OpenFile(filename, _, _))
        .WillOnce(Return(true));
    
    EXPECT_EQ(Utils::FillFileContentToMemory(filename, buffer, 100, offset), SUCCESS);
}

// -------------------- String Manipulation --------------------
TEST_F(UtilsTest, MergeStr_Standard) {
    std::vector<std::string> input = {"a", "b", "c"};
    EXPECT_EQ(Utils::MergeStr(input, ","), "a,b,c");
}

TEST_F(UtilsTest, GetPrefix_Standard) {
    EXPECT_EQ(Utils::GetPrefix("/output", "/path/to/file.bin", ".bin"), 
              "/output/file_");
}

TEST_F(UtilsTest, RemoveSlash_Standard) {
    EXPECT_EQ(Utils::RemoveSlash("a/b/c"), "abc");
}

TEST_F(UtilsTest, CreateDynamicShapeDims_Standard) {
    std::vector<size_t> shape = {1, 2, 3};
    EXPECT_EQ(Utils::CreateDynamicShapeDims("input", shape), "input:1,2,3");
}

// -------------------- Tensor Conversion --------------------
// 注意：这些测试需要模拟 cnpy 和文件操作
TEST_F(UtilsTest, TensorToNumpy_Success) {
    Base::TensorBase tensor;
    // 设置 tensor 属性
    
    std::string filename = CreateTempFile();
    
    // 设置模拟行为
    EXPECT_CALL(*mockFS, Access(_, _)).WillOnce(Return(0));
    EXPECT_CALL(*mockFS, Remove(_)).WillOnce(Return(0));
    
    EXPECT_EQ(Utils::TensorToNumpy(filename, tensor), SUCCESS);
}

TEST_F(UtilsTest, TensorToBin_Failure) {
    Base::TensorBase tensor;
    std::string filename = CreateTempFile();
    
    // 设置删除失败
    EXPECT_CALL(*mockFS, Access(_, _)).WillOnce(Return(0));
    EXPECT_CALL(*mockFS, Remove(_)).WillOnce(Return(-1)));
    
    EXPECT_EQ(Utils::TensorToBin(filename, tensor), FAILED);
}

// -------------------- Validation Functions --------------------
TEST_F(UtilsTest, TailContain_True) {
    EXPECT_TRUE(Utils::TailContain("file.txt", ".txt"));
}

TEST_F(UtilsTest, TailContain_False) {
    EXPECT_FALSE(Utils::TailContain("file.txt", ".csv"));
}

TEST_F(UtilsTest, IsValidInteger_Valid) {
    EXPECT_TRUE(Utils::IsValidInteger("123"));
}

TEST_F(UtilsTest, IsValidInteger_Invalid) {
    EXPECT_FALSE(Utils::IsValidInteger("abc"));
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
    std::string longStr(5000, 'a');
    EXPECT_FALSE(Utils::IsLegalDymString(longStr));
}

// ==================== 测试固件 ====================
class SaveTxtTest : public ::testing::Test {
protected:
    static constexpr char TEST_DIR[] = "./test_txt_tmp";
    std::shared_ptr<MockFileSystem> mockFS;
    std::string outputFile;
    std::ostringstream outputStream;
    
    void SetUp() override {
        mockFS = std::make_shared<NiceMock<MockFileSystem>>();
        fs::create_directory(TEST_DIR);
        outputFile = std::string(TEST_DIR) + "/output.txt";
    }
    
    void TearDown() override {
        fs::remove_all(TEST_DIR);
    }
};

class TensorToTxtTest : public SaveTxtTest {
protected:
    Base::TensorBase tensor;
    
    void SetUp() override {
        SaveTxtTest::SetUp();
        // 初始化一个默认的 float32 张量
        std::vector<float> data = {1.1f, 2.2f, 3.3f, 4.4f, 5.5f, 6.6f};
        std::vector<size_t> shape = {2, 3};
        tensor = Base::TensorBase(data.data(), data.size() * sizeof(float), 
                                shape, Base::TENSOR_DTYPE_FLOAT32);
    }
};

// ==================== SaveTxt 模板函数测试 ====================
TEST_F(SaveTxtTest, SaveTxt_Float32_Success) {
    std::vector<float> data = {1.1f, 2.2f, 3.3f, 4.4f};
    SaveTxt(outputStream, data.data(), data.size(), 2);
    
    EXPECT_EQ(outputStream.str(), "1.1 2.2 \n3.3 4.4 \n");
}

TEST_F(SaveTxtTest, SaveTxt_Int8_Success) {
    std::vector<int8_t> data = {1, -2, 3, -4};
    SaveTxt(outputStream, data.data(), data.size(), 2);
    
    EXPECT_EQ(outputStream.str(), "1 -2 \n3 -4 \n");
}

TEST_F(SaveTxtTest, SaveTxt_UInt64_Success) {
    std::vector<uint64_t> data = {10000000000, 20000000000, 30000000000, 40000000000};
    SaveTxt(outputStream, data.data(), data.size(), 4);
    
    EXPECT_EQ(outputStream.str(), "10000000000 20000000000 30000000000 40000000000 \n");
}

TEST_F(SaveTxtTest, SaveTxt_Bool_Success) {
    std::vector<bool> data = {true, false, true, false};
    SaveTxt(outputStream, data.data(), data.size(), 2);
    
    EXPECT_EQ(outputStream.str(), "1 0 \n1 0 \n");
}

TEST_F(SaveTxtTest, SaveTxt_LastRowNotFull) {
    std::vector<int> data = {1, 2, 3, 4, 5};
    SaveTxt(outputStream, data.data(), data.size(), 3);
    
    EXPECT_EQ(outputStream.str(), "1 2 3 \n4 5 ");
}

TEST_F(SaveTxtTest, SaveTxt_SingleRow) {
    std::vector<double> data = {1.5, 2.5, 3.5};
    SaveTxt(outputStream, data.data(), data.size(), 3);
    
    EXPECT_EQ(outputStream.str(), "1.5 2.5 3.5 \n");
}

TEST_F(SaveTxtTest, SaveTxt_RowCountZero) {
    std::vector<int> data = {1, 2, 3};
    SaveTxt(outputStream, data.data(), data.size(), 0);
    
    // 0 rowCount 应该视为1，所有元素在一行
    EXPECT_EQ(outputStream.str(), "1 2 3 \n");
}

TEST_F(SaveTxtTest, SaveTxt_SizeZero) {
    std::vector<int> data;
    SaveTxt(outputStream, data.data(), data.size(), 2);
    
    EXPECT_EQ(outputStream.str(), "");
}

TEST_F(SaveTxtTest, SaveTxt_NullPointer) {
    EXPECT_THROW(SaveTxt(outputStream, (float*)nullptr, 5, 2), std::runtime_error);
}

// ==================== TensorToTxt 函数测试 ====================
TEST_F(TensorToTxtTest, TensorToTxt_Float32_Success) {
    // 设置模拟行为
    EXPECT_CALL(*mockFS, Access(outputFile.c_str(), F_OK)).WillOnce(Return(-1)); // 文件不存在
    EXPECT_CALL(*mockFS, OpenFile(outputFile, _, _)).WillOnce(Return(true));
    
    EXPECT_EQ(Utils::TensorToTxt(outputFile, tensor), SUCCESS);
    
    // 验证文件内容
    std::ifstream inFile(outputFile);
    std::string content((std::istreambuf_iterator<char>(inFile)), 
                        std::istreambuf_iterator<char>());
    EXPECT_EQ(content, "1.1 2.2 3.3 \n4.4 5.5 6.6 \n");
}

TEST_F(TensorToTxtTest, TensorToTxt_Int32_Success) {
    std::vector<int32_t> data = {1, 2, 3, 4, 5, 6};
    std::vector<size_t> shape = {2, 3};
    tensor = Base::TensorBase(data.data(), data.size() * sizeof(int32_t), 
                            shape, Base::TENSOR_DTYPE_INT32);
    
    EXPECT_CALL(*mockFS, Access(_, _)).WillOnce(Return(-1));
    EXPECT_CALL(*mockFS, OpenFile(_, _, _)).WillOnce(Return(true));
    
    EXPECT_EQ(Utils::TensorToTxt(outputFile, tensor), SUCCESS);
    
    std::ifstream inFile(outputFile);
    std::string content((std::istreambuf_iterator<char>(inFile)), 
                        std::istreambuf_iterator<char>());
    EXPECT_EQ(content, "1 2 3 \n4 5 6 \n");
}

TEST_F(TensorToTxtTest, TensorToTxt_Bool_Success) {
    std::vector<bool> data = {true, false, true, false, true, false};
    std::vector<size_t> shape = {2, 3};
    tensor = Base::TensorBase(data.data(), data.size() * sizeof(bool), 
                            shape, Base::TENSOR_DTYPE_BOOL);
    
    EXPECT_CALL(*mockFS, Access(_, _)).WillOnce(Return(-1));
    EXPECT_CALL(*mockFS, OpenFile(_, _, _)).WillOnce(Return(true));
    
    EXPECT_EQ(Utils::TensorToTxt(outputFile, tensor), SUCCESS);
    
    std::ifstream inFile(outputFile);
    std::string content((std::istreambuf_iterator<char>(inFile)), 
                        std::istreambuf_iterator<char>());
    EXPECT_EQ(content, "1 0 1 \n0 1 0 \n");
}

TEST_F(TensorToTxtTest, TensorToTxt_RemoveExistingFileFailed) {
    // 文件存在但删除失败
    EXPECT_CALL(*mockFS, Access(outputFile.c_str(), F_OK)).WillOnce(Return(0));
    EXPECT_CALL(*mockFS, Remove(outputFile.c_str())).WillOnce(Return(-1));
    
    EXPECT_EQ(Utils::TensorToTxt(outputFile, tensor), FAILED);
}

TEST_F(TensorToTxtTest, TensorToTxt_OpenFileFailed) {
    EXPECT_CALL(*mockFS, Access(_, _)).WillOnce(Return(-1)); // 文件不存在
    EXPECT_CALL(*mockFS, OpenFile(_, _, _)).WillOnce(Return(false)); // 打开失败
    
    EXPECT_EQ(Utils::TensorToTxt(outputFile, tensor), FAILED);
}

TEST_F(TensorToTxtTest, TensorToTxt_UnsupportedDataType) {
    // 创建不支持的张量类型
    tensor = Base::TensorBase(nullptr, 0, {}, Base::TENSOR_DTYPE_UNDEFINED);
    
    EXPECT_CALL(*mockFS, Access(_, _)).WillOnce(Return(-1));
    // OpenFile 不会被调用，因为数据类型检查在之前
    
    EXPECT_EQ(Utils::TensorToTxt(outputFile, tensor), FAILED);
}

TEST_F(TensorToTxtTest, TensorToTxt_EmptyTensor) {
    tensor = Base::TensorBase(nullptr, 0, {0, 0}, Base::TENSOR_DTYPE_FLOAT32);
    
    EXPECT_CALL(*mockFS, Access(_, _)).WillOnce(Return(-1));
    EXPECT_CALL(*mockFS, OpenFile(_, _, _)).WillOnce(Return(true));
    
    EXPECT_EQ(Utils::TensorToTxt(outputFile, tensor), SUCCESS);
    
    // 验证文件为空
    std::ifstream inFile(outputFile);
    std::string content((std::istreambuf_iterator<char>(inFile)), 
                        std::istreambuf_iterator<char>());
    EXPECT_TRUE(content.empty());
}

TEST_F(TensorToTxtTest, TensorToTxt_RowCountZero) {
    // 行数为0的张量
    std::vector<float> data = {1.1f, 2.2f, 3.3f};
    tensor = Base::TensorBase(data.data(), data.size() * sizeof(float), 
                            {0, 3}, Base::TENSOR_DTYPE_FLOAT32);
    
    EXPECT_CALL(*mockFS, Access(_, _)).WillOnce(Return(-1));
    EXPECT_CALL(*mockFS, OpenFile(_, _, _)).WillOnce(Return(true));
    
    EXPECT_EQ(Utils::TensorToTxt(outputFile, tensor), SUCCESS);
    
    // 应该输出空文件
    std::ifstream inFile(outputFile);
    std::string content((std::istreambuf_iterator<char>(inFile)), 
                        std::istreambuf_iterator<char>());
    EXPECT_TRUE(content.empty());
}

TEST_F(TensorToTxtTest, TensorToTxt_InvalidRowCount) {
    // 无效的行计数（大于元素总数）
    std::vector<float> data = {1.1f, 2.2f, 3.3f};
    tensor = Base::TensorBase(data.data(), data.size() * sizeof(float), 
                            {3}, Base::TENSOR_DTYPE_FLOAT32);
    
    // 设置行计数大于元素总数
    tensor.GetShape().push_back(4); // 无效的形状
    
    EXPECT_CALL(*mockFS, Access(_, _)).WillOnce(Return(-1));
    EXPECT_CALL(*mockFS, OpenFile(_, _, _)).WillOnce(Return(true));
    
    EXPECT_EQ(Utils::TensorToTxt(outputFile, tensor), SUCCESS);
    
    // 验证输出 - 应该只有一行
    std::ifstream inFile(outputFile);
    std::string content((std::istreambuf_iterator<char>(inFile)), 
                        std::istreambuf_iterator<char>());
    EXPECT_EQ(content, "1.1 2.2 3.3 \n");
}

// ==================== 所有数据类型覆盖测试 ====================
TEST_F(TensorToTxtTest, TensorToTxt_AllDataTypes_Success) {
    // 测试所有支持的数据类型
    const std::vector<Base::TensorDtype> types = {
        Base::TENSOR_DTYPE_FLOAT32,
        Base::TENSOR_DTYPE_FLOAT16,
        Base::TENSOR_DTYPE_INT8,
        Base::TENSOR_DTYPE_INT32,
        Base::TENSOR_DTYPE_UINT8,
        Base::TENSOR_DTYPE_INT16,
        Base::TENSOR_DTYPE_UINT16,
        Base::TENSOR_DTYPE_UINT32,
        Base::TENSOR_DTYPE_INT64,
        Base::TENSOR_DTYPE_UINT64,
        Base::TENSOR_DTYPE_DOUBLE64,
        Base::TENSOR_DTYPE_BOOL
    };
    
    for (auto type : types) {
        SCOPED_TRACE("Testing type: " + std::to_string(static_cast<int>(type)));
        
        // 创建对应类型的张量
        std::vector<int32_t> data = {1, 2, 3, 4};
        tensor = Base::TensorBase(data.data(), data.size() * sizeof(int32_t), 
                                {2, 2}, type);
        
        EXPECT_CALL(*mockFS, Access(_, _)).WillOnce(Return(-1));
        EXPECT_CALL(*mockFS, OpenFile(_, _, _)).WillOnce(Return(true));
        
        EXPECT_EQ(Utils::TensorToTxt(outputFile, tensor), SUCCESS);
    }
}

// -------------------- 主测试入口 --------------------
int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}