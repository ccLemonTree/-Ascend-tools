// #include <gtest/gtest.h>
// #include <mockcpp/mockcpp.hpp>
// #include "utils.h"
// #include <fstream>
// #include <limits>
// #include <sstream>
// #include <climits>
// #include <fcntl.h>
// #include <sys/stat.h>
// #include <sys/types.h>
// #include <unistd.h>

// // mock掉File类和cnpy、Base::TensorBase等相关依赖
// namespace {
// class File {
// public:
//     static bool OpenFile(const std::string&, std::ifstream& f, std::ios_base::openmode = std::ifstream::binary) {
//         return false;
//     }
//     static bool OpenFile(const std::string&, std::ofstream& f, std::ios_base::openmode = std::ofstream::binary) {
//         return false;
//     }
// };

// struct aclFloat16 {};
// namespace Base {
//     enum DataType {
//         TENSOR_DTYPE_FLOAT32,
//         TENSOR_DTYPE_FLOAT16,
//         TENSOR_DTYPE_INT8,
//         TENSOR_DTYPE_INT32,
//         TENSOR_DTYPE_UINT8,
//         TENSOR_DTYPE_INT16,
//         TENSOR_DTYPE_UINT16,
//         TENSOR_DTYPE_UINT32,
//         TENSOR_DTYPE_INT64,
//         TENSOR_DTYPE_UINT64,
//         TENSOR_DTYPE_DOUBLE64,
//         TENSOR_DTYPE_BOOL
//     };
//     class TensorBase {
//     public:
//         MOCK_METHOD0(GetShape, std::vector<size_t>());
//         MOCK_METHOD0(GetDataType, int());
//         MOCK_METHOD0(GetBuffer, void*());
//         MOCK_METHOD0(GetByteSize, size_t());
//         MOCK_METHOD0(GetSize, size_t());
//     };
// }
// namespace cnpy {
//     void NpySave(const std::string&, float*, std::vector<size_t>&) { }
//     void NpySave(const std::string&, aclFloat16*, std::vector<size_t>&) { }
//     void NpySave(const std::string&, int8_t*, std::vector<size_t>&) { }
//     void NpySave(const std::string&, int32_t*, std::vector<size_t>&) { }
//     void NpySave(const std::string&, uint8_t*, std::vector<size_t>&) { }
//     void NpySave(const std::string&, int16_t*, std::vector<size_t>&) { }
//     void NpySave(const std::string&, uint16_t*, std::vector<size_t>&) { }
//     void NpySave(const std::string&, uint32_t*, std::vector<size_t>&) { }
//     void NpySave(const std::string&, int64_t*, std::vector<size_t>&) { }
//     void NpySave(const std::string&, uint64_t*, std::vector<size_t>&) { }
//     void NpySave(const std::string&, double*, std::vector<size_t>&) { }
//     void NpySave(const std::string&, bool*, std::vector<size_t>&) { }
// }
// } // namespace

// USING_NAMESPACE_MOCKCPP

// class UtilsTest : public ::testing::Test {
// protected:
//     virtual void SetUp() { MockObject::reset(); }
//     virtual void TearDown() { MockObject::reset(); }
// };

// TEST_F(UtilsTest, CreateRandomNumSuccessAndFail) {
//     // mock open/read/close
//     MOCKER(open).stubs().with(eq("/dev/urandom"), eq(O_RDONLY)).will(returnValue(3));
//     MOCKER(read).stubs().will([](int fd, void* buf, size_t sz){
//         uint8_t* p = (uint8_t*)buf;
//         *p = 123;
//         return (int)sz;
//     });
//     MOCKER(close).stubs().will(returnValue(0));
//     uint8_t val = Utils::CreateRandomNum();
//     ASSERT_EQ(val, 123);

//     // open fail
//     MOCKER(open).stubs().with(eq("/dev/urandom"), eq(O_RDONLY)).will(returnValue(-1));
//     EXPECT_THROW(Utils::CreateRandomNum(), std::runtime_error);
// }

// TEST_F(UtilsTest, SplitString_TrimAndEmpty) {
//     std::string s = "  a  , b  ,c ,";
//     std::vector<std::string> v;
//     Utils::SplitString(s, v, ',');
//     ASSERT_EQ(v.size(), 4);
//     ASSERT_EQ(v[0], "a");
//     ASSERT_EQ(v[1], "b");
//     ASSERT_EQ(v[2], "c");
//     ASSERT_EQ(v[3], "");
// }

// TEST_F(UtilsTest, ModelName_NormalAndIllegal) {
//     std::string s1 = "/foo/bar/model.bin";
//     ASSERT_EQ(Utils::modelName(s1), "model");
//     std::string s2 = "model.bin";
//     ASSERT_EQ(Utils::modelName(s2), "model");
//     std::string s3 = "/model";
//     EXPECT_THROW(Utils::modelName(s3), std::runtime_error);
// }

// TEST_F(UtilsTest, TimeLine_Format) {
//     std::string val = Utils::TimeLine();
//     ASSERT_TRUE(val.size() > 0);
// }

// TEST_F(UtilsTest, PrintCurrentTime_Success) {
//     MOCKER(gettimeofday).stubs().will([](struct timeval* tv, struct timezone* tz){
//         tv->tv_sec = 1620000000;
//         tv->tv_usec = 123456;
//         return 0;
//     });
//     MOCKER(localtime).stubs().will([](const time_t* t){
//         static struct tm tm_val = {0};
//         tm_val.tm_year = 123; // 2023
//         tm_val.tm_mon = 4;
//         tm_val.tm_mday = 20;
//         tm_val.tm_hour = 10;
//         tm_val.tm_min = 9;
//         tm_val.tm_sec = 8;
//         return &tm_val;
//     });
//     std::string s = Utils::printCurrentTime();
//     ASSERT_NE(s.find("2023"), std::string::npos);
//     // fail branch (localtime返回nullptr)
//     MOCKER(localtime).stubs().will([](const time_t*){ return (struct tm*)nullptr; });
//     EXPECT_NO_THROW(Utils::printCurrentTime());
// }

// TEST_F(UtilsTest, PrintDiffTime_Normal) {
//     MOCKER(PROMPT_MSG).stubs().will([](const char*, ...){});
//     double ms = Utils::printDiffTime(10, 2);
//     ASSERT_NEAR(ms, 8000.0, 1e-6);
// }

// TEST_F(UtilsTest, SplitStringSimple_Branches) {
//     std::string str = "a:b,c;d:e,f";
//     std::vector<std::string> v;
//     Utils::SplitStringSimple(str, v, ';', ':', ',');
//     ASSERT_EQ(v.size(), 2);
//     ASSERT_EQ(v[0], "c");
//     ASSERT_EQ(v[1], "f");
// }

// TEST_F(UtilsTest, SplitStringWithSemicolonsAndColons) {
//     std::string str = "a:b;c:d";
//     std::vector<std::string> v;
//     Utils::SplitStringWithSemicolonsAndColons(str, v, ';', ':');
//     ASSERT_EQ(v.size(), 2);
//     ASSERT_EQ(v[0], "b");
//     ASSERT_EQ(v[1], "d");
// }

// TEST_F(UtilsTest, SplitStringWithPunctuation) {
//     std::string s = "a,b,c";
//     std::vector<std::string> v;
//     Utils::SplitStringWithPunctuation(s, v, ',');
//     ASSERT_EQ(v.size(), 3);
//     ASSERT_EQ(v[0], "a");
//     ASSERT_EQ(v[2], "c");
// }

// TEST_F(UtilsTest, SplitStingGetNameDimsMulMap_SuccessAndFail) {
//     std::vector<std::string> in = {"a:2,3"};
//     std::map<std::string, int64_t> m;
//     ASSERT_EQ(Utils::SplitStingGetNameDimsMulMap(in, m), UtilsResult::SUCCESS);
//     ASSERT_EQ(m["a"], 6);

//     // fail: no colon
//     in = {"a"};
//     ASSERT_EQ(Utils::SplitStingGetNameDimsMulMap(in, m), UtilsResult::FAILED);

//     // fail: invalid argument
//     in = {"a:x"};
//     ASSERT_EQ(Utils::SplitStingGetNameDimsMulMap(in, m), UtilsResult::FAILED);

//     // fail: out_of_range
//     in = {"a:99999999999999999999999999999999999999999999999999999"};
//     ASSERT_EQ(Utils::SplitStingGetNameDimsMulMap(in, m), UtilsResult::FAILED);
// }

// TEST_F(UtilsTest, ReadBinFileToMemory_AllBranches) {
//     char buf[100] = {0};
//     size_t offset = 0;
//     std::string f = "x.bin";
//     // open fail
//     MOCKER(File::OpenFile).stubs().will(returnValue(false));
//     ASSERT_EQ(Utils::ReadBinFileToMemory(f, buf, sizeof(buf), offset), UtilsResult::FAILED);

//     // open success, empty file
//     MOCKER(File::OpenFile).stubs().will([](const std::string&, std::ifstream&, std::ios_base::openmode){ return true; });
//     MOCKER(std::ifstream::seekg).stubs().will([](std::ifstream*, std::streamoff, std::ios_base::seekdir){});
//     MOCKER(std::ifstream::tellg).stubs().will([](std::ifstream*){ return std::ios::pos_type(0); });
//     ASSERT_EQ(Utils::ReadBinFileToMemory(f, buf, sizeof(buf), offset), UtilsResult::FAILED);

//     // file size too big
//     static std::ifstream g_binfile;
//     MOCKER(std::ifstream::seekg).stubs().will([](std::ifstream*, std::streamoff, std::ios_base::seekdir){});
//     MOCKER(std::ifstream::tellg).stubs().will([](std::ifstream*){ return std::ios::pos_type(10); });
//     offset = 95; // size=100, offset+size=105>100
//     ASSERT_EQ(Utils::ReadBinFileToMemory(f, buf, 100, offset), UtilsResult::FAILED);

//     // ptr is nullptr
//     offset = 0;
//     ASSERT_EQ(Utils::ReadBinFileToMemory(f, nullptr, 100, offset), UtilsResult::FAILED);

//     // success
//     offset = 0;
//     ASSERT_EQ(Utils::ReadBinFileToMemory(f, buf, 100, offset), UtilsResult::FAILED); // 因为mock未实现read
// }

// TEST_F(UtilsTest, FillFileContentToMemory) {
//     char buf[10];
//     size_t offset = 0;
//     MOCKER(Utils::ReadBinFileToMemory).stubs().will(returnValue(UtilsResult::FAILED));
//     ASSERT_EQ(Utils::FillFileContentToMemory("file", buf, 10, offset), UtilsResult::FAILED);
//     MOCKER(Utils::ReadBinFileToMemory).stubs().will(returnValue(UtilsResult::SUCCESS));
//     ASSERT_EQ(Utils::FillFileContentToMemory("file", buf, 10, offset), UtilsResult::SUCCESS);
// }

// TEST_F(UtilsTest, MergeStr) {
//     std::vector<std::string> v = {"a","b","c"};
//     ASSERT_EQ(Utils::MergeStr(v, ","), "a,b,c");
//     ASSERT_EQ(Utils::MergeStr(std::vector<std::string>{}, ","), "");
// }

// TEST_F(UtilsTest, GetPrefix) {
//     ASSERT_EQ(Utils::GetPrefix("out", "/foo/bar/x.bin", ".bin"), "out/x_");
//     ASSERT_EQ(Utils::GetPrefix("out", "x.npy", ".npy"), "out/x_");
//     ASSERT_EQ(Utils::GetPrefix("out", "x", ".npy"), "out/x_");
// }

// TEST_F(UtilsTest, RemoveSlash) {
//     ASSERT_EQ(Utils::RemoveSlash("a/b/c"), "abc");
//     ASSERT_EQ(Utils::RemoveSlash("abc"), "abc");
// }

// TEST_F(UtilsTest, CreateDynamicShapeDims) {
//     std::vector<size_t> v = {1,2,3};
//     ASSERT_EQ(Utils::CreateDynamicShapeDims("a", v), "a:1,2,3");
// }

// TEST_F(UtilsTest, TensorToNumpy_Branches) {
//     Base::TensorBase t;
//     std::vector<size_t> shape{2,2};
//     MOCKER(t.GetShape).stubs().will(returnValue(shape));
//     MOCKER(t.GetBuffer).stubs().will(returnValue((void*)nullptr));
//     MOCKER(t.GetDataType).stubs().will(returnValue(Base::TENSOR_DTYPE_FLOAT32));
//     ASSERT_EQ(Utils::TensorToNumpy("file", t), UtilsResult::SUCCESS);

//     // test all types
//     std::vector<int> types = {
//         Base::TENSOR_DTYPE_FLOAT16, Base::TENSOR_DTYPE_INT8, Base::TENSOR_DTYPE_INT32, Base::TENSOR_DTYPE_UINT8, Base::TENSOR_DTYPE_INT16,
//         Base::TENSOR_DTYPE_UINT16, Base::TENSOR_DTYPE_UINT32, Base::TENSOR_DTYPE_INT64, Base::TENSOR_DTYPE_UINT64, Base::TENSOR_DTYPE_DOUBLE64, Base::TENSOR_DTYPE_BOOL
//     };
//     for (int ty : types) {
//         MOCKER(t.GetDataType).stubs().will(returnValue(ty));
//         ASSERT_EQ(Utils::TensorToNumpy("file", t), UtilsResult::SUCCESS);
//     }
//     // 失败类型
//     MOCKER(t.GetDataType).stubs().will(returnValue(-1));
//     ASSERT_EQ(Utils::TensorToNumpy("file", t), UtilsResult::FAILED);
// }

// TEST_F(UtilsTest, TensorToBin_FailAndSuccess) {
//     Base::TensorBase t;
//     MOCKER(access).stubs().will(returnValue(0));
//     MOCKER(remove).stubs().will(returnValue(-1));
//     ASSERT_EQ(Utils::TensorToBin("file", t), UtilsResult::FAILED);
//     MOCKER(remove).stubs().will(returnValue(0));
//     MOCKER(File::OpenFile).stubs().will(returnValue(false));
//     ASSERT_EQ(Utils::TensorToBin("file", t), UtilsResult::FAILED);
// }

// TEST_F(UtilsTest, TensorToTxt_Branches) {
//     Base::TensorBase t;
//     MOCKER(access).stubs().will(returnValue(0));
//     MOCKER(remove).stubs().will(returnValue(0));
//     MOCKER(File::OpenFile).stubs().will(returnValue(true));
//     std::vector<size_t> shape = {2,2};
//     MOCKER(t.GetShape).stubs().will(returnValue(shape));
//     MOCKER(t.GetSize).stubs().will(returnValue(4));
//     MOCKER(t.GetBuffer).stubs().will(returnValue((void*)(new float[4]{1,2,3,4})));
//     std::vector<int> types = {
//         Base::TENSOR_DTYPE_FLOAT32, Base::TENSOR_DTYPE_FLOAT16, Base::TENSOR_DTYPE_INT8, Base::TENSOR_DTYPE_INT32, Base::TENSOR_DTYPE_UINT8, Base::TENSOR_DTYPE_INT16,
//         Base::TENSOR_DTYPE_UINT16, Base::TENSOR_DTYPE_UINT32, Base::TENSOR_DTYPE_INT64, Base::TENSOR_DTYPE_UINT64, Base::TENSOR_DTYPE_DOUBLE64, Base::TENSOR_DTYPE_BOOL
//     };
//     for (int ty : types) {
//         MOCKER(t.GetDataType).stubs().will(returnValue(ty));
//         ASSERT_EQ(Utils::TensorToTxt("file", t), UtilsResult::SUCCESS);
//     }
//     MOCKER(t.GetDataType).stubs().will(returnValue(-1));
//     ASSERT_EQ(Utils::TensorToTxt("file", t), UtilsResult::FAILED);
// }

// TEST_F(UtilsTest, TailContain) {
//     ASSERT_TRUE(Utils::TailContain("abc.bin",".bin"));
//     ASSERT_FALSE(Utils::TailContain("abc",".bin"));
// }

// TEST_F(UtilsTest, IsValidInteger) {
//     ASSERT_TRUE(Utils::IsValidInteger("123"));
//     ASSERT_FALSE(Utils::IsValidInteger("abc"));
//     ASSERT_FALSE(Utils::IsValidInteger(""));
//     ASSERT_FALSE(Utils::IsValidInteger("123a"));
//     ASSERT_FALSE(Utils::IsValidInteger(std::to_string(LONG_MAX) + "0"));
// }

// TEST_F(UtilsTest, SplitStringByComma) {
//     ASSERT_EQ(Utils::SplitStringByComma("1,2,3").size(), 3);
//     EXPECT_THROW(Utils::SplitStringByComma(std::string(2000, '1')), std::runtime_error);
// }

// TEST_F(UtilsTest, IsDymShapeValid) {
//     ASSERT_TRUE(Utils::IsDymShapeValid("1,23,456"));
//     ASSERT_FALSE(Utils::IsDymShapeValid(""));
//     ASSERT_FALSE(Utils::IsDymShapeValid("0,23"));
//     ASSERT_FALSE(Utils::IsDymShapeValid("1,9999999999999"));
//     ASSERT_FALSE(Utils::IsDymShapeValid(std::string(2000, '1')));
// }

// TEST_F(UtilsTest, IsInputNameValidChar) {
//     ASSERT_TRUE(Utils::IsInputNameValidChar("abc_./-"));
//     ASSERT_FALSE(Utils::IsInputNameValidChar("abc$"));
// }

// TEST_F(UtilsTest, IsLegalDymString) {
//     // 正常情况
//     ASSERT_TRUE(Utils::IsLegalDymString("abc:1,2,3"));
//     // 长度超限
//     ASSERT_FALSE(Utils::IsLegalDymString(std::string(5000, 'a')));
//     // 列表超限
//     std::string s = "a:1";
//     for (int i = 0; i < 1100; ++i) s += ";a:1";
//     ASSERT_FALSE(Utils::IsLegalDymString(s));
//     // 个数不对
//     ASSERT_FALSE(Utils::IsLegalDymString("abc"));
//     // 名称非法
//     ASSERT_FALSE(Utils::IsLegalDymString("ab$:1"));
//     // 值非法
//     ASSERT_FALSE(Utils::IsLegalDymString("abc:0"));
//     // 名称长度非法
//     ASSERT_FALSE(Utils::IsLegalDymString(std::string(300, 'a') + ":1"));
// }

// int main(int argc, char **argv) {
//     ::testing::InitGoogleTest(&argc, argv);
//     return RUN_ALL_TESTS();
// }