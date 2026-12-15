/**
 * DeepDetect
 * Copyright (c) 2026 Pixel Forensics, Inc.
 *
 * This file is part of deepdetect.
 *
 * deepdetect is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * deepdetect is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with deepdetect.  If not, see <http://www.gnu.org/licenses/>.
 */

#include "deepdetect.h"
#include "backends/onnxruntime/onnxruntimeinputconns.h"
#include "jsonapi.h"
#include <gtest/gtest.h>
#include <fstream>
#include <sys/stat.h>
#include "utils/fileops.hpp"

using namespace dd;

static std::string ok_str = "{\"status\":{\"code\":200,\"msg\":\"OK\"}}";
static std::string created_str
    = "{\"status\":{\"code\":201,\"msg\":\"Created\"}}";
static std::string bad_param_str
    = "{\"status\":{\"code\":400,\"msg\":\"BadRequest\"}}";
static std::string not_found_str
    = "{\"status\":{\"code\":404,\"msg\":\"NotFound\"}}";

static std::string resnet_onnx_repo = "../examples/trt/resnet_onnx_trt/";
static std::string yolox_onnx_repo = "../examples/trt/yolox_onnx_trt_nowrap/";
static std::string cyclegan_onnx_repo
    = "../examples/trt/cyclegan_resnet_attn_onnx_trt/";

TEST(onnxruntimeapi, pack_transformed_image_layout)
{
  ImgONNXRuntimeInputFileConn input;
  input._bw = true;
  input._images.emplace_back(2, 3, CV_8UC4, cv::Scalar(1, 2, 3, 4));
  input._images.emplace_back(2, 3, CV_8UC4, cv::Scalar(5, 6, 7, 8));
  const auto shape = input.batch_shape(2);
  ASSERT_EQ((std::array<int, 3>{ 4, 2, 3 }), shape);
  input.process_batch(2, 2 * shape[0] * shape[1] * shape[2], nullptr);
  ASSERT_EQ(input._buf.size(), 48u);
  for (size_t i = 0; i < input._buf.size(); ++i)
    EXPECT_EQ(input._buf[i], 1 + i / 6);
}

TEST(onnxruntimeapi, reject_mixed_transformed_layouts)
{
  ImgONNXRuntimeInputFileConn input;
  input._images.emplace_back(2, 3, CV_8UC3);
  input._images.emplace_back(2, 3, CV_8UC4);
  EXPECT_THROW(input.batch_shape(2), InputConnectorBadParamException);
  input._images[1] = cv::Mat(3, 2, CV_8UC3);
  EXPECT_THROW(input.batch_shape(2), InputConnectorBadParamException);
}

TEST(onnxruntimeapi, service_predict_classification)
{
  // create service
  JsonAPI japi;
  std::string sname = "ort_cls";
  std::string jstr
      = "{\"mllib\":\"onnxruntime\",\"description\":\"Test onnxruntime "
        "classification\",\"type\":\"supervised\",\"model\":{\"repository\":\""
        + resnet_onnx_repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "224,\"width\":224,\"rgb\":true,\"scale\":0.0039},\"mllib\":{"
          "\"gpu\":false,\"max_batch_size\":1,\"nclasses\":1000}}}";
  std::string joutstr = japi.jrender(japi.service_create(sname, jstr));
  ASSERT_EQ(created_str, joutstr);

  // predict
  std::string jpredictstr
      = "{\"service\":\"" + sname
        + "\",\"parameters\":{\"input\":{\"height\":224,"
          "\"width\":224},\"output\":{\"best\":1}},\"data\":[\""
        + resnet_onnx_repo + "cat.jpg\"]}";
  joutstr = japi.jrender(japi.service_predict(jpredictstr));
  JDoc jd;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());

  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(200, jd["status"]["code"].GetInt());
  ASSERT_TRUE(jd["body"]["predictions"].IsArray());

  std::string cl1
      = jd["body"]["predictions"][0]["classes"][0]["cat"].GetString();
  ASSERT_EQ(cl1, "n02123159 tiger cat");
  ASSERT_TRUE(jd["body"]["predictions"][0]["classes"][0]["prob"].GetDouble()
              > 0.3);

  // delete
  jstr = "{\"clear\":\"lib\"}";
  joutstr = japi.jrender(japi.service_delete(sname, jstr));
  ASSERT_EQ(ok_str, joutstr);
}

TEST(onnxruntimeapi, service_predict_bbox)
{
  // create service with template="yolox" to decode [batch, 8400, 85] + NMS
  JsonAPI japi;
  std::string sname = "ort_det";
  std::string jstr
      = "{\"mllib\":\"onnxruntime\",\"description\":\"Test onnxruntime "
        "detection\",\"type\":\"supervised\",\"model\":{\"repository\":\""
        + yolox_onnx_repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "640,\"width\":640,\"rgb\":true},\"mllib\":{\"template\":\"yolox\","
          "\"gpu\":false,\"max_batch_size\":2,\"nclasses\":81}}}";
  std::string joutstr = japi.jrender(japi.service_create(sname, jstr));
  ASSERT_EQ(created_str, joutstr);

  // multi-batch predict
  std::string jpredictstr
      = "{\"service\":\"" + sname
        + "\",\"parameters\":{\"input\":{},\"output\":{\"bbox\":true,"
          "\"confidence_threshold\":0.8}},\"data\":[\""
        + resnet_onnx_repo + "cat.jpg\",\"" + yolox_onnx_repo + "dog.jpg\"]}";
  joutstr = japi.jrender(japi.service_predict(jpredictstr));
  JDoc jd;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());

  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(200, jd["status"]["code"].GetInt());
  ASSERT_TRUE(jd["body"]["predictions"].IsArray());
  ASSERT_EQ(jd["body"]["predictions"].Size(), 2);

  uint32_t cat_id = jd["body"]["predictions"][0]["uri"].GetString()
                            == (resnet_onnx_repo + "cat.jpg")
                        ? 0
                        : 1;
  uint32_t dog_id = 1 - cat_id;

  // Check first prediction (cat)
  auto &preds = jd["body"]["predictions"][cat_id]["classes"];
  ASSERT_EQ(preds.Size(), 1);
  std::string cl1 = preds[0]["cat"].GetString();
  ASSERT_EQ(cl1, "16");
  ASSERT_TRUE(preds[0]["prob"].GetDouble() > 0.8);

  auto &bbox = preds[0]["bbox"];
  ASSERT_TRUE(bbox["xmin"].GetDouble() < 50 && bbox["xmax"].GetDouble() > 200
              && bbox["ymin"].GetDouble() < 50
              && bbox["ymax"].GetDouble() > 200);

  // Check second prediction (dog)
  auto &preds2 = jd["body"]["predictions"][dog_id]["classes"];
  ASSERT_EQ(preds2.Size(), 1);
  std::string cl2 = preds2[0]["cat"].GetString();
  ASSERT_EQ(cl2, "17");
  ASSERT_TRUE(preds2[0]["prob"].GetDouble() > 0.8);

  auto &bbox2 = preds2[0]["bbox"];
  ASSERT_TRUE(bbox2["xmin"].GetDouble() >= 0.0
              && bbox2["xmax"].GetDouble() > bbox2["xmin"].GetDouble()
              && bbox2["ymin"].GetDouble() >= 0.0
              && bbox2["ymax"].GetDouble() > bbox2["ymin"].GetDouble());

  // delete
  jstr = "{\"clear\":\"lib\"}";
  joutstr = japi.jrender(japi.service_delete(sname, jstr));
  ASSERT_EQ(ok_str, joutstr);
}

TEST(onnxruntimeapi, service_predict_bbox_invalid_shape)
{
  // create service without template="yolox" so backend expects [batch,
  // max_dets, 7]
  JsonAPI japi;
  std::string sname = "ort_det_invalid";
  std::string jstr
      = "{\"mllib\":\"onnxruntime\",\"description\":\"Test invalid bbox "
        "shape\",\"type\":\"supervised\",\"model\":{\"repository\":\""
        + yolox_onnx_repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "640,\"width\":640,\"rgb\":true},\"mllib\":{\"gpu\":false,"
          "\"bbox\":true,\"max_batch_size\":2,\"nclasses\":81}}}";
  std::string joutstr = japi.jrender(japi.service_create(sname, jstr));
  ASSERT_EQ(created_str, joutstr);

  std::string jpredictstr
      = "{\"service\":\"" + sname
        + "\",\"parameters\":{\"input\":{},\"output\":{\"bbox\":true}},"
          "\"data\":[\""
        + resnet_onnx_repo + "cat.jpg\",\"" + yolox_onnx_repo + "dog.jpg\"]}";
  joutstr = japi.jrender(japi.service_predict(jpredictstr));
  JDoc jd;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());

  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(400, jd["status"]["code"].GetInt());

  // delete
  jstr = "{\"clear\":\"lib\"}";
  joutstr = japi.jrender(japi.service_delete(sname, jstr));
  ASSERT_EQ(ok_str, joutstr);
}

TEST(onnxruntimeapi, service_predict_extract_layer)
{
  // create service
  JsonAPI japi;
  std::string sname = "ort_extract";
  std::string jstr
      = "{\"mllib\":\"onnxruntime\",\"description\":\"Test onnxruntime "
        "feature extraction\",\"type\":\"supervised\",\"model\":{"
        "\"repository\":\""
        + cyclegan_onnx_repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "360,\"width\":360},\"mllib\":{\"gpu\":false,"
          "\"max_batch_size\":1}}}";
  std::string joutstr = japi.jrender(japi.service_create(sname, jstr));
  ASSERT_EQ(created_str, joutstr);

  // predict extracting raw tensor values
  std::string jpredictstr
      = "{\"service\":\"" + sname
        + "\",\"parameters\":{\"input\":{\"height\":360,"
          "\"width\":360,\"rgb\":true,\"scale\":0.00392,\"mean\":[0.5,0.5,0.5]"
          ",\"std\":[0.5,0.5,0.5]},\"output\":{},\"mllib\":{\"extract_layer\":"
          "\"last\"}},\"data\":[\""
        + cyclegan_onnx_repo + "horse.jpg\"]}";
  joutstr = japi.jrender(japi.service_predict(jpredictstr));
  JDoc jd;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());

  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(200, jd["status"]["code"].GetInt());
  ASSERT_TRUE(jd["body"]["predictions"].IsArray());
  ASSERT_TRUE(jd["body"]["predictions"][0]["vals"].IsArray());

  // 360 x 360 x 3 = 388800 expected float values in the output tensor
  ASSERT_EQ(jd["body"]["predictions"][0]["vals"].Size(), 360 * 360 * 3);

  // delete
  jstr = "{\"clear\":\"lib\"}";
  joutstr = japi.jrender(japi.service_delete(sname, jstr));
  ASSERT_EQ(ok_str, joutstr);
}

#if !defined(APPLE) && !defined(USE_ONNXRUNTIME_CPU_ONLY)
TEST(onnxruntimeapi, service_predict_gpu)
{
  // create GPU service
  JsonAPI japi;
  std::string sname = "ort_gpu_det";
  std::string jstr
      = "{\"mllib\":\"onnxruntime\",\"description\":\"Test onnxruntime GPU "
        "execution\",\"type\":\"supervised\",\"model\":{\"repository\":\""
        + yolox_onnx_repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "640,\"width\":640,\"rgb\":true},\"mllib\":{\"template\":\"yolox\","
          "\"gpu\":true,\"gpuid\":0,\"max_batch_size\":2,\"nclasses\":81}}}";
  std::string joutstr = japi.jrender(japi.service_create(sname, jstr));
  ASSERT_EQ(created_str, joutstr);

  // predict with CPU input preprocessing + CUDA Execution Provider
  std::string jpredictstr
      = "{\"service\":\"" + sname
        + "\",\"parameters\":{\"input\":{},\"output\":{\"bbox\":true,"
          "\"confidence_threshold\":0.8}},\"data\":[\""
        + resnet_onnx_repo + "cat.jpg\",\"" + yolox_onnx_repo + "dog.jpg\"]}";
  joutstr = japi.jrender(japi.service_predict(jpredictstr));
  JDoc jd;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());

  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(200, jd["status"]["code"].GetInt());
  ASSERT_TRUE(jd["body"]["predictions"].IsArray());
  ASSERT_EQ(jd["body"]["predictions"].Size(), 2);

  uint32_t cat_id = jd["body"]["predictions"][0]["uri"].GetString()
                            == (resnet_onnx_repo + "cat.jpg")
                        ? 0
                        : 1;
  auto &preds = jd["body"]["predictions"][cat_id]["classes"];
  ASSERT_EQ(preds.Size(), 1);
  ASSERT_EQ(std::string(preds[0]["cat"].GetString()), "16");
  ASSERT_TRUE(preds[0]["prob"].GetDouble() > 0.8);
  auto &bbox = preds[0]["bbox"];
  ASSERT_TRUE(bbox["xmin"].GetDouble() < 50 && bbox["xmax"].GetDouble() > 200
              && bbox["ymin"].GetDouble() < 50
              && bbox["ymax"].GetDouble() > 200);

#ifdef USE_CUDA_CV
  // predict with GPU input preprocessing (GpuMatToORTBuffer) + zero-copy CUDA
  // tensor
  jpredictstr = "{\"service\":\"" + sname
                + "\",\"parameters\":{\"input\":{\"cuda\":true},\"output\":{"
                  "\"bbox\":true,\"confidence_threshold\":0.8}},\"data\":[\""
                + resnet_onnx_repo + "cat.jpg\",\"" + yolox_onnx_repo
                + "dog.jpg\"]}";
  joutstr = japi.jrender(japi.service_predict(jpredictstr));
  jd = JDoc();
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());

  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(200, jd["status"]["code"].GetInt());
  ASSERT_TRUE(jd["body"]["predictions"].IsArray());
  ASSERT_EQ(jd["body"]["predictions"].Size(), 2);

  cat_id = jd["body"]["predictions"][0]["uri"].GetString()
                   == (resnet_onnx_repo + "cat.jpg")
               ? 0
               : 1;
  uint32_t dog_id2 = 1 - cat_id;

  auto &preds_cat = jd["body"]["predictions"][cat_id]["classes"];
  ASSERT_EQ(preds_cat.Size(), 1);
  ASSERT_EQ(std::string(preds_cat[0]["cat"].GetString()), "16");
  ASSERT_TRUE(preds_cat[0]["prob"].GetDouble() > 0.8);
  auto &bbox_cat = preds_cat[0]["bbox"];
  ASSERT_TRUE(bbox_cat["xmin"].GetDouble() < 50
              && bbox_cat["xmax"].GetDouble() > 200
              && bbox_cat["ymin"].GetDouble() < 50
              && bbox_cat["ymax"].GetDouble() > 200);

  auto &preds_dog = jd["body"]["predictions"][dog_id2]["classes"];
  ASSERT_GE(preds_dog.Size(), 1);
  ASSERT_EQ(std::string(preds_dog[0]["cat"].GetString()), "17");
  ASSERT_TRUE(preds_dog[0]["prob"].GetDouble() > 0.8);
#endif

  // delete
  jstr = "{\"clear\":\"lib\"}";
  joutstr = japi.jrender(japi.service_delete(sname, jstr));
  ASSERT_EQ(ok_str, joutstr);
}
TEST(onnxruntimeapi, service_predict_gpu_params)
{
  // create GPU service with CUDA specific tuning parameters
  JsonAPI japi;
  std::string sname = "ort_gpu_params";
  std::string jstr
      = "{\"mllib\":\"onnxruntime\",\"description\":\"Test onnxruntime GPU "
        "tuning "
        "parameters\",\"type\":\"supervised\",\"model\":{\"repository\":\""
        + yolox_onnx_repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "640,\"width\":640,\"rgb\":true},\"mllib\":{\"template\":\"yolox\","
          "\"gpu\":true,\"gpuid\":0,\"max_batch_size\":2,\"nclasses\":81,"
          "\"arena_extend_strategy\":\"kSameAsRequested\","
          "\"cudnn_conv_algo_search\":\"heuristic\","
          "\"gpu_mem_limit\":2048,"
          "\"enable_cuda_graph\":true,"
          "\"cudnn_conv_use_max_workspace\":false}}}";

  std::string joutstr = japi.jrender(japi.service_create(sname, jstr));
  ASSERT_EQ(created_str, joutstr);

  // predict to verify CUDA options don't crash cuDNN initialization
  std::string jpredictstr
      = "{\"service\":\"" + sname
        + "\",\"parameters\":{\"input\":{},\"output\":{\"bbox\":true,"
          "\"confidence_threshold\":0.8}},\"data\":[\""
        + resnet_onnx_repo + "cat.jpg\",\"" + yolox_onnx_repo + "dog.jpg\"]}";
  joutstr = japi.jrender(japi.service_predict(jpredictstr));
  JDoc jd;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());

  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(200, jd["status"]["code"].GetInt());
  ASSERT_TRUE(jd["body"]["predictions"].IsArray());

  // delete
  jstr = "{\"clear\":\"lib\"}";
  joutstr = japi.jrender(japi.service_delete(sname, jstr));
  ASSERT_EQ(ok_str, joutstr);
}
TEST(onnxruntimeapi, service_predict_invalid_cuda_params)
{
  JsonAPI japi;
  std::string sname = "ort_invalid_cuda";
  std::string jstr
      = "{\"mllib\":\"onnxruntime\",\"description\":\"Test invalid CUDA "
        "params\","
        "\"type\":\"supervised\",\"model\":{\"repository\":\""
        + resnet_onnx_repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "224,\"width\":224},\"mllib\":{\"gpu\":true,"
          "\"arena_extend_strategy\":\"bad_strategy\","
          "\"cudnn_conv_algo_search\":\"bad_search\"}}}";

  // service creation should fail due to MLLibInternalException
  std::string joutstr = japi.jrender(japi.service_create(sname, jstr));
  JDoc jd;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());
  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_NE(201, jd["status"]["code"].GetInt());

  // Cleanup: attempt to delete the service just in case partial state was
  // registered
  jstr = "{\"clear\":\"lib\"}";
  japi.service_delete(sname, jstr);
}
#endif

TEST(onnxruntimeapi, service_predict_bbox_7col)
{
  // Create a minimal [1, 3, 7] detection ONNX model + corresp.txt in /tmp
  std::string repo = "/tmp/dd_ort_det_7col/";
  mkdir(repo.c_str(), 0755);

  // Constant node outputting float[1, 3, 7]:
  //   row 0: [0.0, 1.0, 0.95, 0.1, 0.2, 0.5, 0.6] (valid detection)
  //   row 1: [0.0, 2.0, 0.20, 0.0, 0.0, 1.0, 1.0] (below conf threshold 0.5)
  //   row 2: [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] (padding sentinel)
  static const uint8_t kDetOnnxModel[] = {
    0x08, 0x07, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x0b, 0x3a, 0xe3, 0x01, 0x0a,
    0x90, 0x01, 0x12, 0x0d, 0x64, 0x65, 0x74, 0x65, 0x63, 0x74, 0x69, 0x6f,
    0x6e, 0x5f, 0x6f, 0x75, 0x74, 0x22, 0x08, 0x43, 0x6f, 0x6e, 0x73, 0x74,
    0x61, 0x6e, 0x74, 0x2a, 0x75, 0x0a, 0x05, 0x76, 0x61, 0x6c, 0x75, 0x65,
    0x2a, 0x69, 0x08, 0x01, 0x08, 0x03, 0x08, 0x07, 0x10, 0x01, 0x42, 0x09,
    0x63, 0x6f, 0x6e, 0x73, 0x74, 0x5f, 0x6f, 0x75, 0x74, 0x4a, 0x54, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3f, 0x33, 0x33, 0x73, 0x3f, 0xcd,
    0xcc, 0xcc, 0x3d, 0xcd, 0xcc, 0x4c, 0x3e, 0x00, 0x00, 0x00, 0x3f, 0x9a,
    0x99, 0x19, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0xcd,
    0xcc, 0x4c, 0x3e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x80, 0x3f, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x80, 0xbf, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xa0,
    0x01, 0x04, 0x12, 0x08, 0x74, 0x65, 0x73, 0x74, 0x5f, 0x64, 0x65, 0x74,
    0x5a, 0x1f, 0x0a, 0x05, 0x69, 0x6e, 0x70, 0x75, 0x74, 0x12, 0x16, 0x0a,
    0x14, 0x08, 0x01, 0x12, 0x10, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x02, 0x08,
    0x03, 0x0a, 0x02, 0x08, 0x08, 0x0a, 0x02, 0x08, 0x08, 0x62, 0x23, 0x0a,
    0x0d, 0x64, 0x65, 0x74, 0x65, 0x63, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x6f,
    0x75, 0x74, 0x12, 0x12, 0x0a, 0x10, 0x08, 0x01, 0x12, 0x0c, 0x0a, 0x02,
    0x08, 0x01, 0x0a, 0x02, 0x08, 0x03, 0x0a, 0x02, 0x08, 0x07
  };

  {
    std::ofstream mf(repo + "model.onnx", std::ios::binary);
    mf.write(reinterpret_cast<const char *>(kDetOnnxModel),
             sizeof(kDetOnnxModel));
    std::ofstream cf(repo + "corresp.txt");
    cf << "0 background\n1 cat\n2 dog\n";
  }

  JsonAPI japi;
  std::string sname = "ort_det_7col";
  std::string jstr
      = "{\"mllib\":\"onnxruntime\",\"description\":\"Test 7-col bbox "
        "output\",\"type\":\"supervised\",\"model\":{\"repository\":\""
        + repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "8,\"width\":8,\"rgb\":true},\"mllib\":{\"gpu\":false,"
          "\"bbox\":true,\"max_batch_size\":1,\"nclasses\":3}}}";
  std::string joutstr = japi.jrender(japi.service_create(sname, jstr));
  ASSERT_EQ(created_str, joutstr);

  std::string jpredictstr
      = "{\"service\":\"" + sname
        + "\",\"parameters\":{\"input\":{},\"output\":{\"bbox\":true,"
          "\"confidence_threshold\":0.5}},\"data\":[\""
        + resnet_onnx_repo + "cat.jpg\"]}";
  joutstr = japi.jrender(japi.service_predict(jpredictstr));
  JDoc jd;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());

  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(200, jd["status"]["code"].GetInt());
  auto &preds = jd["body"]["predictions"][0]["classes"];
  ASSERT_EQ(preds.Size(), 1);
  ASSERT_EQ(std::string(preds[0]["cat"].GetString()), "cat");
  ASSERT_NEAR(preds[0]["prob"].GetDouble(), 0.95, 1e-4);

  auto &bbox = preds[0]["bbox"];
  ASSERT_TRUE(bbox["xmin"].GetDouble() > 0.0
              && bbox["xmax"].GetDouble() > bbox["xmin"].GetDouble()
              && bbox["ymin"].GetDouble() > 0.0
              && bbox["ymax"].GetDouble() > bbox["ymin"].GetDouble());

  joutstr = japi.jrender(japi.service_delete(sname, "{\"clear\":\"lib\"}"));
  ASSERT_EQ(ok_str, joutstr);
  fileops::remove_dir(repo);
}

TEST(onnxruntimeapi, service_predict_cpu_params)
{
  // create service with explicit CPU and global session configuration flags
  JsonAPI japi;
  std::string sname = "ort_cpu_params";
  std::string jstr
      = "{\"mllib\":\"onnxruntime\",\"description\":\"Test onnxruntime "
        "CPU configuration "
        "params\",\"type\":\"supervised\",\"model\":{\"repository\":\""
        + resnet_onnx_repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "224,\"width\":224,\"rgb\":true,\"scale\":0.0039},\"mllib\":{"
          "\"gpu\":false,\"max_batch_size\":1,\"nclasses\":1000,"
          "\"ort_log_level\":\"info\",\"enable_cpu_mem_arena\":false,"
          "\"enable_mem_pattern\":false,\"execution_mode\":\"parallel\","
          "\"inter_op_threads\":2,\"allow_spinning\":false}}}";

  std::string joutstr = japi.jrender(japi.service_create(sname, jstr));
  ASSERT_EQ(created_str, joutstr);

  // predict to verify session executes successfully with these flags
  std::string jpredictstr
      = "{\"service\":\"" + sname
        + "\",\"parameters\":{\"input\":{\"height\":224,"
          "\"width\":224},\"output\":{\"best\":1}},\"data\":[\""
        + resnet_onnx_repo + "cat.jpg\"]}";
  joutstr = japi.jrender(japi.service_predict(jpredictstr));
  JDoc jd;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());

  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(200, jd["status"]["code"].GetInt());
  ASSERT_TRUE(jd["body"]["predictions"].IsArray());

  // delete
  jstr = "{\"clear\":\"lib\"}";
  joutstr = japi.jrender(japi.service_delete(sname, jstr));
  ASSERT_EQ(ok_str, joutstr);
}
TEST(onnxruntimeapi, service_predict_invalid_exec_mode)
{
  JsonAPI japi;
  std::string sname = "ort_invalid_exec";
  std::string jstr
      = "{\"mllib\":\"onnxruntime\",\"description\":\"Test invalid exec "
        "mode\","
        "\"type\":\"supervised\",\"model\":{\"repository\":\""
        + resnet_onnx_repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "224,\"width\":224},\"mllib\":{\"gpu\":false,"
          "\"execution_mode\":\"invalid_mode\"}}}";

  // service creation should fail with 400 BadRequest or 500 InternalError due
  // to MLLibInternalException
  std::string joutstr = japi.jrender(japi.service_create(sname, jstr));
  JDoc jd;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());
  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_NE(201, jd["status"]["code"].GetInt());

  // Cleanup: attempt to delete the service just in case partial state was
  // registered
  jstr = "{\"clear\":\"lib\"}";
  japi.service_delete(sname, jstr);
}

TEST(onnxruntimeapi, service_predict_profiling)
{
  JsonAPI japi;
  std::string sname = "ort_profiling";

  // 1. Create service with profiling enabled
  std::string jstr
      = "{\"mllib\":\"onnxruntime\",\"description\":\"Test onnxruntime "
        "profiling "
        "execution\",\"type\":\"supervised\",\"model\":{\"repository\":\""
        + resnet_onnx_repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "224,\"width\":224},\"mllib\":{\"gpu\":false,\"max_batch_size\":1,"
          "\"enable_profiling\":true}}}";

  std::string joutstr = japi.jrender(japi.service_create(sname, jstr));
  ASSERT_EQ(created_str, joutstr);

  // 2. Run a prediction to populate the trace buffer
  std::string jpredictstr = "{\"service\":\"" + sname
                            + "\",\"parameters\":{\"input\":{\"height\":224,"
                              "\"width\":224}},\"data\":[\""
                            + resnet_onnx_repo + "cat.jpg\"]}";
  joutstr = japi.jrender(japi.service_predict(jpredictstr));
  JDoc jd;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());

  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(200, jd["status"]["code"].GetInt());

  // 3. Delete the service to destroy Ort::Session and flush the profile to
  // disk
  jstr = "{\"clear\":\"lib\"}";
  joutstr = japi.jrender(japi.service_delete(sname, jstr));
  ASSERT_EQ(ok_str, joutstr);

  // 4. Find the dynamically named profile file using DeepDetect's fileops
  std::unordered_set<std::string> lfiles;
  // list_directory(repo, files_only=true, dirs=false, sub_files=false,
  // out_set)
  fileops::list_directory(".", true, false, false, lfiles);

  std::string profile_file = "";
  for (const auto &fname : lfiles)
    {
      // Extract just the filename from the path returned by boost::filesystem
      std::string short_name = fileops::shortname(fname);
      if (short_name.find("dede_profile_") == 0
          && short_name.find(".json") != std::string::npos)
        {
          profile_file = fname;
          break;
        }
    }

  // Assert the file was actually created
  ASSERT_FALSE(profile_file.empty());

  // 5. Read and validate the JSON trace
  std::ifstream ifs(profile_file);
  std::string content((std::istreambuf_iterator<char>(ifs)),
                      (std::istreambuf_iterator<char>()));

  JDoc jd_prof;
  jd_prof.Parse<rapidjson::kParseNanAndInfFlag>(content.c_str());

  // Assert the file is valid JSON (ORT traces are usually an array of events)
  ASSERT_TRUE(!jd_prof.HasParseError());

  // 6. Clean up the file so it doesn't pollute the test environment
  fileops::remove_file(".", fileops::shortname(profile_file));
}

namespace
{
  std::string ort_test_varint(uint64_t v)
  {
    std::string out;
    while (v >= 0x80)
      {
        out.push_back(static_cast<char>((v & 0x7f) | 0x80));
        v >>= 7;
      }
    out.push_back(static_cast<char>(v));
    return out;
  }

  std::string ort_test_fvarint(uint32_t field_no, uint64_t v)
  {
    return ort_test_varint(static_cast<uint64_t>(field_no) << 3)
           + ort_test_varint(v);
  }

  std::string ort_test_fbytes(uint32_t field_no, const std::string &payload)
  {
    return ort_test_varint((static_cast<uint64_t>(field_no) << 3) | 2ULL)
           + ort_test_varint(payload.size()) + payload;
  }

  std::string ort_test_value_info(const std::string &name, uint32_t elem_type,
                                  const std::string &sym_dim0,
                                  const std::vector<int64_t> &fixed_dims)
  {
    std::string shape;
    if (!sym_dim0.empty())
      shape += ort_test_fbytes(1, ort_test_fbytes(2, sym_dim0));
    for (int64_t d : fixed_dims)
      shape
          += ort_test_fbytes(1, ort_test_fvarint(1, static_cast<uint64_t>(d)));
    std::string tensor_type
        = ort_test_fvarint(1, elem_type) + ort_test_fbytes(2, shape);
    return ort_test_fbytes(1, name)
           + ort_test_fbytes(2, ort_test_fbytes(1, tensor_type));
  }

  std::string ort_test_initializer(const std::string &name, uint32_t data_type,
                                   const std::vector<int64_t> &dims,
                                   const void *raw_data, size_t raw_len)
  {
    std::string tp;
    for (int64_t d : dims)
      tp += ort_test_fvarint(1, static_cast<uint64_t>(d));
    tp += ort_test_fvarint(2, data_type);
    tp += ort_test_fbytes(8, name);
    tp += ort_test_fbytes(
        9, std::string(static_cast<const char *>(raw_data), raw_len));
    return tp;
  }

  std::string ort_test_node(const std::string &op_type,
                            const std::string &name,
                            const std::vector<std::string> &inputs,
                            const std::vector<std::string> &outputs)
  {
    std::string n;
    for (const auto &in : inputs)
      n += ort_test_fbytes(1, in);
    for (const auto &out : outputs)
      n += ort_test_fbytes(2, out);
    n += ort_test_fbytes(3, name);
    n += ort_test_fbytes(4, op_type);
    return n;
  }

  void write_keep_count_test_onnx(const std::string &path, int32_t keep_val)
  {
    const int64_t s0[1] = { 0 };
    const int64_t e3[1] = { 3 };
    const int64_t e2[1] = { 2 };
    const int64_t ax0[1] = { 0 };
    const int64_t m3[3] = { 1, 0, 0 };
    const int64_t a3[3] = { 0, 4, 7 };
    const int64_t m2[2] = { 1, 0 };
    const int64_t a2[2] = { 0, 1 };
    // Row 0 & Row 1 have high scores and det[0] = 0.0f; rows 2..3 are zero
    // padded with det[0] = 0.0f (matching *_cpu_dyn.onnx outputs where
    // det[0] < 0.0f never triggers).
    const float det_tmpl[28] = {
      0.0f, 1.0f, 0.95f, 0.1f, 0.2f, 0.5f, 0.6f, 0.0f, 2.0f, 0.85f,
      0.2f, 0.3f, 0.7f,  0.8f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
      0.0f, 0.0f, 0.0f,  0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    };
    const int32_t kc_tmpl[1] = { keep_val };

    std::string g;
    g += ort_test_fbytes(
        1, ort_test_node("Shape", "n_shape", { "data" }, { "in_shape" }));
    g += ort_test_fbytes(1, ort_test_node("Slice", "n_sl3",
                                          { "in_shape", "s0", "e3", "ax0" },
                                          { "sh3" }));
    g += ort_test_fbytes(
        1, ort_test_node("Mul", "n_mul3", { "sh3", "m3" }, { "sh3_z" }));
    g += ort_test_fbytes(
        1, ort_test_node("Add", "n_add3", { "sh3_z", "a3" }, { "exp3" }));
    g += ort_test_fbytes(1, ort_test_node("Expand", "n_exp_det",
                                          { "det_tmpl", "exp3" },
                                          { "detection_out" }));
    g += ort_test_fbytes(1, ort_test_node("Slice", "n_sl2",
                                          { "in_shape", "s0", "e2", "ax0" },
                                          { "sh2" }));
    g += ort_test_fbytes(
        1, ort_test_node("Mul", "n_mul2", { "sh2", "m2" }, { "sh2_z" }));
    g += ort_test_fbytes(
        1, ort_test_node("Add", "n_add2", { "sh2_z", "a2" }, { "exp2" }));
    g += ort_test_fbytes(1, ort_test_node("Expand", "n_exp_kc",
                                          { "kc_tmpl", "exp2" },
                                          { "keep_count" }));
    g += ort_test_fbytes(2, "keep_count_test_graph");

    g += ort_test_fbytes(5,
                         ort_test_initializer("s0", 7, { 1 }, s0, sizeof(s0)));
    g += ort_test_fbytes(5,
                         ort_test_initializer("e3", 7, { 1 }, e3, sizeof(e3)));
    g += ort_test_fbytes(5,
                         ort_test_initializer("e2", 7, { 1 }, e2, sizeof(e2)));
    g += ort_test_fbytes(
        5, ort_test_initializer("ax0", 7, { 1 }, ax0, sizeof(ax0)));
    g += ort_test_fbytes(5,
                         ort_test_initializer("m3", 7, { 3 }, m3, sizeof(m3)));
    g += ort_test_fbytes(5,
                         ort_test_initializer("a3", 7, { 3 }, a3, sizeof(a3)));
    g += ort_test_fbytes(5,
                         ort_test_initializer("m2", 7, { 2 }, m2, sizeof(m2)));
    g += ort_test_fbytes(5,
                         ort_test_initializer("a2", 7, { 2 }, a2, sizeof(a2)));
    g += ort_test_fbytes(5, ort_test_initializer("det_tmpl", 1, { 1, 4, 7 },
                                                 det_tmpl, sizeof(det_tmpl)));
    g += ort_test_fbytes(5, ort_test_initializer("kc_tmpl", 6, { 1, 1 },
                                                 kc_tmpl, sizeof(kc_tmpl)));

    g += ort_test_fbytes(11,
                         ort_test_value_info("data", 1, "batch", { 3, 8, 8 }));
    g += ort_test_fbytes(
        12, ort_test_value_info("detection_out", 1, "batch", { 4, 7 }));
    g += ort_test_fbytes(12,
                         ort_test_value_info("keep_count", 6, "batch", { 1 }));

    std::string opset = ort_test_fbytes(1, "") + ort_test_fvarint(2, 13);
    std::string model = ort_test_fvarint(1, 7) + ort_test_fbytes(7, g)
                        + ort_test_fbytes(8, opset);

    std::ofstream ofs(path, std::ios::binary);
    ofs.write(model.data(), static_cast<std::streamsize>(model.size()));
  }
}

TEST(onnxruntimeapi, normalize_transformed_image_and_reject_zero_std)
{
  ImgONNXRuntimeInputFileConn input;
  input._images.emplace_back(1, 2, CV_8UC3, cv::Scalar(10, 20, 40));
  input._scale = 0.5f;
  input._has_mean_scalar = true;
  input._mean = { 1.0f, 2.0f, 0.0f };
  input._std = { 2.0f, 1.0f, 5.0f };

  const auto shape = input.batch_shape(1);
  ASSERT_EQ((std::array<int, 3>{ 3, 1, 2 }), shape);
  input.process_batch(1, shape[0] * shape[1] * shape[2], nullptr);
  ASSERT_EQ(input._buf.size(), 6u);
  EXPECT_NEAR(input._buf[0], 2.0f, 1e-5f);
  EXPECT_NEAR(input._buf[1], 2.0f, 1e-5f);
  EXPECT_NEAR(input._buf[2], 8.0f, 1e-5f);
  EXPECT_NEAR(input._buf[3], 8.0f, 1e-5f);
  EXPECT_NEAR(input._buf[4], 4.0f, 1e-5f);
  EXPECT_NEAR(input._buf[5], 4.0f, 1e-5f);

  input._batch_index = 0;
  input._std = { 2.0f, 0.0f, 5.0f };
  EXPECT_THROW(input.process_batch(1, 6, nullptr),
               InputConnectorBadParamException);
}

TEST(onnxruntimeapi, service_predict_bbox_keep_count)
{
  std::string repo_one = "/tmp/dd_ort_det_keep_one/";
  std::string repo_zero = "/tmp/dd_ort_det_keep_zero/";
  mkdir(repo_one.c_str(), 0755);
  mkdir(repo_zero.c_str(), 0755);

  write_keep_count_test_onnx(repo_one + "model.onnx", 1);
  write_keep_count_test_onnx(repo_zero + "model.onnx", 0);
  {
    std::ofstream cf1(repo_one + "corresp.txt");
    cf1 << "0 background\n1 cat\n2 dog\n";
    std::ofstream cf0(repo_zero + "corresp.txt");
    cf0 << "0 background\n1 cat\n2 dog\n";
  }

  JsonAPI japi;

  // 1. keep_count = 1 -> must stop at 1 detection (ignoring row 1 with 0.85
  // score and rows 2..3 zero padding) across a 2-image batch
  {
    std::string sname = "ort_det_kc_one";
    std::string jstr
        = "{\"mllib\":\"onnxruntime\",\"description\":\"Test keep_count=1\","
          "\"type\":\"supervised\",\"model\":{\"repository\":\""
          + repo_one
          + "\"},\"parameters\":{\"input\":{\"connector\":\"image\","
            "\"height\":"
            "8,\"width\":8,\"rgb\":true},\"mllib\":{\"gpu\":false,"
            "\"bbox\":true,\"max_batch_size\":2,\"nclasses\":3,"
            "\"allow_spinning\":false}}}";
    std::string joutstr = japi.jrender(japi.service_create(sname, jstr));
    ASSERT_EQ(created_str, joutstr);

    std::string jpredictstr
        = "{\"service\":\"" + sname
          + "\",\"parameters\":{\"input\":{},\"output\":{\"bbox\":true,"
            "\"confidence_threshold\":0.0}},\"data\":[\""
          + resnet_onnx_repo + "cat.jpg\",\"" + yolox_onnx_repo
          + "dog.jpg\"]}";
    joutstr = japi.jrender(japi.service_predict(jpredictstr));
    JDoc jd;
    jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());

    ASSERT_TRUE(!jd.HasParseError());
    ASSERT_EQ(200, jd["status"]["code"].GetInt());
    ASSERT_EQ(2u, jd["body"]["predictions"].Size());
    for (rapidjson::SizeType b = 0; b < 2; ++b)
      {
        const auto &preds = jd["body"]["predictions"][b]["classes"];
        ASSERT_EQ(1u, preds.Size());
        ASSERT_EQ(std::string(preds[0]["cat"].GetString()), "cat");
        ASSERT_NEAR(preds[0]["prob"].GetDouble(), 0.95, 1e-4);
        const auto &bbox = preds[0]["bbox"];
        ASSERT_TRUE(bbox["xmin"].GetDouble() > 0.0
                    && bbox["xmax"].GetDouble() > bbox["xmin"].GetDouble()
                    && bbox["ymin"].GetDouble() > 0.0
                    && bbox["ymax"].GetDouble() > bbox["ymin"].GetDouble());
      }

    joutstr = japi.jrender(japi.service_delete(sname, "{\"clear\":\"lib\"}"));
    ASSERT_EQ(ok_str, joutstr);
  }

  // 2. keep_count = 0 -> must return 0 bboxes even at confidence_threshold=0.0
  {
    std::string sname = "ort_det_kc_zero";
    std::string jstr
        = "{\"mllib\":\"onnxruntime\",\"description\":\"Test keep_count=0\","
          "\"type\":\"supervised\",\"model\":{\"repository\":\""
          + repo_zero
          + "\"},\"parameters\":{\"input\":{\"connector\":\"image\","
            "\"height\":"
            "8,\"width\":8,\"rgb\":true},\"mllib\":{\"gpu\":false,"
            "\"bbox\":true,\"max_batch_size\":1,\"nclasses\":3}}}";
    std::string joutstr = japi.jrender(japi.service_create(sname, jstr));
    ASSERT_EQ(created_str, joutstr);

    std::string jpredictstr
        = "{\"service\":\"" + sname
          + "\",\"parameters\":{\"input\":{},\"output\":{\"bbox\":true,"
            "\"confidence_threshold\":0.0}},\"data\":[\""
          + resnet_onnx_repo + "cat.jpg\"]}";
    joutstr = japi.jrender(japi.service_predict(jpredictstr));
    JDoc jd;
    jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());

    ASSERT_TRUE(!jd.HasParseError());
    ASSERT_EQ(200, jd["status"]["code"].GetInt());
    ASSERT_EQ(1u, jd["body"]["predictions"].Size());
    ASSERT_EQ(0u, jd["body"]["predictions"][0]["classes"].Size());

    joutstr = japi.jrender(japi.service_delete(sname, "{\"clear\":\"lib\"}"));
    ASSERT_EQ(ok_str, joutstr);
  }

  fileops::remove_dir(repo_one);
  fileops::remove_dir(repo_zero);
}

TEST(onnxruntimeapi, service_create_invalid_batch_and_thread_params)
{
  JsonAPI japi;

  std::string jbad_batch
      = "{\"mllib\":\"onnxruntime\",\"type\":\"supervised\",\"model\":{"
        "\"repository\":\""
        + resnet_onnx_repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "224,\"width\":224},\"mllib\":{\"gpu\":false,"
          "\"max_batch_size\":0}}}";
  std::string joutstr
      = japi.jrender(japi.service_create("ort_bad_batch", jbad_batch));
  JDoc jd;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());
  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(400, jd["status"]["code"].GetInt());
  japi.service_delete("ort_bad_batch", "{\"clear\":\"lib\"}");

  std::string jbad_threads
      = "{\"mllib\":\"onnxruntime\",\"type\":\"supervised\",\"model\":{"
        "\"repository\":\""
        + resnet_onnx_repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "224,\"width\":224},\"mllib\":{\"gpu\":false,"
          "\"inter_op_threads\":-1}}}";
  joutstr = japi.jrender(japi.service_create("ort_bad_threads", jbad_threads));
  jd = JDoc();
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());
  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(400, jd["status"]["code"].GetInt());
  japi.service_delete("ort_bad_threads", "{\"clear\":\"lib\"}");
}
