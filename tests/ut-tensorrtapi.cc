/**
 * DeepDetect
 * Copyright (c) 2018 Jolibrain
 * Author: Corentin Barreau <corentin.barreau@epitech.eu>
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
#include "jsonapi.h"
#include <gtest/gtest.h>
#include <stdio.h>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <vector>
#include <cuda_runtime_api.h>
#include <atomic>
#include <thread>
#include "outputconnectorstrategy.h"
#include "backends/tensorrt/tensorrtinputconns.h"
#include "backends/tensorrt/tensorrtlib.h"

using namespace dd;

namespace
{
  struct TempTestRepo
  {
    std::string path;
    explicit TempTestRepo(const std::string &p) : path(p)
    {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
      std::filesystem::create_directories(path, ec);
    }
    ~TempTestRepo()
    {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  };

  void pb_varint(std::string &b, uint64_t v)
  {
    while (v >= 0x80)
      {
        b.push_back(static_cast<char>((v & 0x7f) | 0x80));
        v >>= 7;
      }
    b.push_back(static_cast<char>(v));
  }

  void pb_u64(std::string &b, uint32_t field, uint64_t v)
  {
    pb_varint(b, (static_cast<uint64_t>(field) << 3) | 0ULL);
    pb_varint(b, v);
  }

  void pb_bytes(std::string &b, uint32_t field, const std::string &s)
  {
    pb_varint(b, (static_cast<uint64_t>(field) << 3) | 2ULL);
    pb_varint(b, s.size());
    b.append(s);
  }

  struct OnnxDim
  {
    int64_t value = -1;
    std::string param;
  };

  std::string make_vi(const std::string &name,
                      const std::vector<OnnxDim> &dims)
  {
    std::string shape, tensor_type, type, vi;
    for (const auto &d : dims)
      {
        std::string dim;
        if (!d.param.empty())
          pb_bytes(dim, 2, d.param);
        else
          pb_u64(dim, 1, static_cast<uint64_t>(d.value));
        pb_bytes(shape, 1, dim);
      }
    pb_u64(tensor_type, 1, 1); // FLOAT
    pb_bytes(tensor_type, 2, shape);
    pb_bytes(type, 1, tensor_type);
    pb_bytes(vi, 1, name);
    pb_bytes(vi, 2, type);
    return vi;
  }

  std::string make_node(const std::string &op, const std::string &name,
                        const std::vector<std::string> &ins,
                        const std::vector<std::string> &outs)
  {
    std::string n;
    for (const auto &i : ins)
      pb_bytes(n, 1, i);
    for (const auto &o : outs)
      pb_bytes(n, 2, o);
    pb_bytes(n, 3, name);
    pb_bytes(n, 4, op);
    return n;
  }

  void write_onnx(const std::string &path,
                  const std::vector<std::string> &nodes,
                  const std::string &in_vi, const std::string &out_vi)
  {
    std::string graph, opset, model;
    for (const auto &n : nodes)
      pb_bytes(graph, 1, n);
    pb_bytes(graph, 2, "ut_trt_graph");
    pb_bytes(graph, 11, in_vi);
    pb_bytes(graph, 12, out_vi);
    pb_bytes(opset, 1, "");
    pb_u64(opset, 2, 13);
    pb_u64(model, 1, 7);
    pb_bytes(model, 7, graph);
    pb_bytes(model, 8, opset);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(ofs.good());
    ofs.write(model.data(), static_cast<std::streamsize>(model.size()));
  }

  int parse_status_code(const std::string &jstr, JDoc &jd)
  {
    jd.Parse<rapidjson::kParseNanAndInfFlag>(jstr.c_str());
    EXPECT_TRUE(!jd.HasParseError());
    return jd["status"]["code"].GetInt();
  }
}

static std::string ok_str = "{\"status\":{\"code\":200,\"msg\":\"OK\"}}";
static std::string created_str
    = "{\"status\":{\"code\":201,\"msg\":\"Created\"}}";
static std::string bad_param_str
    = "{\"status\":{\"code\":400,\"msg\":\"BadRequest\"}}";
static std::string not_found_str
    = "{\"status\":{\"code\":404,\"msg\":\"NotFound\"}}";

static std::string squeez_repo = "../examples/trt/squeezenet_ssd_trt/";
static std::string squeezv1_repo = "../examples/trt/squeezenet_v1/";
static std::string resnet_onnx_repo = "../examples/trt/resnet_onnx_trt/";
static std::string yolox_onnx_repo = "../examples/trt/yolox_onnx_trt_nowrap/";
static std::string cyclegan_onnx_repo
    = "../examples/trt/cyclegan_resnet_attn_onnx_trt/";

inline std::string get_trt_archi()
{
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  return std::to_string(prop.major) + std::to_string(prop.minor);
}

// TRT from caffe models is not supported yet in TRT 10+
/*TEST(tensorrtapi, service_predict_best)
{
  // create service
  JsonAPI japi;
  std::string sname = "imagenet";
  std::string jstr
      = "{\"mllib\":\"tensorrt\",\"description\":\"imagenet\",\"type\":"
        "\"supervised\",\"model\":{\"repository\":\""
        + squeezv1_repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "227,\"width\":227},\"mllib\":{\"datatype\":\"fp32\","
          "\"maxBatchSize\":1,\"maxWorkspaceSize\":256,"
          "\"tensorRTEngineFile\":\"TRTengine\",\"gpuid\":0}}}";
  std::string joutstr = japi.jrender(japi.service_create(sname, jstr));
  ASSERT_EQ(created_str, joutstr);

  // predict
  std::string jpredictstr
      = "{\"service\":\"imagenet\",\"parameters\":{\"input\":{\"height\":227,"
        "\"width\":227},\"output\":{\"best\":2}},\"data\":[\""
        + squeez_repo + "face.jpg\"]}";
  joutstr = japi.jrender(japi.service_predict(jpredictstr));
  JDoc jd;
  std::cout << "joutstr=" << joutstr << std::endl;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());
  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(200, jd["status"]["code"].GetInt());
  ASSERT_TRUE(jd["body"]["predictions"].IsArray());
  ASSERT_EQ(2, jd["body"]["predictions"][0]["classes"].Size());
  std::string cls
      = jd["body"]["predictions"][0]["classes"][0]["cat"].GetString();
  ASSERT_TRUE(cls == "n04357314 sunscreen, sunblock, sun blocker");
  std::cout << "looking for " << squeezv1_repo << "TRTengine_arch"
            << get_trt_archi() << "_fp32_bs1" << std::endl;
  ASSERT_TRUE(fileops::file_exists(squeezv1_repo + "TRTengine_arch"
                                   + get_trt_archi() + "_fp32_bs1"));
  jstr = "{\"clear\":\"lib\"}";
  joutstr = japi.jrender(japi.service_delete(sname, jstr));
  ASSERT_EQ(ok_str, joutstr);
  ASSERT_TRUE(!fileops::file_exists(squeezv1_repo + "net_tensorRT.proto"));
  ASSERT_TRUE(!fileops::file_exists(squeezv1_repo + "TRTengine_arch"
                                    + get_trt_archi() + "_fp32_bs1"));
                                    }*/

TEST(tensorrtapi, service_predict_onnx)
{
  // create service
  JsonAPI japi;
  std::string sname = "onnx";
  std::string jstr
      = "{\"mllib\":\"tensorrt\",\"description\":\"Test onnx "
        "import\",\"type\":\"supervised\",\"model\":{\"repository\":\""
        + resnet_onnx_repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "224,\"width\":224,\"rgb\":true,\"scale\":0.0039},\"mllib\":{"
          "\"maxBatchSize\":1,\"maxWorkspaceSize\":256,\"gpuid\":0,"
          "\"nclasses\":1000}}}";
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
  std::cout << "joutstr=" << joutstr << std::endl;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());
  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(200, jd["status"]["code"].GetInt());
  ASSERT_TRUE(jd["body"]["predictions"].IsArray());
  std::string cl1
      = jd["body"]["predictions"][0]["classes"][0]["cat"].GetString();
  ASSERT_TRUE(cl1 == "n02123159 tiger cat");
  std::cerr << "[WARNING] Confidence is > 1 because the model is traced "
               "directly from torchvision and does not perform softmax."
            << std::endl;
  ASSERT_TRUE(jd["body"]["predictions"][0]["classes"][0]["prob"].GetDouble()
              > 0.3);

  ASSERT_TRUE(fileops::file_exists(resnet_onnx_repo + "TRTengine_arch"
                                   + get_trt_archi() + "_fp32_bs1"));
  jstr = "{\"clear\":\"lib\"}";
  joutstr = japi.jrender(japi.service_delete(sname, jstr));
  ASSERT_FALSE(fileops::file_exists(resnet_onnx_repo + "TRTengine_arch"
                                    + get_trt_archi() + "_fp32_bs1"));
}

TEST(tensorrtapi, service_predict_bbox_onnx)
{
  // create service
  JsonAPI japi;
  std::string sname = "onnx";
  std::string jstr
      = "{\"mllib\":\"tensorrt\",\"description\":\"Test onnx "
        "import\",\"type\":\"supervised\",\"model\":{\"repository\":\""
        + yolox_onnx_repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "640,\"width\":640,\"rgb\":true},\"mllib\":{\"template\":\"yolox\","
          "\"maxBatchSize\":2,\"maxWorkspaceSize\":256,\"gpuid\":0,"
          "\"nclasses\":81}}}";
  std::string joutstr = japi.jrender(japi.service_create(sname, jstr));
  ASSERT_EQ(created_str, joutstr);

  // predict
  std::string jpredictstr
      = "{\"service\":\"" + sname
        + "\",\"parameters\":{\"input\":{},\"output\":{\"bbox\":true,"
          "\"confidence_threshold\":0.8}},\"data\":[\""
        + resnet_onnx_repo + "cat.jpg\",\"" + yolox_onnx_repo + "dog.jpg\"]}";
  joutstr = japi.jrender(japi.service_predict(jpredictstr));
  JDoc jd;
  std::cout << "joutstr=" << joutstr << std::endl;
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

  auto &preds = jd["body"]["predictions"][cat_id]["classes"];
  ASSERT_EQ(preds.Size(), 1);
  std::string cl1 = preds[0]["cat"].GetString();
  ASSERT_EQ(cl1, "16");
  ASSERT_TRUE(preds[0]["prob"].GetDouble() > 0.9);
  auto &bbox = preds[0]["bbox"];
  ASSERT_TRUE(bbox["xmin"].GetDouble() < 50 && bbox["xmax"].GetDouble() > 200
              && bbox["ymin"].GetDouble() < 50
              && bbox["ymax"].GetDouble() > 200);
  // Check confidence threshold
  ASSERT_TRUE(preds[preds.Size() - 1]["prob"].GetDouble() >= 0.8);

  // Check second pred
  auto &preds2 = jd["body"]["predictions"][dog_id]["classes"];
  ASSERT_EQ(preds2.Size(), 1);
  std::string cl2 = preds2[0]["cat"].GetString();
  ASSERT_EQ(cl2, "17");
  ASSERT_TRUE(preds2[0]["prob"].GetDouble() > 0.8);
  auto &bbox2 = preds[0]["bbox"];
  ASSERT_TRUE(bbox2["xmin"].GetDouble() < 50 && bbox2["xmax"].GetDouble() > 200
              && bbox2["ymin"].GetDouble() < 50
              && bbox2["ymax"].GetDouble() > 200);

#ifdef USE_CUDA_CV
  // predict with cuda input pipeline
  jpredictstr = "{\"service\":\"" + sname
                + "\",\"parameters\":{\"input\":{\"cuda\":true},\"output\":{"
                  "\"bbox\":true,\"confidence_threshold\":0.8}},\"data\":[\""
                + resnet_onnx_repo + "cat.jpg\"]}";
  joutstr = japi.jrender(japi.service_predict(jpredictstr));
  jd = JDoc();
  std::cout << "joutstr=" << joutstr << std::endl;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());
  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(200, jd["status"]["code"].GetInt());
  ASSERT_TRUE(jd["body"]["predictions"].IsArray());
  ASSERT_EQ(jd["body"]["predictions"].Size(), 1);
  ASSERT_EQ(resnet_onnx_repo + "cat.jpg",
            std::string(jd["body"]["predictions"][0]["uri"].GetString()));

  auto &preds_cat = jd["body"]["predictions"][0]["classes"];
  ASSERT_EQ(preds_cat.Size(), 1);
  cl1 = preds_cat[0]["cat"].GetString();
  ASSERT_EQ(cl1, "16");
  // XXX: output is slightly different with cuda?
  ASSERT_TRUE(preds_cat[0]["prob"].GetDouble() > 0.89);
  auto &bbox_cat = preds_cat[0]["bbox"];
  ASSERT_TRUE(bbox_cat["xmin"].GetDouble() < 50
              && bbox_cat["xmax"].GetDouble() > 200
              && bbox_cat["ymin"].GetDouble() < 50
              && bbox_cat["ymax"].GetDouble() > 200);
#endif

  ASSERT_TRUE(fileops::file_exists(yolox_onnx_repo + "TRTengine_arch"
                                   + get_trt_archi() + "_fp32_bs2"));
  jstr = "{\"clear\":\"lib\"}";
  joutstr = japi.jrender(japi.service_delete(sname, jstr));
  ASSERT_EQ(ok_str, joutstr);
  ASSERT_TRUE(!fileops::file_exists(yolox_onnx_repo + "TRTengine_arch"
                                    + get_trt_archi() + "_fp32_bs2"));
}

TEST(tensorrtapi, service_predict_gan_onnx)
{
  // create service
  JsonAPI japi;
  std::string sname = "onnx";
  std::string jstr
      = "{\"mllib\":\"tensorrt\",\"description\":\"Test gan onnx "
        "import\",\"type\":\"supervised\",\"model\":{\"repository\":\""
        + cyclegan_onnx_repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "360,\"width\":360},\"mllib\":{"
          "\"maxBatchSize\":1,\"maxWorkspaceSize\":256,\"gpuid\":0,"
          "\"datatype\":\"fp16\"}}}";
  std::string joutstr = japi.jrender(japi.service_create(sname, jstr));
  ASSERT_EQ(created_str, joutstr);

  // predict
  std::string jpredictstr
      = "{\"service\":\"" + sname
        + "\",\"parameters\":{\"input\":{\"height\":360,"
          "\"width\":360,\"rgb\":true,\"scale\":0.00392,\"mean\":[0.5,0.5,0.5]"
          ",\"std\":[0.5,0.5,0.5]},\"output\":{},\"mllib\":{\"extract_layer\":"
          "\"last\"}},\"data\":[\""
        + cyclegan_onnx_repo + "horse.jpg\"]}";
  joutstr = japi.jrender(japi.service_predict(jpredictstr));
  JDoc jd;
  // std::cout << "joutstr=" << joutstr << std::endl;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());
  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(200, jd["status"]["code"].GetInt());
  ASSERT_TRUE(jd["body"]["predictions"].IsArray());
  ASSERT_TRUE(jd["body"]["predictions"][0]["vals"].IsArray());
  ASSERT_EQ(jd["body"]["predictions"][0]["vals"].Size(), 360 * 360 * 3);

  // predict to image
  jpredictstr
      = "{\"service\":\"" + sname
        + "\",\"parameters\":{\"input\":{\"height\":360,"
          "\"width\":360,\"rgb\":true,\"scale\":0.00392,\"mean\":[0.5,0.5,0.5]"
          ",\"std\":[0.5,0.5,0.5]},\"output\":{\"image\":true},\"mllib\":{"
          "\"extract_layer\":\"last\"}},\"data\":[\""
        + cyclegan_onnx_repo + "horse.jpg\"]}";
  joutstr = japi.jrender(japi.service_predict(jpredictstr));
  jd = JDoc();
  // std::cout << "joutstr=" << joutstr << std::endl;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());
  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(200, jd["status"]["code"].GetInt());
  ASSERT_TRUE(jd["body"]["predictions"].IsArray());
  ASSERT_TRUE(jd["body"]["predictions"][0]["images"].IsArray());
  ASSERT_EQ(jd["body"]["predictions"][0]["images"].Size(), 1);
  // png image
  std::string base64_img
      = jd["body"]["predictions"][0]["images"][0].GetString();
  // may be small differences between machines, versions of libpng/jpeg?
  ASSERT_NEAR(base64_img.size(), 388292, 500);
  // cv::imwrite("onnx_gan_base64.jpg", cv_utils::base64_to_image(base64_img));

  // delete
  ASSERT_TRUE(fileops::file_exists(cyclegan_onnx_repo + "TRTengine_arch"
                                   + get_trt_archi() + "_fp16_bs1"));

  jstr = "{\"clear\":\"lib\"}";
  joutstr = japi.jrender(japi.service_delete(sname, jstr));
  ASSERT_EQ(ok_str, joutstr);
  ASSERT_TRUE(!fileops::file_exists(cyclegan_onnx_repo + "TRTengine_arch"
                                    + get_trt_archi() + "_fp16_bs1"));
}

// Implicit quantization is no more supported in TRT 10+
/*TEST(tensorrtapi, service_predict_gan_int8)
{
  // create service
  JsonAPI japi;
  std::string sname = "onnx";
  std::string jstr
      = "{\"mllib\":\"tensorrt\",\"description\":\"Test gan onnx "
        "import\",\"type\":\"supervised\",\"model\":{\"repository\":\""
        + cyclegan_onnx_repo
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "360,\"width\":360},\"mllib\":{"
          "\"maxBatchSize\":1,\"maxWorkspaceSize\":256,\"gpuid\":0,"
          "\"datatype\":\"int8\"}}}";
  std::string joutstr = japi.jrender(japi.service_create(sname, jstr));
  ASSERT_EQ(created_str, joutstr);

  // calibration
  std::string jpredictstr
      = "{\"service\":\"" + sname
        + "\",\"parameters\":{\"input\":{\"height\":360,"
          "\"width\":360,\"rgb\":true,\"scale\":0.00392,\"mean\":[0.5,0.5,0.5]"
          ",\"std\":[0.5,0.5,0.5]},\"output\":{},\"mllib\":{\"extract_layer\":"
          "\"last\",\"calibration\":true}},\"data\":[\""
        + cyclegan_onnx_repo + "horse.jpg\"]}";
  joutstr = japi.jrender(japi.service_predict(jpredictstr));
  std::cout << "calibration:" << std::endl;
  std::cout << "joutstr=" << joutstr << std::endl;
  JDoc jd;
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());
  // ASSERT_TRUE(fileops::file_exists(cyclegan_onnx_repo +
  // "calibration_table"));
  ASSERT_TRUE(fileops::file_exists(cyclegan_onnx_repo + "TRTengine_arch"
                                   + get_trt_archi() + "_int8_bs1"));

  // predict
  jpredictstr
      = "{\"service\":\"" + sname
        + "\",\"parameters\":{\"input\":{\"height\":360,"
          "\"width\":360,\"rgb\":true,\"scale\":0.00392,\"mean\":[0.5,0.5,0.5]"
          ",\"std\":[0.5,0.5,0.5]},\"output\":{},\"mllib\":{\"extract_layer\":"
          "\"last\"}},\"data\":[\""
        + cyclegan_onnx_repo + "horse.jpg\"]}";
  joutstr = japi.jrender(japi.service_predict(jpredictstr));
  // std::cout << "joutstr=" << joutstr << std::endl;
  jd = JDoc();
  jd.Parse<rapidjson::kParseNanAndInfFlag>(joutstr.c_str());
  ASSERT_TRUE(!jd.HasParseError());
  ASSERT_EQ(200, jd["status"]["code"].GetInt());
  ASSERT_TRUE(jd["body"]["predictions"].IsArray());
  ASSERT_TRUE(jd["body"]["predictions"][0]["vals"].IsArray());
  ASSERT_EQ(jd["body"]["predictions"][0]["vals"].Size(), 360 * 360 * 3);

  jstr = "{\"clear\":\"lib\"}";
  joutstr = japi.jrender(japi.service_delete(sname, jstr));
  ASSERT_EQ(ok_str, joutstr);
  // ASSERT_TRUE(!fileops::file_exists(cyclegan_onnx_repo +
  // "calibration_table"));
  ASSERT_TRUE(!fileops::file_exists(cyclegan_onnx_repo + "TRTengine_arch"
                                    + get_trt_archi() + "_int8_bs1"));
                                    }*/

TEST(tensorrtapi, service_predict_extract_layer_batch_onnx)
{
  TempTestRepo tmp_repo("./ut_trt_extract_batch_repo/");
  std::vector<OnnxDim> shape4d
      = { { 2, "" }, { 3, "" }, { 16, "" }, { 16, "" } };
  write_onnx(tmp_repo.path + "net_tensorRT.onnx",
             { make_node("Relu", "relu0", { "input" }, { "output" }) },
             make_vi("input", shape4d), make_vi("output", shape4d));

  JsonAPI japi;
  std::string sname = "onnx_extract_bs2";
  std::string jstr
      = "{\"mllib\":\"tensorrt\",\"description\":\"Test batched extract_layer "
        "onnx\",\"type\":\"supervised\",\"model\":{\"repository\":\""
        + tmp_repo.path
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\",\"height\":"
          "16,\"width\":16},\"mllib\":{\"maxBatchSize\":2,"
          "\"maxWorkspaceSize\":64,\"gpuid\":0}}}";
  ASSERT_EQ(created_str, japi.jrender(japi.service_create(sname, jstr)));

  std::string cat_img = resnet_onnx_repo + "cat.jpg";
  std::string dog_img = yolox_onnx_repo + "dog.jpg";
  const size_t sample_elems = 3 * 16 * 16;

  auto run_vals = [&](const std::string &data_json) {
    std::string req
        = "{\"service\":\"" + sname
          + "\",\"parameters\":{\"input\":{\"height\":16,\"width\":16,"
            "\"rgb\":true,\"scale\":0.00392},\"output\":{},\"mllib\":{"
            "\"extract_layer\":\"last\"}},\"data\":"
          + data_json + "}";
    JDoc jd;
    EXPECT_EQ(200,
              parse_status_code(japi.jrender(japi.service_predict(req)), jd));
    std::map<std::string, std::vector<double>> out;
    const auto &preds = jd["body"]["predictions"];
    for (rapidjson::SizeType i = 0; i < preds.Size(); ++i)
      {
        const auto &vals = preds[i]["vals"];
        std::vector<double> v(vals.Size());
        for (rapidjson::SizeType k = 0; k < vals.Size(); ++k)
          v[k] = vals[k].GetDouble();
        out[preds[i]["uri"].GetString()] = std::move(v);
      }
    return out;
  };

  auto cat_ref = run_vals("[\"" + cat_img + "\"]")[cat_img];
  auto dog_ref = run_vals("[\"" + dog_img + "\"]")[dog_img];
  auto batched = run_vals("[\"" + cat_img + "\",\"" + dog_img + "\"]");
  ASSERT_EQ(sample_elems, cat_ref.size());
  ASSERT_EQ(sample_elems, batched[cat_img].size());
  ASSERT_EQ(sample_elems, batched[dog_img].size());

  double max_cross_diff = 0.0;
  for (size_t i = 0; i < sample_elems; ++i)
    {
      ASSERT_NEAR(cat_ref[i], batched[cat_img][i], 1e-5);
      ASSERT_NEAR(dog_ref[i], batched[dog_img][i], 1e-5);
      max_cross_diff = std::max(
          max_cross_diff, std::abs(batched[cat_img][i] - batched[dog_img][i]));
    }
  ASSERT_GT(max_cross_diff, 1e-2);

  auto run_imgs = [&](const std::string &data_json) {
    std::string req
        = "{\"service\":\"" + sname
          + "\",\"parameters\":{\"input\":{\"height\":16,\"width\":16,"
            "\"rgb\":true,\"scale\":0.00392},\"output\":{\"image\":true},"
            "\"mllib\":{\"extract_layer\":\"last\"}},\"data\":"
          + data_json + "}";
    JDoc jd;
    EXPECT_EQ(200,
              parse_status_code(japi.jrender(japi.service_predict(req)), jd));
    std::map<std::string, std::string> out;
    const auto &preds = jd["body"]["predictions"];
    for (rapidjson::SizeType i = 0; i < preds.Size(); ++i)
      out[preds[i]["uri"].GetString()] = preds[i]["images"][0].GetString();
    return out;
  };

  auto cat_img_ref = run_imgs("[\"" + cat_img + "\"]")[cat_img];
  auto dog_img_ref = run_imgs("[\"" + dog_img + "\"]")[dog_img];
  auto batched_imgs = run_imgs("[\"" + cat_img + "\",\"" + dog_img + "\"]");
  ASSERT_EQ(cat_img_ref, batched_imgs[cat_img]);
  ASSERT_EQ(dog_img_ref, batched_imgs[dog_img]);
  ASSERT_NE(batched_imgs[cat_img], batched_imgs[dog_img]);

  std::string engine_file
      = tmp_repo.path + "TRTengine_arch" + get_trt_archi() + "_fp32_bs2";
  ASSERT_TRUE(fileops::file_exists(engine_file));
  ASSERT_EQ(ok_str,
            japi.jrender(japi.service_delete(sname, "{\"clear\":\"lib\"}")));
  ASSERT_FALSE(fileops::file_exists(engine_file));
}

TEST(tensorrtapi, service_predict_dynamic_batch_onnx)
{
  TempTestRepo tmp_repo("./ut_trt_dyn_batch_repo/");
  std::vector<OnnxDim> in_dyn
      = { { -1, "batch" }, { 3, "" }, { 16, "" }, { 16, "" } };
  std::vector<OnnxDim> out_dyn = { { -1, "batch" }, { 3, "" } };
  write_onnx(
      tmp_repo.path + "net_tensorRT.onnx",
      { make_node("GlobalAveragePool", "gap0", { "input" }, { "pooled" }),
        make_node("Flatten", "flat0", { "pooled" }, { "prob" }) },
      make_vi("input", in_dyn), make_vi("prob", out_dyn));

  {
    std::ofstream corresp(tmp_repo.path + "corresp.txt");
    corresp << "0 ch0\n1 ch1\n2 ch2\n";
  }

  std::string cat_img = resnet_onnx_repo + "cat.jpg";
  std::string dog_img = yolox_onnx_repo + "dog.jpg";
  std::string horse_img = cyclegan_onnx_repo + "horse.jpg";
  std::string cat_dup = tmp_repo.path + "cat_dup.jpg";
  std::string dog_dup = tmp_repo.path + "dog_dup.jpg";
  std::filesystem::copy_file(cat_img, cat_dup);
  std::filesystem::copy_file(dog_img, dog_dup);

  JsonAPI japi;
  JDoc jd;

  auto make_cfg = [&](const std::string &mllib_extra) {
    return "{\"mllib\":\"tensorrt\",\"description\":\"dyn test\",\"type\":"
           "\"supervised\",\"model\":{\"repository\":\""
           + tmp_repo.path
           + "\"},\"parameters\":{\"input\":{\"connector\":\"image\","
             "\"height\":16,\"width\":16,\"rgb\":true,\"scale\":0.00392},"
             "\"mllib\":{\"maxWorkspaceSize\":64,\"gpuid\":0,"
           + mllib_extra + "}}}";
  };

  // 1. Parameter validation (optBatchSize > maxBatchSize, <= 0)
  ASSERT_EQ(
      400,
      parse_status_code(
          japi.jrender(japi.service_create(
              "bad1",
              make_cfg(
                  "\"maxBatchSize\":4,\"optBatchSize\":8,\"nclasses\":3"))),
          jd));
  ASSERT_EQ(
      400,
      parse_status_code(
          japi.jrender(japi.service_create(
              "bad2",
              make_cfg(
                  "\"maxBatchSize\":4,\"optBatchSize\":0,\"nclasses\":3"))),
          jd));
  ASSERT_EQ(400,
            parse_status_code(
                japi.jrender(japi.service_create(
                    "bad3", make_cfg("\"maxBatchSize\":0,\"nclasses\":3"))),
                jd));

  // 2. Dynamic batching (max=4 -> auto opt=2), partial bs=3, overflow bs=5,
  // and cached engine reload
  std::string sname = "onnx_dyn_cls";
  std::string cls_cfg = make_cfg("\"maxBatchSize\":4,\"nclasses\":3");
  ASSERT_EQ(created_str, japi.jrender(japi.service_create(sname, cls_cfg)));

  auto run_cls = [&](const std::string &data_json, rapidjson::SizeType exp_n) {
    std::string req
        = "{\"service\":\"" + sname
          + "\",\"parameters\":{\"input\":{\"height\":16,\"width\":16,"
            "\"rgb\":true,\"scale\":0.00392},\"output\":{\"best\":3,"
            "\"confidence_threshold\":0.0}},\"data\":"
          + data_json + "}";
    JDoc pjd;
    EXPECT_EQ(200,
              parse_status_code(japi.jrender(japi.service_predict(req)), pjd));
    const auto &preds = pjd["body"]["predictions"];
    EXPECT_EQ(exp_n, preds.Size());
    std::map<std::string, std::map<std::string, double>> out;
    for (rapidjson::SizeType i = 0; i < preds.Size(); ++i)
      {
        const auto &cls = preds[i]["classes"];
        for (rapidjson::SizeType k = 0; k < cls.Size(); ++k)
          out[preds[i]["uri"].GetString()][cls[k]["cat"].GetString()]
              = cls[k]["prob"].GetDouble();
      }
    return out;
  };

  auto ref_cat = run_cls("[\"" + cat_img + "\"]", 1)[cat_img];
  auto ref_dog = run_cls("[\"" + dog_img + "\"]", 1)[dog_img];
  auto ref_horse = run_cls("[\"" + horse_img + "\"]", 1)[horse_img];
  ASSERT_EQ(3U, ref_cat.size());

  auto b3 = run_cls(
      "[\"" + cat_img + "\",\"" + dog_img + "\",\"" + horse_img + "\"]", 3);
  for (const auto &kv : ref_cat)
    ASSERT_NEAR(kv.second, b3[cat_img][kv.first], 1e-5);
  for (const auto &kv : ref_dog)
    ASSERT_NEAR(kv.second, b3[dog_img][kv.first], 1e-5);
  for (const auto &kv : ref_horse)
    ASSERT_NEAR(kv.second, b3[horse_img][kv.first], 1e-5);

  auto b5 = run_cls("[\"" + cat_img + "\",\"" + dog_img + "\",\"" + horse_img
                        + "\",\"" + cat_dup + "\",\"" + dog_dup + "\"]",
                    5);
  for (const auto &kv : ref_cat)
    {
      ASSERT_NEAR(kv.second, b5[cat_img][kv.first], 1e-5);
      ASSERT_NEAR(kv.second, b5[cat_dup][kv.first], 1e-5);
    }
  for (const auto &kv : ref_dog)
    {
      ASSERT_NEAR(kv.second, b5[dog_img][kv.first], 1e-5);
      ASSERT_NEAR(kv.second, b5[dog_dup][kv.first], 1e-5);
    }

  std::string auto_opt_engine
      = tmp_repo.path + "TRTengine_arch" + get_trt_archi() + "_fp32_opt2_bs4";
  ASSERT_TRUE(fileops::file_exists(auto_opt_engine));

  // Delete without clear:lib, recreate, and verify cached _opt2_bs4 reload
  ASSERT_EQ(ok_str, japi.jrender(japi.service_delete(sname, "{}")));
  ASSERT_TRUE(fileops::file_exists(auto_opt_engine));
  ASSERT_EQ(created_str, japi.jrender(japi.service_create(sname, cls_cfg)));
  auto b2_reload = run_cls("[\"" + cat_img + "\",\"" + dog_img + "\"]", 2);
  for (const auto &kv : ref_cat)
    ASSERT_NEAR(kv.second, b2_reload[cat_img][kv.first], 1e-5);
  ASSERT_EQ(ok_str,
            japi.jrender(japi.service_delete(sname, "{\"clear\":\"lib\"}")));
  ASSERT_FALSE(fileops::file_exists(auto_opt_engine));

  // 3. Explicit optBatchSize=3 + 2D dynamic extract_layer
  std::string sname_opt = "onnx_dyn_opt3";
  ASSERT_EQ(created_str,
            japi.jrender(japi.service_create(
                sname_opt, make_cfg("\"maxBatchSize\":4,\"optBatchSize\":3,"
                                    "\"extract_layer\":\"last\""))));

  auto run_ext = [&](const std::string &data_json) {
    std::string req
        = "{\"service\":\"" + sname_opt
          + "\",\"parameters\":{\"input\":{\"height\":16,\"width\":16,"
            "\"rgb\":true,\"scale\":0.00392},\"output\":{},\"mllib\":{"
            "\"extract_layer\":\"last\"}},\"data\":"
          + data_json + "}";
    JDoc pjd;
    EXPECT_EQ(200,
              parse_status_code(japi.jrender(japi.service_predict(req)), pjd));
    std::map<std::string, std::vector<double>> out;
    const auto &preds = pjd["body"]["predictions"];
    for (rapidjson::SizeType i = 0; i < preds.Size(); ++i)
      {
        const auto &vals = preds[i]["vals"];
        std::vector<double> v(vals.Size());
        for (rapidjson::SizeType k = 0; k < vals.Size(); ++k)
          v[k] = vals[k].GetDouble();
        out[preds[i]["uri"].GetString()] = std::move(v);
      }
    return out;
  };

  auto ext_cat = run_ext("[\"" + cat_img + "\"]")[cat_img];
  auto ext_b3 = run_ext("[\"" + cat_img + "\",\"" + dog_img + "\",\""
                        + horse_img + "\"]");
  ASSERT_EQ(3U, ext_cat.size());
  ASSERT_EQ(3U, ext_b3[cat_img].size());
  ASSERT_EQ(3U, ext_b3[dog_img].size());
  for (size_t i = 0; i < 3; ++i)
    ASSERT_NEAR(ext_cat[i], ext_b3[cat_img][i], 1e-5);

  std::string explicit_opt_engine
      = tmp_repo.path + "TRTengine_arch" + get_trt_archi() + "_fp32_opt3_bs4";
  ASSERT_TRUE(fileops::file_exists(explicit_opt_engine));
  ASSERT_EQ(ok_str, japi.jrender(japi.service_delete(sname_opt,
                                                     "{\"clear\":\"lib\"}")));
  ASSERT_FALSE(fileops::file_exists(explicit_opt_engine));
}

TEST(tensorrtapi, service_predict_failed_inputs_no_vram_leak)
{
  TempTestRepo tmp_repo("./ut_trt_stream_leak_repo/");
  std::vector<OnnxDim> in_dyn
      = { { -1, "batch" }, { 3, "" }, { 16, "" }, { 16, "" } };
  std::vector<OnnxDim> out_dyn = { { -1, "batch" }, { 3, "" } };
  write_onnx(
      tmp_repo.path + "net_tensorRT.onnx",
      { make_node("GlobalAveragePool", "gap0", { "input" }, { "pooled" }),
        make_node("Flatten", "flat0", { "pooled" }, { "prob" }) },
      make_vi("input", in_dyn), make_vi("prob", out_dyn));

  {
    std::ofstream corresp(tmp_repo.path + "corresp.txt");
    corresp << "0 ch0\n1 ch1\n2 ch2\n";
  }

  std::string missing_img = tmp_repo.path + "does_not_exist.png";
  std::string corrupt_img = tmp_repo.path + "corrupt.png";
  {
    std::ofstream ofs(corrupt_img, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(ofs.good());
    const std::string bad_bytes = "\x89PNG\r\n\x1a\ntruncated_corrupt_payload";
    ofs.write(bad_bytes.data(),
              static_cast<std::streamsize>(bad_bytes.size()));
  }

  std::string cat_img = resnet_onnx_repo + "cat.jpg";
  std::string dog_img = yolox_onnx_repo + "dog.jpg";

  JsonAPI japi;
  std::string sname = "onnx_stream_leak";
  std::string jstr
      = "{\"mllib\":\"tensorrt\",\"description\":\"stream leak test\","
        "\"type\":\"supervised\",\"model\":{\"repository\":\""
        + tmp_repo.path
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\","
          "\"height\":16,\"width\":16,\"rgb\":true,\"scale\":0.00392},"
          "\"mllib\":{\"maxBatchSize\":4,\"maxWorkspaceSize\":64,"
          "\"gpuid\":0,\"nclasses\":3}}}";
  ASSERT_EQ(created_str, japi.jrender(japi.service_create(sname, jstr)));

  auto make_req = [&](const std::string &data_json, bool use_cuda_cv) {
    return "{\"service\":\"" + sname
           + "\",\"parameters\":{\"input\":{\"height\":16,\"width\":16,"
             "\"rgb\":true,\"scale\":0.00392,\"cuda\":"
           + (use_cuda_cv ? "true" : "false")
           + "},\"output\":{\"best\":3,\"confidence_threshold\":0.0}},"
             "\"data\":"
           + data_json + "}";
  };

  auto extract_cls = [&](const std::string &req_json,
                         rapidjson::SizeType exp_n) {
    JDoc pjd;
    EXPECT_EQ(200, parse_status_code(
                       japi.jrender(japi.service_predict(req_json)), pjd));
    const auto &preds = pjd["body"]["predictions"];
    EXPECT_EQ(exp_n, preds.Size());
    std::map<std::string, std::map<std::string, double>> out;
    for (rapidjson::SizeType i = 0; i < preds.Size(); ++i)
      {
        const auto &cls = preds[i]["classes"];
        for (rapidjson::SizeType k = 0; k < cls.Size(); ++k)
          out[preds[i]["uri"].GetString()][cls[k]["cat"].GetString()]
              = cls[k]["prob"].GetDouble();
      }
    return out;
  };

  // 1. Failure on the very first predict (initializes engine & stream, then
  // throws in inputc.transform) must not wedge subsequent valid predicts.
  {
    JDoc ejd;
    ASSERT_EQ(400,
              parse_status_code(japi.jrender(japi.service_predict(make_req(
                                    "[\"" + missing_img + "\"]", false))),
                                ejd));
  }

  // Warm up valid CPU path (and CUDA CV path when enabled) before baseline.
  auto ref_cpu
      = extract_cls(make_req("[\"" + cat_img + "\"]", false), 1)[cat_img];
  ASSERT_EQ(3U, ref_cpu.size());
#ifdef USE_CUDA_CV
  auto ref_cuda_cat
      = extract_cls(make_req("[\"" + cat_img + "\"]", true), 1)[cat_img];
  auto ref_cuda_dog
      = extract_cls(make_req("[\"" + dog_img + "\"]", true), 1)[dog_img];
  ASSERT_EQ(3U, ref_cuda_cat.size());
  ASSERT_EQ(3U, ref_cuda_dog.size());
#endif

  ASSERT_EQ(cudaSuccess, cudaSetDevice(0));
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
  size_t free_before = 0, total_mem = 0;
  ASSERT_EQ(cudaSuccess, cudaMemGetInfo(&free_before, &total_mem));

  // 2. Drive 120 failing requests: previously leaked ~0.6 MiB/req (~72 MiB).
  // Mixing [cat_img, corrupt_img] under USE_CUDA_CV also queues async GPU ops
  // before throwing, exercising ScopedCudaStreamSync exception unwinding.
  const std::vector<std::string> bad_payloads = {
    "[\"" + missing_img + "\"]",
    "[\"" + corrupt_img + "\"]",
    "[\"" + cat_img + "\",\"" + corrupt_img + "\"]",
  };

  for (int i = 0; i < 120; ++i)
    {
      const std::string &data_json = bad_payloads[i % bad_payloads.size()];
      bool use_cuda_cv = false;
#ifdef USE_CUDA_CV
      use_cuda_cv = (i % 2 == 1);
#endif
      JDoc ejd;
      ASSERT_EQ(400, parse_status_code(japi.jrender(japi.service_predict(
                                           make_req(data_json, use_cuda_cv))),
                                       ejd));
    }

  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
  ASSERT_EQ(cudaSuccess, cudaGetLastError());
  size_t free_after = 0;
  ASSERT_EQ(cudaSuccess, cudaMemGetInfo(&free_after, &total_mem));

  const size_t leaked_bytes
      = (free_before > free_after) ? (free_before - free_after) : 0;
  const size_t max_allowed_delta = 16ULL * 1024ULL * 1024ULL;
  EXPECT_LT(leaked_bytes, max_allowed_delta)
      << "VRAM grew by " << (leaked_bytes / (1024.0 * 1024.0))
      << " MiB across 120 failed predicts (expected ~0 MiB)";

  // 3. Verify persistent stream recovery & exact numerical parity post-storm.
  auto after_cpu = extract_cls(
      make_req("[\"" + cat_img + "\",\"" + dog_img + "\"]", false), 2);
  for (const auto &kv : ref_cpu)
    ASSERT_NEAR(kv.second, after_cpu[cat_img][kv.first], 1e-5);

#ifdef USE_CUDA_CV
  auto after_cuda = extract_cls(
      make_req("[\"" + cat_img + "\",\"" + dog_img + "\"]", true), 2);
  ASSERT_EQ(1U, after_cuda.count(cat_img));
  ASSERT_EQ(1U, after_cuda.count(dog_img));
  for (const auto &kv : ref_cuda_cat)
    ASSERT_NEAR(kv.second, after_cuda[cat_img][kv.first], 1e-5);
  for (const auto &kv : ref_cuda_dog)
    ASSERT_NEAR(kv.second, after_cuda[dog_img][kv.first], 1e-5);
#endif

  ASSERT_EQ(ok_str,
            japi.jrender(japi.service_delete(sname, "{\"clear\":\"lib\"}")));
}

TEST(tensorrtapi, service_predict_invalid_gpuid_and_concurrent_reuse)
{
  TempTestRepo tmp_repo("./ut_trt_stream_conc_repo/");
  std::vector<OnnxDim> in_dyn
      = { { -1, "batch" }, { 3, "" }, { 16, "" }, { 16, "" } };
  std::vector<OnnxDim> out_dyn = { { -1, "batch" }, { 3, "" } };
  write_onnx(
      tmp_repo.path + "net_tensorRT.onnx",
      { make_node("GlobalAveragePool", "gap0", { "input" }, { "pooled" }),
        make_node("Flatten", "flat0", { "pooled" }, { "prob" }) },
      make_vi("input", in_dyn), make_vi("prob", out_dyn));

  {
    std::ofstream corresp(tmp_repo.path + "corresp.txt");
    corresp << "0 ch0\n1 ch1\n2 ch2\n";
  }

  std::string missing_img = tmp_repo.path + "missing.png";
  std::string cat_img = resnet_onnx_repo + "cat.jpg";
  std::string dog_img = yolox_onnx_repo + "dog.jpg";

  JsonAPI japi;
  std::string sname = "onnx_stream_conc";
  std::string jstr
      = "{\"mllib\":\"tensorrt\",\"description\":\"stream conc test\","
        "\"type\":\"supervised\",\"model\":{\"repository\":\""
        + tmp_repo.path
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\","
          "\"height\":16,\"width\":16,\"rgb\":true,\"scale\":0.00392},"
          "\"mllib\":{\"maxBatchSize\":4,\"maxWorkspaceSize\":64,"
          "\"gpuid\":0,\"nclasses\":3}}}";
  ASSERT_EQ(created_str, japi.jrender(japi.service_create(sname, jstr)));

  auto make_req = [&](const std::string &img, int gpuid) {
    return "{\"service\":\"" + sname
           + "\",\"parameters\":{\"input\":{\"height\":16,\"width\":16,"
             "\"rgb\":true,\"scale\":0.00392},\"mllib\":{\"gpuid\":"
           + std::to_string(gpuid)
           + "},\"output\":{\"best\":3,\"confidence_threshold\":0.0}},"
             "\"data\":[\""
           + img + "\"]}";
  };

  auto get_probs = [&](const std::string &req_json) {
    JDoc pjd;
    EXPECT_EQ(200, parse_status_code(
                       japi.jrender(japi.service_predict(req_json)), pjd));
    std::map<std::string, double> probs;
    const auto &cls = pjd["body"]["predictions"][0]["classes"];
    for (rapidjson::SizeType k = 0; k < cls.Size(); ++k)
      probs[cls[k]["cat"].GetString()] = cls[k]["prob"].GetDouble();
    return probs;
  };

  auto ref_cat = get_probs(make_req(cat_img, 0));
  auto ref_dog = get_probs(make_req(dog_img, 0));
  ASSERT_EQ(3U, ref_cat.size());
  ASSERT_EQ(3U, ref_dog.size());

  // 1. Invalid gpuid must fail cleanly without corrupting the persistent
  // device-0 stream.
  int dev_count = 0;
  ASSERT_EQ(cudaSuccess, cudaGetDeviceCount(&dev_count));
  {
    JDoc ejd;
    int code = parse_status_code(
        japi.jrender(japi.service_predict(make_req(cat_img, dev_count + 10))),
        ejd);
    ASSERT_NE(200, code);
    // Clear expected sticky cudaErrorInvalidDevice from invalid cudaSetDevice.
    (void)cudaGetLastError();
  }

  auto after_bad_gpu = get_probs(make_req(cat_img, 0));
  for (const auto &kv : ref_cat)
    ASSERT_NEAR(kv.second, after_bad_gpu[kv.first], 1e-5);

  // 2. Concurrent valid + invalid requests sharing the single persistent
  // stream behind _net_mutex.
  ASSERT_EQ(cudaSuccess, cudaSetDevice(0));
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
  size_t free_before = 0, total_mem = 0;
  ASSERT_EQ(cudaSuccess, cudaMemGetInfo(&free_before, &total_mem));

  std::atomic<int> failures{ 0 };
  constexpr int kThreads = 8;
  constexpr int kItersPerThread = 20;
  std::vector<std::thread> workers;
  workers.reserve(kThreads);

  for (int t = 0; t < kThreads; ++t)
    {
      workers.emplace_back([&, t]() {
        for (int i = 0; i < kItersPerThread; ++i)
          {
            int mode = (t + i) % 3;
            if (mode == 2)
              {
                JDoc ejd;
                std::string resp = japi.jrender(
                    japi.service_predict(make_req(missing_img, 0)));
                ejd.Parse<rapidjson::kParseNanAndInfFlag>(resp.c_str());
                if (ejd.HasParseError()
                    || ejd["status"]["code"].GetInt() != 400)
                  ++failures;
              }
            else
              {
                const std::string &img = (mode == 0) ? cat_img : dog_img;
                const auto &ref = (mode == 0) ? ref_cat : ref_dog;
                JDoc pjd;
                std::string resp
                    = japi.jrender(japi.service_predict(make_req(img, 0)));
                pjd.Parse<rapidjson::kParseNanAndInfFlag>(resp.c_str());
                if (pjd.HasParseError()
                    || pjd["status"]["code"].GetInt() != 200)
                  {
                    ++failures;
                    continue;
                  }
                const auto &cls = pjd["body"]["predictions"][0]["classes"];
                for (rapidjson::SizeType k = 0; k < cls.Size(); ++k)
                  {
                    auto it = ref.find(cls[k]["cat"].GetString());
                    if (it == ref.end()
                        || std::abs(it->second - cls[k]["prob"].GetDouble())
                               > 1e-5)
                      ++failures;
                  }
              }
          }
      });
    }
  for (auto &w : workers)
    w.join();

  ASSERT_EQ(0, failures.load());
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
  ASSERT_EQ(cudaSuccess, cudaGetLastError());

  size_t free_after = 0;
  ASSERT_EQ(cudaSuccess, cudaMemGetInfo(&free_after, &total_mem));
  const size_t leaked_bytes
      = (free_before > free_after) ? (free_before - free_after) : 0;
  EXPECT_LT(leaked_bytes, 16ULL * 1024ULL * 1024ULL);

  ASSERT_EQ(ok_str,
            japi.jrender(japi.service_delete(sname, "{\"clear\":\"lib\"}")));
}

TEST(tensorrtapi, service_recreate_stream_cleanup)
{
  TempTestRepo tmp_repo("./ut_trt_recreate_stream_repo/");
  std::vector<OnnxDim> in_dyn
      = { { -1, "batch" }, { 3, "" }, { 16, "" }, { 16, "" } };
  std::vector<OnnxDim> out_dyn = { { -1, "batch" }, { 3, "" } };
  write_onnx(
      tmp_repo.path + "net_tensorRT.onnx",
      { make_node("GlobalAveragePool", "gap0", { "input" }, { "pooled" }),
        make_node("Flatten", "flat0", { "pooled" }, { "prob" }) },
      make_vi("input", in_dyn), make_vi("prob", out_dyn));

  {
    std::ofstream corresp(tmp_repo.path + "corresp.txt");
    corresp << "0 ch0\n1 ch1\n2 ch2\n";
  }

  std::string cat_img = resnet_onnx_repo + "cat.jpg";
  std::string missing_img = tmp_repo.path + "missing.png";
  std::string sname = "onnx_recreate_stream";
  std::string cfg
      = "{\"mllib\":\"tensorrt\",\"description\":\"recreate cleanup\","
        "\"type\":\"supervised\",\"model\":{\"repository\":\""
        + tmp_repo.path
        + "\"},\"parameters\":{\"input\":{\"connector\":\"image\","
          "\"height\":16,\"width\":16,\"rgb\":true,\"scale\":0.00392},"
          "\"mllib\":{\"maxBatchSize\":2,\"maxWorkspaceSize\":64,"
          "\"gpuid\":0,\"nclasses\":3}}}";
  std::string valid_req
      = "{\"service\":\"" + sname
        + "\",\"parameters\":{\"input\":{\"height\":16,\"width\":16,"
          "\"rgb\":true,\"scale\":0.00392},\"output\":{\"best\":1}},"
          "\"data\":[\""
        + cat_img + "\"]}";
  std::string bad_req
      = "{\"service\":\"" + sname
        + "\",\"parameters\":{\"input\":{\"height\":16,\"width\":16}},"
          "\"data\":[\""
        + missing_img + "\"]}";

  JsonAPI japi;
  JDoc jd;

  // Build & cache engine once so subsequent cycles test teardown/reload speed
  // and ~TensorRTLib() stream destruction.
  ASSERT_EQ(created_str, japi.jrender(japi.service_create(sname, cfg)));
  ASSERT_EQ(200, parse_status_code(
                     japi.jrender(japi.service_predict(valid_req)), jd));
  ASSERT_EQ(ok_str, japi.jrender(japi.service_delete(sname, "{}")));

  ASSERT_EQ(cudaSuccess, cudaSetDevice(0));
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
  size_t free_before = 0, total_mem = 0;
  ASSERT_EQ(cudaSuccess, cudaMemGetInfo(&free_before, &total_mem));

  for (int i = 0; i < 20; ++i)
    {
      ASSERT_EQ(created_str, japi.jrender(japi.service_create(sname, cfg)));
      ASSERT_EQ(200, parse_status_code(
                         japi.jrender(japi.service_predict(valid_req)), jd));
      ASSERT_EQ(400, parse_status_code(
                         japi.jrender(japi.service_predict(bad_req)), jd));
      ASSERT_EQ(ok_str, japi.jrender(japi.service_delete(sname, "{}")));
    }

  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
  ASSERT_EQ(cudaSuccess, cudaGetLastError());
  size_t free_after = 0;
  ASSERT_EQ(cudaSuccess, cudaMemGetInfo(&free_after, &total_mem));

  const size_t leaked_bytes
      = (free_before > free_after) ? (free_before - free_after) : 0;
  EXPECT_LT(leaked_bytes, 16ULL * 1024ULL * 1024ULL);
}

TEST(tensorrtapi, tensorrtlib_move_transfers_cuda_stream)
{
  ASSERT_EQ(cudaSuccess, cudaSetDevice(0));
  cudaStream_t raw_stream = nullptr;
  ASSERT_EQ(cudaSuccess, cudaStreamCreate(&raw_stream));

  int destroy_count = 0;
  {
    using TRTLib = TensorRTLib<ImgTensorRTInputFileConn, SupervisedOutput,
                               TensorRTModel>;
    std::unique_ptr<TRTLib> moved_to;
    {
      TRTLib moved_from(TensorRTModel("./ut_trt_move_dummy"));
      moved_from._cstream = CudaStreamPtr(raw_stream, [&](cudaStream_t s) {
        if (s != nullptr)
          {
            ++destroy_count;
            cudaStreamSynchronize(s);
            cudaStreamDestroy(s);
          }
      });
      moved_from._cstream_gpuid = 0;

      moved_to = std::make_unique<TRTLib>(std::move(moved_from));
      EXPECT_EQ(nullptr, moved_from._cstream.get());
      EXPECT_EQ(-1, moved_from._cstream_gpuid);
      EXPECT_EQ(raw_stream, moved_to->_cstream.get());
      EXPECT_EQ(0, moved_to->_cstream_gpuid);
    }

    // Destroying moved_from must not destroy the stream owned by moved_to.
    ASSERT_EQ(0, destroy_count);
    ASSERT_EQ(cudaSuccess, cudaStreamQuery(raw_stream));
  }

  // Destroying moved_to must release the stream exactly once.
  ASSERT_EQ(1, destroy_count);
  ASSERT_EQ(cudaSuccess, cudaGetLastError());
}
