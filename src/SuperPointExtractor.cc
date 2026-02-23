#include "SuperPointExtractor.h"
#include <iostream>
#include <stdio.h>
//
//

namespace ORB_SLAM3 {

SuperPointExtractor::SuperPointExtractor(const std::string& model_path,
                                       int nfeatures,
                                       float scaleFactor,
                                       int nlevels,
                                       float confidence_threshold)
    : mConfidenceThreshold(confidence_threshold),
      mnFeatures(nfeatures),
      mfScaleFactor(scaleFactor),
      mnLevels(nlevels)
{
    try {
        // Load the TorchScript model
        mModel = torch::jit::load(model_path);
        mModel.eval();
    }
    catch (const c10::Error& e) {
        std::cerr << "Error loading SuperPoint model: " << e.what() << std::endl;
        throw;
    }

    // Compute scale pyramid parameters
    mvScaleFactors.resize(mnLevels);
    mvLevelSigma2.resize(mnLevels);
    mvScaleFactors[0] = 1.0f;
    mvLevelSigma2[0] = 1.0f;
    for(int i=1; i<mnLevels; i++)
    {
        mvScaleFactors[i] = mvScaleFactors[i-1]*mfScaleFactor;
        mvLevelSigma2[i] = mvScaleFactors[i]*mvScaleFactors[i];
    }

    mvInvScaleFactors.resize(mnLevels);
    mvInvLevelSigma2.resize(mnLevels);
    for(int i=0; i<mnLevels; i++)
    {
        mvInvScaleFactors[i] = 1.0f/mvScaleFactors[i];
        mvInvLevelSigma2[i] = 1.0f/mvLevelSigma2[i];
    }

    mvImagePyramid.resize(mnLevels);
}

int SuperPointExtractor::operator()(cv::InputArray _image, cv::InputArray _mask,
                                  std::vector<cv::KeyPoint>& keypoints,
                                  cv::OutputArray _descriptors,
                                  std::vector<int>& vLappingArea)
{

    cv::Mat image = _image.getMat();
    if(image.empty())
        return -1;
    // Create grayscale image if necessary
    cv::Mat grayImage;
    //如果传入的是原始图像需要转换为灰度图像
    if(image.channels() > 1)
        cv::cvtColor(image, grayImage, cv::COLOR_BGR2GRAY);
    else
        grayImage = image.clone();
    //计算灰度图像金字塔
    //这里直接不需要计算图像金字塔
    //ComputePyramid(grayImage);

    // Process base level with SuperPoint
    //将BaseLevel图像转为SuperPoint要求的输入格式Tensor
    torch::Tensor inputTensor = PreprocessImage(grayImage);
    
    //输入列表
    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(inputTensor);
    
    auto output = mModel.forward(inputs).toTuple();
    
    // Extract semi-dense keypoint scores and dense descriptors
    //取得半稠密特征点和稠密描述子
    auto scores = output->elements()[0].toTensor();
    auto dense_desc = output->elements()[1].toTensor();
    
    std::cout << "get first out" << std::endl;
    // Extract initial keypoints based on confidence threshold
    //根据阈值筛选出特征点
    keypoints = ExtractKeypoints(scores, mConfidenceThreshold);
    std::cout << "keypoint.size() = " << keypoints.size() << std::endl;
    // Apply ANMS to limit number of features
    //使用ANMS优化特征点
    ApplyANMS(keypoints, mnFeatures);
    std::cout << "keypoint.size() after ANMS = " << keypoints.size() << std::endl;
    // Extract descriptors for the selected keypoints
    cv::Mat descriptors = ExtractDescriptors(dense_desc, keypoints);
    descriptors.copyTo(_descriptors);
    std::cout << "descriptor.rows = " << descriptors.rows << std::endl;
    std::cout << "descriptor.cols = " << descriptors.cols << std::endl;
    std::cout << "descriptor.type() = " << descriptors.type() << std::endl;
    // cv::drawKeypoints(image,keypoints,image);
    // cv::imshow("Keypoints", image);
    // cv::waitKey(0);  // 等待按键
    return keypoints.size();
}

torch::Tensor SuperPointExtractor::PreprocessImage(const cv::Mat& image) {
    cv::Mat float_img;
    
    image.convertTo(float_img, CV_32F, 1.0/255.0);
    // Create tensor from image
    auto tensor_img = torch::from_blob(float_img.data, 
                                     {1, 1, float_img.rows, float_img.cols},
                                     torch::kFloat32).clone();
    
    return tensor_img;
}

std::vector<cv::KeyPoint> SuperPointExtractor::ExtractKeypoints(const torch::Tensor& scores, float threshold) {
    std::vector<cv::KeyPoint> keypoints;
    
    // 1-5步同上...
    torch::Tensor semi_processed = scores.detach().cpu().squeeze();
    torch::Tensor dense = torch::exp(semi_processed);
    dense = dense / (torch::sum(dense, 0, true) + 1e-5);
    
    int Hc = semi_processed.size(1);
    int Wc = semi_processed.size(2);
    
    torch::Tensor nodust = dense.index({ 
        torch::indexing::Slice(0, -1), 
        torch::indexing::Slice(), 
        torch::indexing::Slice() 
    });
    
    nodust = nodust.permute({1, 2, 0});
    torch::Tensor heatmap = torch::reshape(nodust, {Hc, Wc, 8, 8});
    heatmap = heatmap.permute({0, 2, 1, 3});
    heatmap = torch::reshape(heatmap, {Hc * 8, Wc * 8});
    
    // 获取所有超过阈值的点
    torch::Tensor mask = (heatmap >= threshold);
    torch::Tensor indices = torch::nonzero(mask);
    
    // 批量提取分数
    if (indices.size(0) > 0) {
        torch::Tensor ys = indices.select(1, 1);  // x坐标
        torch::Tensor xs = indices.select(1, 0);  // y坐标
        
        // 使用gather批量提取分数
        torch::Tensor scores = heatmap.index({xs, ys});
        
        // 转换为vector
        auto scores_acc = scores.accessor<float,1>();
        auto xs_acc = xs.accessor<int64_t,1>();
        auto ys_acc = ys.accessor<int64_t,1>();
        
        for (int i = 0; i < indices.size(0); i++) {
            keypoints.push_back(
                cv::KeyPoint(static_cast<float>(ys_acc[i]),  // 注意：OpenCV是(x,y)
                            static_cast<float>(xs_acc[i]), 
                            8.0f, -1, scores_acc[i]));
        }
    }
    
    std::cout << "Extracted " << keypoints.size() << " keypoints" << std::endl;
    return keypoints;
}

cv::Mat SuperPointExtractor::ExtractDescriptors(const torch::Tensor& descriptors,
                                              const std::vector<cv::KeyPoint>& keypoints) {
    
    
    const int D = descriptors.size(1);           // 描述子维度
    const int Hc = descriptors.size(2);          // 特征图高度 (H/8)
    const int Wc = descriptors.size(3);          // 特征图宽度 (W/8)
    
    // 从特征图尺寸推断原始图像尺寸（SuperPoint下采样8倍）
    const int original_H = Hc * 8;
    const int original_W = Wc * 8;
    
    cv::Mat desc(keypoints.size(), D, CV_32F);
    
    if (keypoints.empty()) {
        return desc;
    }
     // 确保coarse_desc在CPU上且连续
    torch::Tensor coarse_desc_cpu = descriptors.cpu().contiguous();
    
    // 1. 构建采样点 [2, N]
    torch::Tensor pts = torch::zeros({2, (int)keypoints.size()}, torch::kFloat32);
    auto pts_acc = pts.accessor<float,2>();
    
    for (size_t i = 0; i < keypoints.size(); i++) {
        pts_acc[0][i] = keypoints[i].pt.x;
        pts_acc[1][i] = keypoints[i].pt.y;
    }
    
    // 2. 归一化到[-1, 1]（使用推断的原始图像尺寸）
    pts[0] = pts[0] / (original_W / 2.0f) - 1.0f;
    pts[1] = pts[1] / (original_H / 2.0f) - 1.0f;
    
    // 3. 重塑为grid_sample需要的格式 [1, 1, N, 2]
    torch::Tensor samp_pts = pts.transpose(0, 1).contiguous();
    samp_pts = samp_pts.view({1, 1, -1, 2}).to(torch::kFloat32);
    
    // 4. 双线性采样
    torch::Tensor sampled = torch::grid_sampler(
        coarse_desc_cpu,  // input
        samp_pts,         // grid
        0,                 // interpolation mode: 0 = bilinear, 1 = nearest
        0,                 // padding mode: 0 = zeros, 1 = border, 2 = reflection
        false              // align_corners
    );
    
    // 5. 重塑并L2归一化
    sampled = sampled.reshape({D, (int)keypoints.size()});
    torch::Tensor norm = torch::norm(sampled, 2, 0, true);
    sampled = sampled / (norm + 1e-8);
    
    // 6. 转换为cv::Mat
    sampled = sampled.contiguous();
    auto sampled_acc = sampled.accessor<float,2>();
    
    for (int i = 0; i < (int)keypoints.size(); i++) {
        float* desc_row = desc.ptr<float>(i);
        for (int d = 0; d < D; d++) {
            desc_row[d] = sampled_acc[d][i];
        }
    }
    
    return desc;
}

void SuperPointExtractor::ApplyANMS(std::vector<cv::KeyPoint>& keypoints, const int num_features) {
    if(keypoints.size() <= num_features)
        return;

    // Sort keypoints by response (confidence)
    //按照置信度排列特征点
    std::sort(keypoints.begin(), keypoints.end(),
              [](const cv::KeyPoint& a, const cv::KeyPoint& b) {
                  return a.response > b.response;
              });

    //新建KeyPoint数组存放筛选过后的特征点
    std::vector<cv::KeyPoint> filtered_kps;
    filtered_kps.reserve(num_features);

    // Initialize radius for each keypoint
    std::vector<float> radii(keypoints.size(), std::numeric_limits<float>::max());

    // Compute radius for each keypoint
    for(size_t i = 0; i < keypoints.size(); i++) {
        for(size_t j = 0; j < i; j++) {
            float dx = keypoints[i].pt.x - keypoints[j].pt.x;
            float dy = keypoints[i].pt.y - keypoints[j].pt.y;
            float dist = dx*dx + dy*dy;
            radii[i] = std::min(radii[i], dist);
            radii[j] = std::min(radii[j], dist);
        }
    }

    // Create indices array
    std::vector<size_t> indices(keypoints.size());
    std::iota(indices.begin(), indices.end(), 0);

    // Sort indices by radius
    std::sort(indices.begin(), indices.end(),
              [&radii](size_t i1, size_t i2) {
                  return radii[i1] > radii[i2];
              });

    // Select top num_features keypoints
    std::vector<cv::KeyPoint> new_keypoints;
    new_keypoints.reserve(num_features);
    for(size_t i = 0; i < std::min(num_features, (int)indices.size()); i++) {
        new_keypoints.push_back(keypoints[indices[i]]);
    }

    keypoints = std::move(new_keypoints);
}

void SuperPointExtractor::ComputePyramid(cv::Mat image)
{
    //构建图像金字塔
    for (int level = 0; level < mnLevels; ++level)
    {
        float scale = mvInvScaleFactors[level];
        cv::Size sz(cvRound((float)image.cols*scale), cvRound((float)image.rows*scale));
        cv::resize(image, mvImagePyramid[level], sz, 0, 0, cv::INTER_LINEAR);
    }
}

} // namespace ORB_SLAM3