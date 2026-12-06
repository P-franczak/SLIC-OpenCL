#pragma once

#include <QMainWindow>
#include <opencv2/opencv.hpp>
#include <vector>

class QLabel;
class QComboBox;
class QSpinBox;
class QDoubleSpinBox;
class ImageViewer;

class MainWindow : public QMainWindow
{
    Q_OBJECT
public:
    explicit MainWindow(QWidget *parent = nullptr);

private:
    void setupUI();
    void setupStyle();
    void updatePreview();

    cv::Mat inputImage;
    cv::Mat resultLabels;
    std::vector<cv::Mat> iterationSnapshots;
    int currentIteration = -1;

    int currentView = 0;

    ImageViewer *preview = nullptr;

    QLabel *imageName = nullptr;
    QLabel *previewTitle = nullptr;
    QLabel *resultInfo = nullptr;

    ImageViewer *comparisonCpuPreview = nullptr;
    ImageViewer *comparisonGpuPreview = nullptr;
    QLabel *comparisonCpuTime = nullptr;
    QLabel *comparisonGpuTime = nullptr;
    QLabel *comparisonSpeedup = nullptr;

    QComboBox *algorithmBox = nullptr;
    QComboBox *modeBox = nullptr;
    QComboBox *deviceBox = nullptr;

    QSpinBox *superpixels = nullptr;
    QDoubleSpinBox *compactness = nullptr;
    QSpinBox *iterations = nullptr;
};
