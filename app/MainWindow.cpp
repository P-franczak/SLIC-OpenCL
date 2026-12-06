#include "MainWindow.h"
#include "ImageViewer.h"

#include "slic_cpu.h"
#include "slic_opencl.h"
#include "slic_gslicr_cpu.h"
#include "slic_gslicr_opencl.h"

#include <QApplication>
#include <QTabWidget>
#include <QWidget>
#include <QLabel>
#include <QPushButton>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QComboBox>
#include <QSpinBox>
#include <QDoubleSpinBox>
#include <QSlider>
#include <QFileDialog>
#include <QPixmap>
#include <QTableWidget>
#include <QHeaderView>
#include <QAbstractItemView>
#include <QStatusBar>
#include <QMessageBox>
#include <QImage>
#include <QFileInfo>
#include <QTimer>
#include <chrono>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <unordered_map>
#include <vector>
#include <string>
#include <stdexcept>

// =====================================================
// OPENCV -> QT
// =====================================================

static QImage matToQImage(const cv::Mat& image)
{
    if (image.empty())
        return {};

    cv::Mat rgb;
    cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);

    return QImage(
        rgb.data,
        rgb.cols,
        rgb.rows,
        static_cast<int>(rgb.step),
        QImage::Format_RGB888
    ).copy();
}

static cv::Mat makeBoundaryPreview(const cv::Mat& image,
                                   const std::vector<int>& labels)
{
    if (image.empty() || labels.size() !=
        static_cast<size_t>(image.rows) * image.cols)
        return {};

    cv::Mat labelMap(image.rows, image.cols, CV_32S,
                     const_cast<int*>(labels.data()));
    cv::Mat output = image.clone();

    for (int y = 1; y < labelMap.rows - 1; ++y)
        for (int x = 1; x < labelMap.cols - 1; ++x)
        {
            const int label = labelMap.at<int>(y, x);
            if (label != labelMap.at<int>(y, x - 1) ||
                label != labelMap.at<int>(y, x + 1) ||
                label != labelMap.at<int>(y - 1, x) ||
                label != labelMap.at<int>(y + 1, x))
                output.at<cv::Vec3b>(y, x) = cv::Vec3b(0, 0, 255);
        }
    return output;
}

// =====================================================
// KONSTRUKTOR
// =====================================================

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent)
{
    setupUI();
    setupStyle();
}

// =====================================================
// GENEROWANIE WYBRANEGO WIDOKU
// =====================================================


void MainWindow::updatePreview()
{
    if (inputImage.empty())
        return;

    cv::Mat displayImage;
    cv::Mat displayLabels;

    // Jeśli wybrano konkretną iterację,
    // używamy zapisanej mapy etykiet.
    if (currentIteration >= 0 &&
        currentIteration < static_cast<int>(iterationSnapshots.size()))
    {
        displayLabels = iterationSnapshots[currentIteration];

        cv::resize(
            inputImage,
            displayImage,
            displayLabels.size(),
            0,
            0,
            cv::INTER_AREA
        );
    }
    else
    {
        displayImage = inputImage;
        displayLabels = resultLabels;
    }

    cv::Mat output;

    // ORIGINAL
    if (currentView == 0)
    {
        output = displayImage.clone();
        previewTitle->setText("ORIGINAL IMAGE");
    }

    // BOUNDARIES
    else if (currentView == 1)
    {
        if (displayLabels.empty())
            return;

        output = displayImage.clone();

        for (int y = 1; y < displayLabels.rows - 1; ++y)
        {
            for (int x = 1; x < displayLabels.cols - 1; ++x)
            {
                const int label = displayLabels.at<int>(y, x);

                if (label != displayLabels.at<int>(y, x - 1) ||
                    label != displayLabels.at<int>(y, x + 1) ||
                    label != displayLabels.at<int>(y - 1, x) ||
                    label != displayLabels.at<int>(y + 1, x))
                {
                    output.at<cv::Vec3b>(y, x) =
                        cv::Vec3b(0, 0, 255);
                }
            }
        }

        previewTitle->setText("SUPERPIXEL BOUNDARIES");
    }

    // SUPERPIXELS
    else if (currentView == 2)
    {
        if (displayLabels.empty())
            return;

        struct ColorSum
        {
            double b = 0;
            double g = 0;
            double r = 0;
            int count = 0;
        };

        std::unordered_map<int, ColorSum> sums;

        for (int y = 0; y < displayImage.rows; ++y)
        {
            const cv::Vec3b* imageRow =
                displayImage.ptr<cv::Vec3b>(y);

            const int* labelRow =
                displayLabels.ptr<int>(y);

            for (int x = 0; x < displayImage.cols; ++x)
            {
                auto& sum = sums[labelRow[x]];

                sum.b += imageRow[x][0];
                sum.g += imageRow[x][1];
                sum.r += imageRow[x][2];
                sum.count++;
            }
        }

        output = cv::Mat(displayImage.size(), CV_8UC3);

        for (int y = 0; y < output.rows; ++y)
        {
            cv::Vec3b* outputRow = output.ptr<cv::Vec3b>(y);
            const int* labelRow = displayLabels.ptr<int>(y);

            for (int x = 0; x < output.cols; ++x)
            {
                const auto& sum = sums.at(labelRow[x]);

                outputRow[x] = cv::Vec3b(
                    static_cast<uchar>(sum.b / sum.count),
                    static_cast<uchar>(sum.g / sum.count),
                    static_cast<uchar>(sum.r / sum.count)
                );
            }
        }

        previewTitle->setText("AVERAGED SUPERPIXELS");
    }

    // LABELS
    else if (currentView == 3)
    {
        if (displayLabels.empty())
            return;

        output = cv::Mat(displayImage.size(), CV_8UC3);

        std::unordered_map<int, cv::Vec3b> colors;

        auto getColor = [&colors](int label) -> cv::Vec3b
        {
            auto it = colors.find(label);

            if (it != colors.end())
                return it->second;

            unsigned int value =
                static_cast<unsigned int>(label) * 2654435761u;

            cv::Vec3b color(
                static_cast<uchar>(60 + (value & 0xBF)),
                static_cast<uchar>(60 + ((value >> 8) & 0xBF)),
                static_cast<uchar>(60 + ((value >> 16) & 0xBF))
            );

            colors[label] = color;
            return color;
        };

        for (int y = 0; y < output.rows; ++y)
        {
            cv::Vec3b* outputRow = output.ptr<cv::Vec3b>(y);
            const int* labelRow = displayLabels.ptr<int>(y);

            for (int x = 0; x < output.cols; ++x)
                outputRow[x] = getColor(labelRow[x]);
        }

        previewTitle->setText("LABEL MAP");
    }

    if (!output.empty())
        preview->setImage(matToQImage(output));
}

// =====================================================
// GŁÓWNY INTERFEJS
// =====================================================

void MainWindow::setupUI()
{
    setWindowTitle("SLIC - Image Segmentation");
    resize(1450, 900);

    QWidget *central = new QWidget(this);
    setCentralWidget(central);

    QVBoxLayout *mainLayout = new QVBoxLayout(central);
    mainLayout->setContentsMargins(20, 15, 20, 15);
    mainLayout->setSpacing(15);

    QLabel *title = new QLabel("SLIC IMAGE SEGMENTATION");
    title->setObjectName("mainTitle");

    QLabel *subtitle = new QLabel(
        "Superpixel segmentation using CPU and GPU"
    );
    subtitle->setObjectName("subtitle");

    mainLayout->addWidget(title);
    mainLayout->addWidget(subtitle);

    // ZAKŁADKI

    QTabWidget *tabs = new QTabWidget();

    QWidget *segmentationTab = new QWidget();
    QWidget *comparisonTab = new QWidget();
    QWidget *testbenchTab = new QWidget();

    tabs->addTab(segmentationTab, "SEGMENTATION");
    tabs->addTab(comparisonTab, "COMPARISON");
    tabs->addTab(testbenchTab, "TESTBENCH");

    mainLayout->addWidget(tabs);

    // =================================================
    // SEGMENTATION
    // =================================================

    QHBoxLayout *segLayout = new QHBoxLayout(segmentationTab);
    segLayout->setSpacing(18);

    QVBoxLayout *controlLayout = new QVBoxLayout();

    // IMAGE

    QGroupBox *imageGroup = new QGroupBox("IMAGE");
    QVBoxLayout *imageLayout = new QVBoxLayout(imageGroup);

    QPushButton *loadButton = new QPushButton("Load image");

    imageName = new QLabel("No image selected");
    imageName->setObjectName("mutedLabel");

    imageLayout->addWidget(loadButton);
    imageLayout->addWidget(imageName);

    // ALGORITHM

    QGroupBox *algorithmGroup = new QGroupBox("ALGORITHM");
    QVBoxLayout *algorithmLayout = new QVBoxLayout(algorithmGroup);

    algorithmBox = new QComboBox();
    algorithmBox->addItems({
        "SLIC Original",
        "gSLICr"
    });

    modeBox = new QComboBox();
    modeBox->addItems({
        "CPU",
        "GPU",
        "CPU + GPU"
    });

    deviceBox = new QComboBox();
    deviceBox->addItem("NVIDIA GeForce RTX 3050", "gpu:0");
    deviceBox->addItem("Intel Iris Xe Graphics", "gpu:1");

    algorithmLayout->addWidget(new QLabel("Method"));
    algorithmLayout->addWidget(algorithmBox);

    algorithmLayout->addWidget(new QLabel("Execution mode"));
    algorithmLayout->addWidget(modeBox);

    algorithmLayout->addWidget(new QLabel("GPU device"));
    algorithmLayout->addWidget(deviceBox);

    // PARAMETERS

    QGroupBox *parametersGroup = new QGroupBox("PARAMETERS");
    QGridLayout *parametersLayout = new QGridLayout(parametersGroup);

    superpixels = new QSpinBox();
    superpixels->setRange(10, 100000);
    superpixels->setValue(1000);

    compactness = new QDoubleSpinBox();
    compactness->setRange(0.1, 100.0);
    compactness->setValue(10.0);
    compactness->setSingleStep(0.5);

    iterations = new QSpinBox();
    iterations->setRange(1, 100);
    iterations->setValue(10);

    parametersLayout->addWidget(new QLabel("Superpixels"), 0, 0);
    parametersLayout->addWidget(superpixels, 0, 1);

    parametersLayout->addWidget(new QLabel("Compactness"), 1, 0);
    parametersLayout->addWidget(compactness, 1, 1);

    parametersLayout->addWidget(new QLabel("Iterations"), 2, 0);
    parametersLayout->addWidget(iterations, 2, 1);

    // BUTTONS

    QPushButton *runButton = new QPushButton("RUN SEGMENTATION");
    runButton->setObjectName("primaryButton");

    QPushButton *exportButton = new QPushButton("Export result");

    controlLayout->addWidget(imageGroup);
    controlLayout->addWidget(algorithmGroup);
    controlLayout->addWidget(parametersGroup);
    controlLayout->addWidget(runButton);
    controlLayout->addWidget(exportButton);
    controlLayout->addStretch();

    QWidget *controlPanel = new QWidget();
    controlPanel->setLayout(controlLayout);
    controlPanel->setMinimumWidth(280);
    controlPanel->setMaximumWidth(340);

    // PREVIEW

    QVBoxLayout *previewLayout = new QVBoxLayout();

    previewTitle = new QLabel("IMAGE PREVIEW");
    previewTitle->setObjectName("sectionTitle");

    preview = new ImageViewer();
    preview->setMinimumSize(500, 450);

    // VIEW BUTTONS

    QHBoxLayout *viewButtons = new QHBoxLayout();

    QPushButton *originalButton = new QPushButton("Original");
    QPushButton *boundariesButton = new QPushButton("Boundaries");
    QPushButton *coloredButton = new QPushButton("Superpixels");
    QPushButton *labelsButton = new QPushButton("Labels");
    QPushButton *resetZoomButton = new QPushButton("Reset Zoom");

    viewButtons->addWidget(originalButton);
    viewButtons->addWidget(boundariesButton);
    viewButtons->addWidget(coloredButton);
    viewButtons->addWidget(labelsButton);
    viewButtons->addWidget(resetZoomButton);

    connect(
        resetZoomButton,
        &QPushButton::clicked,
        preview,
        &ImageViewer::resetZoom
    );

    // ITERATION PREVIEW

    QGroupBox *iterationGroup = new QGroupBox("ITERATION PREVIEW");
    QVBoxLayout *iterationLayout = new QVBoxLayout(iterationGroup);

    QSlider *iterationSlider = new QSlider(Qt::Horizontal);
    iterationSlider->setRange(1, 10);
    iterationSlider->setValue(10);

    QLabel *iterationLabel = new QLabel("Final result");

    QPushButton *playButton = new QPushButton("Play animation");
    playButton->setEnabled(false);

    QTimer *animationTimer = new QTimer(this);
    animationTimer->setInterval(500); // 0.5 seconds per iteration

    iterationLayout->addWidget(iterationLabel);
    iterationLayout->addWidget(iterationSlider);
    iterationLayout->addWidget(playButton);

    resultInfo = new QLabel("No segmentation performed");
    resultInfo->setObjectName("mutedLabel");

    previewLayout->addWidget(previewTitle);
    previewLayout->addWidget(preview, 1);
    previewLayout->addLayout(viewButtons);
    previewLayout->addWidget(iterationGroup);
    previewLayout->addWidget(resultInfo);

    QWidget *previewPanel = new QWidget();
    previewPanel->setLayout(previewLayout);

    segLayout->addWidget(controlPanel);
    segLayout->addWidget(previewPanel, 1);

    // =================================================
    // WCZYTYWANIE OBRAZU
    // =================================================

    connect(loadButton, &QPushButton::clicked, this,
            [this, animationTimer, playButton]() {

        QString path = QFileDialog::getOpenFileName(
            this,
            "Select image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        );

        if (path.isEmpty())
            return;

        inputImage = cv::imread(
            path.toStdString(),
            cv::IMREAD_COLOR
        );

        if (inputImage.empty())
        {
            QMessageBox::warning(
                this,
                "Error",
                "Could not load the selected image."
            );
            return;
        }

        animationTimer->stop();
        playButton->setText("Play animation");
        playButton->setEnabled(false);

        resultLabels.release();
        comparisonCpuPreview->setImage(QImage());
        comparisonGpuPreview->setImage(QImage());
        comparisonCpuTime->setText("-- ms");
        comparisonGpuTime->setText("-- ms");
        comparisonSpeedup->setText("-- x");
        iterationSnapshots.clear();
        currentIteration = -1;
        currentView = 0;

        imageName->setText(QFileInfo(path).fileName());

        resultInfo->setText(
            QString("Resolution: %1 x %2")
                .arg(inputImage.cols)
                .arg(inputImage.rows)
        );

        updatePreview();

        statusBar()->showMessage("Image loaded successfully");
    });

    // =================================================
    // WIDOKI
    // =================================================

    connect(originalButton, &QPushButton::clicked,
            this, [this]() {
        currentView = 0;
        updatePreview();
    });

    connect(boundariesButton, &QPushButton::clicked,
            this, [this]() {
        if (resultLabels.empty())
        {
            QMessageBox::information(
                this, "Information", "Run segmentation first."
            );
            return;
        }

        currentView = 1;
        updatePreview();
    });

    connect(coloredButton, &QPushButton::clicked,
            this, [this]() {
        if (resultLabels.empty())
        {
            QMessageBox::information(
                this, "Information", "Run segmentation first."
            );
            return;
        }

        currentView = 2;
        updatePreview();
    });

    connect(labelsButton, &QPushButton::clicked,
            this, [this]() {
        if (resultLabels.empty())
        {
            QMessageBox::information(
                this, "Information", "Run segmentation first."
            );
            return;
        }

        currentView = 3;
        updatePreview();
    });

    // =================================================
    // SUWAK ITERACJI
    // =================================================

    connect(
        iterationSlider,
        &QSlider::valueChanged,
        this,
        [this, iterationLabel](int value)
        {
            const int iterationCount =
                static_cast<int>(iterationSnapshots.size());

            if (iterationCount > 0 && value <= iterationCount)
            {
                currentIteration = value - 1;
                iterationLabel->setText(
                    QString("Iteration: %1 / %2")
                        .arg(value)
                        .arg(iterationCount)
                );
            }
            else
            {
                // The last slider position is a separate post-connectivity result.
                currentIteration = -1;
                iterationLabel->setText("Final result (after connectivity)");
            }

            updatePreview();
        }
    );

    // =================================================
    // ANIMACJA ITERACJI
    // =================================================

    connect(playButton, &QPushButton::clicked, this,
            [this, animationTimer, iterationSlider, playButton]()
    {
        if (iterationSnapshots.empty())
            return;

        if (animationTimer->isActive())
        {
            animationTimer->stop();
            playButton->setText("Play animation");
            return;
        }

        // Start again from the first iteration when currently at Final.
        if (iterationSlider->value() >= iterationSlider->maximum())
            iterationSlider->setValue(1);

        playButton->setText("Pause animation");
        animationTimer->start();
    });

    connect(animationTimer, &QTimer::timeout, this,
            [animationTimer, iterationSlider, playButton]()
    {
        const int nextValue = iterationSlider->value() + 1;

        if (nextValue > iterationSlider->maximum())
        {
            animationTimer->stop();
            playButton->setText("Play animation");
            return;
        }

        iterationSlider->setValue(nextValue);

        // The last position displays the final result after connectivity.
        if (nextValue == iterationSlider->maximum())
        {
            animationTimer->stop();
            playButton->setText("Play animation");
        }
    });

    // =================================================
    // URUCHAMIANIE SEGMENTACJI
    // =================================================

    connect(runButton, &QPushButton::clicked, this,
            [this, iterationSlider, animationTimer, playButton]() {

        if (inputImage.empty())
        {
            QMessageBox::warning(
                this, "Warning", "Load an image first."
            );
            return;
        }

        const int requested = superpixels->value();
        const float comp = static_cast<float>(compactness->value());
        const int iters = iterations->value();

        const QString algorithm = algorithmBox->currentText();
        const QString mode = modeBox->currentText();

        const std::string device =
            deviceBox->currentData().toString().toStdString();

        try
        {
            QApplication::setOverrideCursor(Qt::WaitCursor);
            statusBar()->showMessage("Segmentation in progress...");

            std::vector<int> labels;
            QString info;

            // Stop previous playback and discard old iteration snapshots.
            animationTimer->stop();
            playButton->setText("Play animation");
            playButton->setEnabled(false);
            iterationSnapshots.clear();
            currentIteration = -1;

            const bool gslicr = (algorithm == "gSLICr");

            if (mode == "CPU")
            {
                if (gslicr)
                {
                    GSLICRCPUResult result =
                        runSLICGSLICRCPU(
                            inputImage, requested, comp, iters,
                            false, false, true
                        );

                    labels = result.labels;
                    iterationSnapshots = result.iteration_labels;

                    info = QString(
                        "CPU | Time: %1 ms | Superpixels: %2"
                    )
                    .arg(result.execution_time_ms, 0, 'f', 2)
                    .arg(result.num_superpixels);
                }
                else
                {
                    SLICResult result =
                        runSLICCPU(
                            inputImage, requested, comp, iters, true
                        );

                    labels = result.labels;
                    iterationSnapshots = result.iteration_labels;
                    currentIteration = -1;

                    info = QString(
                        "CPU | Time: %1 ms | Superpixels: %2"
                    )
                    .arg(result.execution_time_ms, 0, 'f', 2)
                    .arg(result.num_superpixels);
                }
            }
            else if (mode == "GPU")
            {
                if (gslicr)
                {
                    GSLICRGPUResult result =
                        runSLICGSLICROpenCL(
                            inputImage, requested, comp, iters, device,
                            false, false, true
                        );

                    labels = result.labels;
                    iterationSnapshots = result.iteration_labels;

                    info = QString(
                        "GPU | Pipeline: %1 ms | Superpixels: %2"
                    )
                    .arg(result.pipeline_time_ms, 0, 'f', 2)
                    .arg(result.num_superpixels);
                }
                else
                {
                    SLICGPUResult result =
                        runSLICOpenCL(
                            inputImage, requested, comp, iters, device, true
                        );

                    labels = result.labels;
                    iterationSnapshots = result.iteration_labels;

                    info = QString(
                        "GPU | Pipeline: %1 ms | Superpixels: %2"
                    )
                    .arg(result.pipeline_time_ms, 0, 'f', 2)
                    .arg(result.num_superpixels);
                }
            }
            else
            {
                double cpuTime = 0.0;
                double gpuTime = 0.0;
                int cpuCount = 0;
                int gpuCount = 0;
                std::vector<int> cpuLabels;
                std::vector<int> gpuLabels;

                // Measure full function wall time. Iteration preview downloads
                // are disabled here so they do not distort the comparison.
                if (gslicr)
                {
                    const auto cpuStart = std::chrono::steady_clock::now();
                    GSLICRCPUResult cpu =
                        runSLICGSLICRCPU(inputImage, requested, comp, iters);
                    const auto cpuEnd = std::chrono::steady_clock::now();

                    const auto gpuStart = std::chrono::steady_clock::now();
                    GSLICRGPUResult gpu =
                        runSLICGSLICROpenCL(
                            inputImage, requested, comp, iters, device,
                            false, false, false
                        );
                    const auto gpuEnd = std::chrono::steady_clock::now();

                    cpuTime = std::chrono::duration<double, std::milli>(
                        cpuEnd - cpuStart).count();
                    gpuTime = std::chrono::duration<double, std::milli>(
                        gpuEnd - gpuStart).count();
                    cpuLabels = cpu.labels;
                    gpuLabels = gpu.labels;
                    cpuCount = cpu.num_superpixels;
                    gpuCount = gpu.num_superpixels;
                }
                else
                {
                    const auto cpuStart = std::chrono::steady_clock::now();
                    SLICResult cpu =
                        runSLICCPU(inputImage, requested, comp, iters, false);
                    const auto cpuEnd = std::chrono::steady_clock::now();

                    const auto gpuStart = std::chrono::steady_clock::now();
                    SLICGPUResult gpu =
                        runSLICOpenCL(inputImage, requested, comp, iters,
                                      device, false);
                    const auto gpuEnd = std::chrono::steady_clock::now();

                    cpuTime = std::chrono::duration<double, std::milli>(
                        cpuEnd - cpuStart).count();
                    gpuTime = std::chrono::duration<double, std::milli>(
                        gpuEnd - gpuStart).count();
                    cpuLabels = cpu.labels;
                    gpuLabels = gpu.labels;
                    cpuCount = cpu.num_superpixels;
                    gpuCount = gpu.num_superpixels;
                }

                labels = gpuLabels;

                const cv::Mat cpuPreview = makeBoundaryPreview(inputImage, cpuLabels);
                const cv::Mat gpuPreview = makeBoundaryPreview(inputImage, gpuLabels);
                if (!cpuPreview.empty() && !gpuPreview.empty())
                {
                    comparisonCpuPreview->setImage(matToQImage(cpuPreview));
                    comparisonGpuPreview->setImage(matToQImage(gpuPreview));
                }

                comparisonCpuTime->setText(
                    QString("%1 ms").arg(cpuTime, 0, 'f', 2));
                comparisonGpuTime->setText(
                    QString("%1 ms").arg(gpuTime, 0, 'f', 2));
                const double speedup = gpuTime > 0.0 ? cpuTime / gpuTime : 0.0;
                comparisonSpeedup->setText(
                    QString("%1 x").arg(speedup, 0, 'f', 2));

                info = QString(
                    "CPU: %1 ms | GPU: %2 ms | Speedup: %3x | "
                    "CPU superpixels: %4 | GPU superpixels: %5"
                )
                .arg(cpuTime, 0, 'f', 2)
                .arg(gpuTime, 0, 'f', 2)
                .arg(speedup, 0, 'f', 2)
                .arg(cpuCount)
                .arg(gpuCount);
            }

            const size_t expectedSize =
                static_cast<size_t>(inputImage.rows) *
                static_cast<size_t>(inputImage.cols);

            if (labels.size() != expectedSize)
            {
                throw std::runtime_error(
                    "Invalid label map size returned by segmentation."
                );
            }

            cv::Mat newLabels(
                inputImage.rows,
                inputImage.cols,
                CV_32S
            );

            std::copy(
                labels.begin(),
                labels.end(),
                newLabels.ptr<int>()
            );

            resultLabels = std::move(newLabels);

            currentView = 1;

            if (!iterationSnapshots.empty())
            {
                const int iterationCount =
                    static_cast<int>(iterationSnapshots.size());

                // Positions 1..N are real SLIC iterations; N+1 is Final.
                iterationSlider->blockSignals(true);
                iterationSlider->setRange(1, iterationCount + 1);
                iterationSlider->setValue(iterationCount + 1);
                iterationSlider->blockSignals(false);

                currentIteration = -1;
                playButton->setEnabled(true);
            }
            else
            {
                playButton->setEnabled(false);
                iterationSlider->blockSignals(true);
                iterationSlider->setRange(1, 1);
                iterationSlider->setValue(1);
                iterationSlider->blockSignals(false);
                currentIteration = -1;
            }

            updatePreview();

            resultInfo->setText(info);
            statusBar()->showMessage("Segmentation completed");

            QApplication::restoreOverrideCursor();
        }
        catch (const std::exception& e)
        {
            QApplication::restoreOverrideCursor();

            QMessageBox::critical(
                this,
                "Segmentation error",
                QString::fromStdString(e.what())
            );

            statusBar()->showMessage("Segmentation failed");
        }
    });

    // =================================================
    // EKSPORT AKTUALNEGO WIDOKU
    // =================================================

    connect(exportButton, &QPushButton::clicked,
            this, [this]() {

        if (inputImage.empty())
        {
            QMessageBox::warning(
                this, "Warning", "Load an image first."
            );
            return;
        }

        if (currentView != 0 && resultLabels.empty())
        {
            QMessageBox::warning(
                this, "Warning", "Run segmentation first."
            );
            return;
        }

        QString path = QFileDialog::getSaveFileName(
            this,
            "Export result",
            "slic_result.png",
            "PNG image (*.png)"
        );

        if (path.isEmpty())
            return;

        const QImage image = preview->image();

        if (image.isNull())
        {
            QMessageBox::warning(
                this, "Error", "No image to export."
            );
            return;
        }

        if (!image.save(path, "PNG"))
        {
            QMessageBox::warning(
                this, "Error", "Could not save image."
            );
            return;
        }

        statusBar()->showMessage("Image exported successfully");
    });

    // =================================================
    // COMPARISON

    QVBoxLayout *comparisonLayout = new QVBoxLayout(comparisonTab);
    QLabel *comparisonTitle = new QLabel("CPU vs GPU PERFORMANCE");
    comparisonTitle->setObjectName("sectionTitle");

    QHBoxLayout *comparisonViews = new QHBoxLayout();
    comparisonCpuPreview = new ImageViewer();
    comparisonGpuPreview = new ImageViewer();
    comparisonCpuPreview->setObjectName("imagePreview");
    comparisonGpuPreview->setObjectName("imagePreview");
    comparisonCpuPreview->setMinimumSize(300, 260);
    comparisonGpuPreview->setMinimumSize(300, 260);

    QVBoxLayout *cpuPreviewLayout = new QVBoxLayout();
    QVBoxLayout *gpuPreviewLayout = new QVBoxLayout();
    QLabel *cpuCaption = new QLabel("CPU RESULT");
    QLabel *gpuCaption = new QLabel("GPU RESULT");
    cpuCaption->setAlignment(Qt::AlignCenter);
    gpuCaption->setAlignment(Qt::AlignCenter);
    cpuPreviewLayout->addWidget(cpuCaption);
    cpuPreviewLayout->addWidget(comparisonCpuPreview, 1);
    gpuPreviewLayout->addWidget(gpuCaption);
    gpuPreviewLayout->addWidget(comparisonGpuPreview, 1);

    QWidget *cpuPreviewPanel = new QWidget();
    QWidget *gpuPreviewPanel = new QWidget();
    cpuPreviewPanel->setLayout(cpuPreviewLayout);
    gpuPreviewPanel->setLayout(gpuPreviewLayout);
    comparisonViews->addWidget(cpuPreviewPanel);
    comparisonViews->addWidget(gpuPreviewPanel);

    QGroupBox *statisticsGroup = new QGroupBox("PERFORMANCE STATISTICS");
    QGridLayout *statisticsLayout = new QGridLayout(statisticsGroup);
    comparisonCpuTime = new QLabel("-- ms");
    comparisonGpuTime = new QLabel("-- ms");
    comparisonSpeedup = new QLabel("-- x");
    comparisonCpuTime->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    comparisonGpuTime->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    comparisonSpeedup->setAlignment(Qt::AlignRight | Qt::AlignVCenter);

    statisticsLayout->addWidget(new QLabel("CPU total time:"), 0, 0);
    statisticsLayout->addWidget(comparisonCpuTime, 0, 1);
    statisticsLayout->addWidget(new QLabel("GPU total time:"), 1, 0);
    statisticsLayout->addWidget(comparisonGpuTime, 1, 1);
    statisticsLayout->addWidget(new QLabel("GPU speedup:"), 2, 0);
    statisticsLayout->addWidget(comparisonSpeedup, 2, 1);

    comparisonLayout->addWidget(comparisonTitle);
    comparisonLayout->addLayout(comparisonViews, 1);
    comparisonLayout->addWidget(statisticsGroup);

    // TESTBENCH
    // =================================================

    QVBoxLayout *testbenchLayout =
        new QVBoxLayout(testbenchTab);

    QLabel *testbenchTitle =
        new QLabel("BENCHMARK TESTBENCH");

    testbenchTitle->setObjectName("sectionTitle");

    QLabel *testbenchDescription =
        new QLabel(
            "Run segmentation tests for different images and parameters."
        );

    QTableWidget *resultsTable =
        new QTableWidget(0, 5);

    resultsTable->setHorizontalHeaderLabels({
        "Image",
        "Resolution",
        "Algorithm",
        "Mode",
        "Time [ms]"
    });

    resultsTable->horizontalHeader()->setSectionResizeMode(
        QHeaderView::Stretch
    );

    resultsTable->setEditTriggers(
        QAbstractItemView::NoEditTriggers
    );

    QPushButton *addTestButton =
        new QPushButton("Add test");

    QPushButton *runTestsButton =
        new QPushButton("RUN BENCHMARK");

    runTestsButton->setObjectName("primaryButton");

    QHBoxLayout *testButtons = new QHBoxLayout();

    testButtons->addWidget(addTestButton);
    testButtons->addWidget(runTestsButton);
    testButtons->addStretch();

    testbenchLayout->addWidget(testbenchTitle);
    testbenchLayout->addWidget(testbenchDescription);
    testbenchLayout->addLayout(testButtons);
    testbenchLayout->addWidget(resultsTable, 1);

    statusBar()->showMessage("Ready | No image loaded");
}

// =====================================================
// CIEMNY MOTYW
// =====================================================

void MainWindow::setupStyle()
{
    setStyleSheet(R"(

        QMainWindow {
            background-color: #171923;
        }

        QWidget {
            color: #e5e7eb;
            font-family: "Segoe UI";
            font-size: 13px;
        }

        QLabel#mainTitle {
            font-size: 25px;
            font-weight: bold;
            color: #ffffff;
        }

        QLabel#subtitle {
            color: #9299aa;
            font-size: 13px;
            padding-bottom: 8px;
        }

        QLabel#sectionTitle {
            font-size: 17px;
            font-weight: bold;
            color: #ffffff;
            padding: 8px;
        }

        QLabel#mutedLabel {
            color: #9299aa;
        }

        QTabWidget::pane {
            border: 1px solid #303647;
            background-color: #1e2330;
            border-radius: 8px;
        }

        QTabBar::tab {
            background-color: #202636;
            color: #aab2c5;
            padding: 13px 25px;
            margin-right: 5px;
            border-top-left-radius: 6px;
            border-top-right-radius: 6px;
        }

        QTabBar::tab:selected {
            background-color: #394b70;
            color: white;
        }

        QGroupBox {
            border: 1px solid #343c4e;
            border-radius: 8px;
            margin-top: 12px;
            padding: 15px 10px 10px 10px;
            font-weight: bold;
            color: #aab8d5;
        }

        QGroupBox::title {
            subcontrol-origin: margin;
            left: 12px;
            padding: 0 5px;
        }

        QPushButton {
            background-color: #30394c;
            border: 1px solid #414c63;
            border-radius: 6px;
            padding: 10px 14px;
            color: #ffffff;
        }

        QPushButton:hover {
            background-color: #414f6b;
        }

        QPushButton#primaryButton {
            background-color: #526fe0;
            border: none;
            font-weight: bold;
            padding: 13px;
        }

        QPushButton#primaryButton:hover {
            background-color: #6684f2;
        }

        QComboBox, QSpinBox, QDoubleSpinBox {
            background-color: #252c3b;
            border: 1px solid #414b60;
            border-radius: 5px;
            padding: 7px;
            min-height: 22px;
        }

        QComboBox QAbstractItemView {
            background-color: #252c3b;
            selection-background-color: #526fe0;
        }

        QLabel#imagePreview, ImageViewer {
            background-color: #131722;
            border: 1px dashed #46516a;
            border-radius: 8px;
            color: #77839b;
        }

        QSlider::groove:horizontal {
            height: 5px;
            background: #394256;
            border-radius: 2px;
        }

        QSlider::handle:horizontal {
            background: #6684f2;
            width: 15px;
            margin: -5px 0;
            border-radius: 7px;
        }

        QTableWidget {
            background-color: #202636;
            alternate-background-color: #252d3e;
            gridline-color: #394256;
            border: 1px solid #394256;
        }

        QHeaderView::section {
            background-color: #30394c;
            padding: 10px;
            border: none;
            font-weight: bold;
        }

        QStatusBar {
            background-color: #131722;
            color: #9299aa;
        }

    )");
}
