
#pragma once

#include <QWidget>
#include <QImage>
#include <QPointF>

class QWheelEvent;
class QMouseEvent;
class QPaintEvent;

class ImageViewer : public QWidget
{
    Q_OBJECT

public:
    explicit ImageViewer(QWidget *parent = nullptr);

    void setImage(const QImage& image);
    void resetZoom();

    const QImage& image() const;

protected:
    void paintEvent(QPaintEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;

    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;

private:
    void fitImage();

    QImage currentImage;

    double zoom = 1.0;
    double fitScale = 1.0;

    QPointF offset;
    QPoint lastMousePosition;

    bool dragging = false;
};
