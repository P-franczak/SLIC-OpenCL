//mozliwosc przyblizania,przesuwania zdjec
#include "ImageViewer.h"

#include <QPainter>
#include <QWheelEvent>
#include <QMouseEvent>
#include <QPaintEvent>
#include <QSizePolicy>

#include <algorithm>
#include <cmath>

ImageViewer::ImageViewer(QWidget *parent)
    : QWidget(parent)
{
    setObjectName("imagePreview");
    setMinimumSize(500, 450);

    setSizePolicy(
        QSizePolicy::Expanding,
        QSizePolicy::Expanding
    );

    setMouseTracking(true);
    setFocusPolicy(Qt::StrongFocus);
}

void ImageViewer::setImage(const QImage& image)
{
    currentImage = image;

    zoom = 1.0;
    offset = QPointF(0, 0);

    fitImage();
    update();
}

const QImage& ImageViewer::image() const
{
    return currentImage;
}

void ImageViewer::fitImage()
{
    if (currentImage.isNull())
        return;

    const double scaleX =
        static_cast<double>(width()) / currentImage.width();

    const double scaleY =
        static_cast<double>(height()) / currentImage.height();

    fitScale = std::min(scaleX, scaleY);

    offset = QPointF(
        (width() - currentImage.width() * fitScale) / 2.0,
        (height() - currentImage.height() * fitScale) / 2.0
    );

    zoom = 1.0;
}

void ImageViewer::resetZoom()
{
    fitImage();
    update();
}

void ImageViewer::paintEvent(QPaintEvent *event)
{
    Q_UNUSED(event);

    QPainter painter(this);

    painter.setRenderHint(QPainter::SmoothPixmapTransform);

    painter.fillRect(rect(), QColor("#131722"));

    if (currentImage.isNull())
    {
        painter.setPen(QColor("#77839b"));
        painter.drawText(
            rect(),
            Qt::AlignCenter,
            "Load an image to start segmentation"
        );
        return;
    }

    const double scale = fitScale * zoom;

    const QSizeF imageSize(
        currentImage.width() * scale,
        currentImage.height() * scale
    );

    const QRectF targetRect(
        offset,
        imageSize
    );

    painter.drawImage(targetRect, currentImage);
}

void ImageViewer::wheelEvent(QWheelEvent *event)
{
    if (currentImage.isNull())
        return;

    const QPointF mousePosition = event->position();

    const double oldZoom = zoom;

    if (event->angleDelta().y() > 0)
        zoom *= 1.15;
    else
        zoom /= 1.15;

    zoom = std::clamp(zoom, 0.1, 20.0);

    const double scaleChange = zoom / oldZoom;

    // Powiększanie względem pozycji kursora.
    offset = mousePosition -
        (mousePosition - offset) * scaleChange;

    update();

    event->accept();
}

void ImageViewer::mousePressEvent(QMouseEvent *event)
{
    if (event->button() == Qt::LeftButton)
    {
        dragging = true;

        lastMousePosition = event->position().toPoint();

        setCursor(Qt::ClosedHandCursor);

        event->accept();
        return;
    }

    QWidget::mousePressEvent(event);
}

void ImageViewer::mouseMoveEvent(QMouseEvent *event)
{
    if (dragging)
    {
        const QPoint currentPosition =
            event->position().toPoint();

        const QPoint difference =
            currentPosition - lastMousePosition;

        offset += QPointF(
            difference.x(),
            difference.y()
        );

        lastMousePosition = currentPosition;

        update();

        event->accept();
        return;
    }

    QWidget::mouseMoveEvent(event);
}

void ImageViewer::mouseReleaseEvent(QMouseEvent *event)
{
    if (event->button() == Qt::LeftButton)
    {
        dragging = false;

        setCursor(Qt::ArrowCursor);

        event->accept();
        return;
    }

    QWidget::mouseReleaseEvent(event);
}
