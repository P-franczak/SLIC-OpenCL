
__kernel void median_filter(
    __global const uchar* input,
    __global uchar* output,
    const int width,
    const int height
)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);

    if (x >= width || y >= height)
        return;

    // Każdy piksel zawiera 3 bajty: R, G, B.
    const int pixel_index = (y * width + x) * 3;

    uchar values_r[9];
    uchar values_g[9];
    uchar values_b[9];

    int k = 0;

    // Pobieranie sąsiedztwa 3x3.
    for (int dy = -1; dy <= 1; dy++)
    {
        for (int dx = -1; dx <= 1; dx++)
        {
            int nx = clamp(x + dx, 0, width - 1);
            int ny = clamp(y + dy, 0, height - 1);

            int idx = (ny * width + nx) * 3;

            values_r[k] = input[idx];
            values_g[k] = input[idx + 1];
            values_b[k] = input[idx + 2];

            k++;
        }
    }

    // Sortowanie przez wstawianie.
    // Dla 9 elementów jest wystarczające.
    for (int i = 1; i < 9; i++)
    {
        uchar vr = values_r[i];
        uchar vg = values_g[i];
        uchar vb = values_b[i];

        int j = i - 1;

        while (j >= 0 && values_r[j] > vr)
        {
            values_r[j + 1] = values_r[j];
            j--;
        }
        values_r[j + 1] = vr;

        j = i - 1;
        while (j >= 0 && values_g[j] > vg)
        {
            values_g[j + 1] = values_g[j];
            j--;
        }
        values_g[j + 1] = vg;

        j = i - 1;
        while (j >= 0 && values_b[j] > vb)
        {
            values_b[j + 1] = values_b[j];
            j--;
        }
        values_b[j + 1] = vb;
    }

    // Mediana to piąty element posortowanej tablicy.
    output[pixel_index]     = values_r[4];
    output[pixel_index + 1] = values_g[4];
    output[pixel_index + 2] = values_b[4];
}
