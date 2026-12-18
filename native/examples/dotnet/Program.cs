using EonMed;

// Reflected X, 2 x 1 x 2 mm spacing and a 90-degree rotation in the XY plane.
double[] voxels = Enumerable.Range(0, 12).Select(i => (double)i).ToArray();
ulong[] labels = Enumerable.Range(0, 12).Select(i => (1UL << 63) + 17 + (ulong)i).ToArray();
double[] inverse = [-0.5, 0, 0, 0, 1, 0, 0, 0, 0.5];
double[] basis = [0, -1, 0, 1, 0, 0, 0, 0, 1];

Plane Sample(ulong[]? overlay) => Mpr.Reformat(voxels, [2, 3, 2], [10, 20, 30], inverse,
    [9, 21, 31], basis, halfSamples: 2, pixelStepMm: 1, labels: overlay);

Plane plane = Sample(labels);
Plane plain = Sample(null);
if (plane.Side != 5 || plane.Overlay == null || plain.Overlay != null ||
    !plane.Valid.SequenceEqual(plain.Valid) || !plane.Intensity.SequenceEqual(plain.Intensity))
    throw new Exception("Optional label overlay changed sampling.");

for (int row = 0; row < plane.Side; ++row)
for (int col = 0; col < plane.Side; ++col)
{
    int i = row * plane.Side + col;
    if (row is 0 or 4 || col is 0 or 4)
    {
        if (plane.Valid[i] != 0 || !double.IsNaN(plane.Intensity[i]) || plane.Overlay[i] != 0)
            throw new Exception($"Invalid padding at pixel {i}.");
        continue;
    }
    // Continuous index ((row - 1) / 2, col - 1, 0.5). Label ties round up.
    double intensity = 3 * (row - 1) + 2 * (col - 1) + 0.5;
    int nearest = 6 * (row / 2) + 2 * (col - 1) + 1;
    if (plane.Valid[i] != 1 || plane.Intensity[i] != intensity || plane.Overlay[i] != labels[nearest])
        throw new Exception($"Wrong sample at pixel {i}.");
}

try
{
    Sample(labels[..^1]);
    throw new Exception("Accepted a short label buffer.");
}
catch (ArgumentException ex) when (ex.ParamName == "labels") { }
Console.WriteLine("EONMedImage MPR passed with exact UInt64 labels and out-of-view padding.");
