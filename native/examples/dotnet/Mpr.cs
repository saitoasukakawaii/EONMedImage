using System.Runtime.InteropServices;

namespace EonMed;

public sealed record Plane(int Side, double[] Intensity, byte[] Valid, ulong[]? Overlay);

public static class Mpr
{
    [DllImport("eonmed", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    private static extern uint eonmed_abi_version();

    [DllImport("eonmed", CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
    private static extern int eonmed_mpr_f64(
        double[] voxels, nuint voxelCount, ulong[]? labels, nuint labelCount,
        nuint[] shape, double[] originLpsMm, double[] lpsToIndex, double[] centerLpsMm,
        double[] basisLps, nuint halfSamples, double pixelStepMm,
        [Out] double[] intensity, [Out] byte[] valid, [Out] ulong[]? overlay, nuint pixelCapacity);

    // Volumes use XYZ order with Z fastest. Keep arrays stable throughout this call.
    // Both matrices are row-major. Basis columns point right, down and along the normal.
    // Pixel (row, column) has linear index row * Side + column.
    public static Plane Reformat(double[] voxels, nuint[] shape, double[] originLpsMm,
        double[] lpsToIndex, double[] centerLpsMm, double[] basisLps, int halfSamples,
        double pixelStepMm, ulong[]? labels = null)
    {
        ArgumentNullException.ThrowIfNull(voxels);
        if (shape is not { Length: 3 } || shape.Contains((nuint)0))
            throw new ArgumentException("Expected three positive XYZ dimensions.", nameof(shape));
        if (checked(shape[0] * shape[1] * shape[2]) != (nuint)voxels.Length)
            throw new ArgumentException("The XYZ grid and voxel count differ.", nameof(voxels));
        if (labels != null && labels.Length != voxels.Length)
            throw new ArgumentException("Labels must share the intensity grid.", nameof(labels));
        if (originLpsMm is not { Length: 3 } || centerLpsMm is not { Length: 3 } ||
            lpsToIndex is not { Length: 9 } || basisLps is not { Length: 9 })
            throw new ArgumentException("Expected two XYZ points and two 3x3 matrices.");
        if (halfSamples is < 1 or > 512)
            throw new ArgumentOutOfRangeException(nameof(halfSamples));
        if (!double.IsFinite(pixelStepMm) || pixelStepMm <= 0)
            throw new ArgumentOutOfRangeException(nameof(pixelStepMm));

        if (eonmed_abi_version() != 1)
            throw new NotSupportedException("This example requires EONMedImage ABI 1 with MPR support.");
        int side = 2 * halfSamples + 1;
        int count = side * side;
        var plane = new Plane(side, new double[count], new byte[count],
                              labels == null ? null : new ulong[count]);
        int status = eonmed_mpr_f64(voxels, (nuint)voxels.Length, labels, (nuint)(labels?.Length ?? 0),
            shape, originLpsMm, lpsToIndex, centerLpsMm, basisLps, (nuint)halfSamples, pixelStepMm,
            plane.Intensity, plane.Valid, plane.Overlay, (nuint)count);
        if (status == 1)
            throw new ArgumentException("The native MPR sampler rejected the volume or plane geometry.");
        if (status != 0)
            throw new InvalidOperationException($"eonmed_mpr_f64 returned status {status}.");
        return plane;
    }
}
