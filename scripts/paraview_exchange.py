"""Run with pvpython against the synthetic viewer fixture only."""
import math
import sys
from paraview import simple, servermanager


def verify(path):
    reader = simple.XMLImageDataReader(FileName=[path])
    try:
        reader.UpdatePipeline()
        image = servermanager.Fetch(reader)
        if image.GetExtent() != (0,8,0,6,0,4):
            raise ValueError("unexpected image extent")
        for key, value in (("coordinate_system", "LPS"), ("units", "mm"), ("kind", "label")):
            field = image.GetFieldData().GetAbstractArray(key)
            if not field or field.GetNumberOfValues() != 1 or field.GetValue(0) != value:
                raise ValueError("lost field " + key)
        scalars = image.GetPointData().GetScalars()
        if (scalars.GetName() != "voxels" or scalars.GetNumberOfComponents() != 1
                or scalars.GetDataTypeAsString() != "unsigned short"
                or scalars.GetNumberOfTuples() != 315):
            raise ValueError("active point scalar mismatch")
        for i in range(315):
            x, y, z = i % 9, (i // 9) % 7, i // 63
            expected = (300 if 1 <= x < 4 and 2 <= y < 5 and z < 2 else
                        7 if 6 <= x < 8 and 1 <= y < 3 and z >= 3 else 0)
            if scalars.GetTuple1(i) != expected:
                raise ValueError(f"label mismatch at point {i}")
            if not math.dist(image.GetPoint(i), (10-.6*y, -4+.9*x, 7+2*z)) <= 1e-6:
                raise ValueError(f"LPS mismatch at point {i}")
        print("PARAVIEW_EXCHANGE_PASS", simple.GetParaViewVersion(), flush=True)
    finally:
        simple.Delete(reader)


if __name__ == "__main__":
    verify(sys.argv[1])
